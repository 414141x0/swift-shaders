// Shaders/Control.swift
// What is done only sometimes, or again and again. Swift's own `if` and `for` are for what is known while the shader is written down:
// a `for` of Swift writes its body many times, and an `if` of Swift leaves out what isn't needed. `If` and `For` are for the GPU.

import ShaderIR

/// A variable of a shader: `@Local var sum: float = 0`.
@propertyWrapper public struct Local<V: ShaderValue>: Sendable {
    private let number: Int
    public init(wrappedValue: V) {
        let start = Recording.ref(wrappedValue.node)
        number = Recording.with { $0.variable(start) }
    }
    public var wrappedValue: V {
        get { let n = number; return V(node: Recording.node(V.shaderType) { $0.value(ofVariable: n) }) }
        nonmutating set { let r = Recording.ref(newValue.node), n = number; Recording.with { $0.assign(r, toVariable: n) } }
    }
}

public func If(_ condition: bool, _ yes: () -> Void, `else` no: () -> Void = {}) {
    if condition.node.isKnown { If(condition.node.bits.x != 0, yes, else: no) } else { branch(condition, yes, no) }
}
private func branch(_ condition: bool, _ yes: () -> Void, _ no: () -> Void = {}) {
    let c = Recording.ref(condition.node)
    var choice = Recording.with { $0.beginChoice(c) }
    yes()
    Recording.with { $0.otherwise(&choice) }
    no()
    Recording.with { [choice] in $0.endChoice(choice) }
}

/// Chooses between two values, of which only one is worked out. `select` works out both, which is quicker for simple ones.
public func If<V: ShaderValue>(_ condition: bool, _ yes: () -> V, `else` no: () -> V) -> V {
    if condition.node.isKnown { return condition.node.bits.x != 0 ? yes() : no() }
    @Local var result = V(node: Node(known: V.shaderType, .zero))
    If(condition) { result = yes() } else: { result = no() }
    return result
}
/// The same for what is known while the shader is written down: only one of both is written.
public func If(_ condition: Bool, _ yes: () -> Void, `else` no: () -> Void = {}) { if condition { yes() } else { no() } }
public func If<V: ShaderValue>(_ condition: Bool, _ yes: () -> V, `else` no: () -> V) -> V { if condition { yes() } else { no() } }

/// What `case` asks in a `switch` of an `@OnGPU` function.
public func Is<T: HostNumber>(_ x: Value<T>, _ y: Value<T>) -> bool { x == y }
public func Is<T: HostInteger>(_ x: Value<T>, _ range: Steps<T>) -> bool { x >= range.first && x < range.end }
@_disfavoredOverload public func Is<T: Equatable>(_ x: T, _ y: T) -> Bool { x == y }
@_disfavoredOverload public func Is<R: RangeExpression>(_ x: R.Bound, _ range: R) -> Bool { range.contains(x) }

/// Once, and again while the condition is so.
public func Repeat(_ body: () -> Void, while condition: @autoclosure () -> bool) { repeated(while: { true }, body) { If(!condition()) { Break() } } }

/// Again and again while the condition is so.
public func While(_ condition: @autoclosure () -> bool, _ body: () -> Void) { repeated(while: condition, body) {} }

private func repeated(while condition: () -> bool, _ body: () -> Void, next: () -> Void) {
    let loop = Recording.with { $0.beginLoop() }
    branch(!condition(), { Break() })
    body()
    Recording.with { $0.nextRound() }
    next()
    Recording.with { $0.endLoop(loop) }
}

/// From one whole number to another.
public struct Steps<T: HostInteger>: Sendable {
    var first: Value<T>, end: Value<T>, step: Value<T>
    /// Every `n`th of them.
    public func by(_ n: Value<T>) -> Steps { Steps(first: first, end: end, step: n) }
}
extension Value where T: HostInteger {
    @_disfavoredOverload public static func ..< (a: Value, b: Value) -> Steps<T> { Steps(first: a, end: b, step: 1) }
    @_disfavoredOverload public static func ... (a: Value, b: Value) -> Steps<T> { Steps(first: a, end: b + 1, step: 1) }
}
/// For each number, one after the other.
public func For<T>(_ steps: Steps<T>, _ body: (Value<T>) -> Void) {
    @Local var i = steps.first
    // It is less than the end in there, and nobody else can change it.
    let end = steps.end.node, isWhole = T.shaderType == .uint
    repeated(while: { i < steps.end }) {
        let now = i
        if isWhole {
            if !end.isKnown { Recording.with { $0.limit(now.node.ref, below: end.ref) } } else if end.bits.x > 0 { Recording.with { $0.limit(now.node.ref, to: UInt32(truncatingIfNeeded: end.bits.x - 1)) } }
        }
        body(now)
    } next: { i += steps.step }
}

/// The same as often as is known already. The numbers are `uint`s, unless they are used as something else.
public func For(_ range: Range<Int>, _ body: (uint) -> Void) {
    precondition(range.lowerBound >= 0 && range.upperBound <= Int(UInt32.max), "a uint can't be that")
    For(uint(range.lowerBound)..<uint(range.upperBound), body)
}

/// For everything that Swift can go through. It is all written down, one after the other.
@_disfavoredOverload public func For<S: Sequence>(_ all: S, _ body: (S.Element) -> Void) {
    Recording.with { $0.beginRounds() }
    for x in all { body(x); Recording.with { $0.nextOfRounds() } }
    Recording.with { $0.endRounds() }
}

/// Leaves the innermost loop, or goes on with its next round.
public func Break() { Recording.with { $0.leave() } }
public func Continue() { Recording.with { $0.again() } }

/// A piece of a shader that gives a value, and can do so from anywhere inside: `Function { give in If(x < 0) { give(0) }; give(sqrt(x)) }`.
public func Function<V: ShaderValue>(_ body: (Give<V>) -> Void) -> V {
    @Local var result = V(node: Node(known: V.shaderType, .zero))
    Scope { body(Give(result: _result, leave: $0)) }
    return result
}
/// A piece that can be left from anywhere inside.
public func Scope(_ body: (Leave) -> Void) {
    body(Leave(number: Recording.with { $0.beginScope() }))
    Recording.with { $0.endScope() }
}
public struct Leave: Sendable {
    let number: Int
    public func callAsFunction() { let n = number; Recording.with { $0.leave(n) } }
}
public struct Give<V: ShaderValue>: Sendable {
    let result: Local<V>, leave: Leave
    public func callAsFunction(_ x: V) { result.wrappedValue = x; leave() }
}
