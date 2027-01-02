// Shaders/Recording.swift
// The program that is being written down. One after the other: while one is, no other can be.

public import ShaderIR
import Sync

/// Where a value comes from: a place in the program that is being written down, or bits that are known already.
public struct Node: Sendable {
    package var ref = Ref.none, recording: UInt32 = 0
    public let type: ValueType
    package var bits = SIMD4<UInt64>.zero
    @usableFromInline package init(known type: ValueType, _ bits: SIMD4<UInt64>) { self.type = type; self.bits = bits }
    fileprivate init(_ r: Ref, _ type: ValueType, _ recording: UInt32) { ref = r; self.type = type; self.recording = recording }
    @usableFromInline package static var none: Node { Node(known: .nothing, .zero) }
    package var isKnown: Bool { ref == Ref.none }
    /// Whether both are the same value of the same program, or the same number that is known.
    public func isSame(as o: Node) -> Bool { ref == o.ref && recording == o.recording && type == o.type && (!isKnown || bits == o.bits) }
}

/// The program that is being written down, for all modules of this package.
package enum Recording {
    private struct State { var recorder: Recorder?, serial: UInt32 = 0, ways: [Way] = [] }
    /// How to go back through a value, if somebody has said so: what it counts as made of, and how much the end changes with that.
    struct Way: Sendable { let to: [Node], back: @Sendable (_ slope: Node) -> [Node] }
    private static let turn = Mutex<Void>(()), state = Mutex(State())

    /// Writes down what `body` does.
    static func record(_ name: String, _ stage: Stage, group: Int, tells: Bool, _ body: () -> [(Output, Node)]) -> Program {
        turn.withLock { _ in
            state.withLock { $0.serial &+= 1; $0.ways = []; $0.recorder = Recorder(name: name, stage: stage, group: group, tells: tells) }
            let outputs = body()
            return state.withLock { s in
                let out = outputs.map { ($0.0, ref($0.1, &s)) }
                guard var r = s.recorder.take() else { preconditionFailure("nothing is being written down") }
                r.finish(with: out)
                return r.finished()
            }
        }
    }
    /// Writes a program down once more, with what `body` puts beside its steps.
    static func record(beside other: Program, _ body: () -> Void) -> Program {
        turn.withLock { _ in
            state.withLock { $0.serial &+= 1; $0.ways = []; $0.recorder = Recorder(beside: other) }
            body()
            return state.withLock { s in
                guard let r = s.recorder.take() else { preconditionFailure("nothing is being written down") }
                return r.finished(without: other.instructions.count)
            }
        }
    }
    /// Does something with the recorder.
    package static func with<R>(_ body: (inout Recorder) -> R) -> R {
        state.withLock { s in
            guard s.recorder != nil else { preconditionFailure("values of a shader can only be used while the shader is written down") }
            return body(&s.recorder!)
        }
    }
    /// The same for something that gives a value.
    package static func node(_ type: ValueType, _ body: (inout Recorder) -> Ref) -> Node {
        state.withLock { s in
            guard s.recorder != nil else { preconditionFailure("values of a shader can only be used while the shader is written down") }
            return Node(body(&s.recorder!), type, s.serial)
        }
    }
    /// What is at a place in the program.
    static func node(of r: Ref) -> Node { state.withLock { s in Node(r, s.recorder?.type(r) ?? .nothing, s.serial) } }
    private static func ref(_ n: Node, _ s: inout State) -> Ref {
        if !n.isKnown {
            precondition(n.recording == s.serial, "a value of one shader was used in another")
            precondition(s.recorder?.isThere(n.ref) ?? false, "what was worked out in an `If` or a loop isn't there outside of it: put it into a variable with `@Local`")
            return n.ref
        }
        return n.type == .nothing ? .none : s.recorder!.constant(Constant(n.type, n.bits))
    }
    /// The same value with a way back of its own.
    static func node(_ y: Node, to others: [Node], _ back: @escaping @Sendable (_ slope: Node) -> [Node]) -> Node {
        let a = ref(y)
        return state.withLock { s in
            guard s.recorder != nil else { preconditionFailure("values of a shader can only be used while the shader is written down") }
            s.ways.append(Way(to: others, back: back))
            return Node(s.recorder!.add(Instruction(.reinterpret, y.type, a, x: 2, y: Int32(s.ways.count - 1))), y.type, s.serial)
        }
    }
    static var ways: [Way] { state.withLock { $0.ways } }
    package static func ref(_ n: Node) -> Ref {
        state.withLock { s in
            guard s.recorder != nil else { preconditionFailure("values of a shader can only be used while the shader is written down") }
            return ref(n, &s)
        }
    }
    @discardableResult package static func add(_ op: Op, _ type: ValueType, _ a: Node = .none, _ b: Node = .none, _ c: Node = .none, x: Int = 0, y: Int = 0, function: Function = .sin) -> Node {
        if let known = folded(op, type, a, b, c, function) { return known }
        return state.withLock { s in
            guard s.recorder != nil else { preconditionFailure("values of a shader can only be used while the shader is written down") }
            let (i, j, k) = (ref(a, &s), ref(b, &s), ref(c, &s))
            return Node(s.recorder!.add(Instruction(op, type, i, j, k, x: Int32(truncatingIfNeeded: x), y: Int32(truncatingIfNeeded: y), function: function)), type, s.serial)
        }
    }
    @discardableResult package static func add(_ op: Op, _ type: ValueType, _ a: Node, _ b: Node = .none, _ c: Node = .none, many: [Node]) -> Node {
        state.withLock { s in
            guard s.recorder != nil else { preconditionFailure("values of a shader can only be used while the shader is written down") }
            let (i, j, k) = (ref(a, &s), ref(b, &s), ref(c, &s)), rest = many.map { ref($0, &s) }
            return Node(s.recorder!.add(op, type, i, j, k, many: rest), type, s.serial)
        }
    }
}

/// Nothing in it is computed in another order than it is written, and what isn't a number stays so: for sums that keep what was lost, or for questions about ∞.
/// Everywhere else the GPU may change the order, unless the whole shader is `precise`.
public func precisely<R>(_ body: () -> R) -> R { computing(.precise, body) }
/// Nothing in it is ∞ or not a number, and the GPU may count on that. If something is after all, anything may come out.
///
/// Everywhere else the GPU may change the order of sums, but ∞ and NaN stay what they are. So this gains little, and is for those who know their numbers.
public func assumingFinite<R>(_ body: () -> R) -> R { computing(.finite, body) }
private func computing<R>(_ mode: MathMode, _ body: () -> R) -> R {
    let before = Recording.with { r in let b = r.math; r.math = mode; return b }
    defer { Recording.with { $0.math = before } }
    return body()
}
