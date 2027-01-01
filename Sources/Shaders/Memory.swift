// Shaders/Memory.swift
// What is in memory: buffers of the host, and rooms of a thread or of a group of threads.
// An index never leads out of them. If it is too large, it is that of the last one.

import ShaderIR

extension Value where T == UInt32 {
    /// The largest that it can be, as far as one can tell.
    var largest: UInt32 { node.isKnown ? node.bits.x : Recording.with { $0.largest(node.ref) } }
    /// Itself, or `last` if it is more than that. It costs nothing where one can tell that it isn't.
    func upTo(_ last: uint) -> uint { last.node.isKnown && largest <= last.node.bits.x ? self : min(self, last) }
}

/// Some memory, and how much there is of it.
@usableFromInline struct Memory: Sendable {
    let pointer: Node, stride: Int
    /// Which of the buffers it is, from 1 on, or 0 if it is a room of the shader.
    let number: Int
    var count: uint
    /// The last one there is. If there are none, the host has made room for one.
    private let total: uint, last: uint
    private var start: uint?

    init(pointer: Node, count: uint, stride: Int, number: Int = 0) { self.pointer = pointer; self.count = count; self.stride = stride; self.number = number; total = count; last = count.node.isKnown ? uint(max(count.node.bits.x, 1) - 1) : max(count, 1) - 1 }

    /// Where one of them is, or a part of it that is `offset` bytes behind its beginning.
    func address(_ i: uint, _ type: ValueType, offset: Int = 0) -> Node {
        let i = start.map { $0 + i } ?? i
        let inside = i.upTo(last), isSafe = inside.node.ref == i.node.ref && inside.node.bits == i.node.bits
        if !isSafe, Recording.with({ $0.tells }) { tell(i) }
        return Recording.add(.address, .pointer(to: type, in: pointer.type.space), pointer, inside.node, x: stride, y: offset)
    }
    /// Says that there is no `i`, if there isn't, and if nobody said anything before.
    private func tell(_ i: uint) {
        If(i >= total) {
            let p = Recording.node(.pointer(to: .uint, in: .device)) { $0.input(.report, .pointer(to: .uint, in: .device)) }
            func word(_ n: Int) -> Node { Recording.add(.address, p.type, p, y: 4 * n) }
            If(Atomic<UInt32>(pointer: p).exchange(1) == 0) { for (n, x) in [uint(number), i, total].enumerated() { Recording.add(.store, .nothing, word(n + 1), x.node) } }
        }
    }
    /// The same with values of another size.
    func bound(stride n: Int) -> Memory {
        if n == stride { return self }
        let all = count * uint(stride) / uint(n)
        return start.map { Memory(pointer: Recording.add(.address, pointer.type, pointer, $0.node, x: stride), count: all, stride: n) } ?? Memory(pointer: pointer, count: all, stride: n, number: number)
    }
    /// What is behind `i`, as if nothing were before it.
    func from(_ i: uint) -> Memory { var m = self; m.start = start.map { $0 + i } ?? i; m.count = select(i < count, count - i, 0); return m }
}

private func loaded<V: ShaderValue>(_ p: Node) -> V { V(.load, p) }
private func store<V: ShaderValue>(_ x: V, at p: Node) { Recording.add(.store, .nothing, p, x.node) }

/// What a shader gets from the host and only reads.
public struct Reads<T>: Sendable {
    let memory: Memory
    public var count: uint { memory.count }
    /// Those from `i` on, as if nothing were before them.
    public func from(_ i: uint) -> Reads { Reads(memory: memory.from(i)) }
    /// A struct, whose fields can be read one by one.
    @_disfavoredOverload public subscript(i: uint) -> Element<T> { Element(memory: memory, index: i) }
}
extension Reads where T: HostValue {
    public subscript(i: uint) -> T.Shader { loaded(memory.address(i, T.shaderType)) }
    public subscript<I: HostInteger>(i: Value<I>) -> T.Shader { @_disfavoredOverload get { self[uint(i)] } }
}

/// What each thread writes at its own place, and nobody else. So it doesn't matter who is first.
public struct Writes<T>: Sendable {
    let memory: Memory, each: Int
    public var count: uint { memory.count }
    private func first(_ own: Own) -> uint { each == 1 ? own.index : own.index * uint(each) }
    @_disfavoredOverload public subscript(own: Own) -> MutableElement<T> { MutableElement(memory: memory, index: first(own)) }
}
extension Writes where T: HostValue {
    public subscript(own: Own) -> T.Shader {
        get { loaded(memory.address(first(own), T.shaderType)) }
        nonmutating set { store(newValue, at: memory.address(first(own), T.shaderType)) }
    }
    /// One of several that a thread has.
    public subscript(own: Own, i: uint) -> T.Shader {
        get { loaded(memory.address(first(own) + i.upTo(uint(each - 1)), T.shaderType)) }
        nonmutating set { store(newValue, at: memory.address(first(own) + i.upTo(uint(each - 1)), T.shaderType)) }
    }
}

/// What all threads read and write, anywhere. What one writes, others see only after a barrier; who writes to the same place last isn't known.
public struct Shares<T>: Sendable {
    let memory: Memory
    public var count: uint { memory.count }
    public func from(_ i: uint) -> Shares { Shares(memory: memory.from(i)) }
    @_disfavoredOverload public subscript(i: uint) -> MutableElement<T> { MutableElement(memory: memory, index: i) }
}
extension Shares where T: HostValue {
    public subscript(i: uint) -> T.Shader {
        get { loaded(memory.address(i, T.shaderType)) }
        nonmutating set { store(newValue, at: memory.address(i, T.shaderType)) }
    }
    public subscript<I: HostInteger>(i: Value<I>) -> T.Shader { @_disfavoredOverload get { self[uint(i)] } nonmutating set { self[uint(i)] = newValue } }
}
extension Shares where T: HostInteger {
    /// One that several threads can change at once without losing anything.
    public func atomic(_ i: uint) -> Atomic<T> { Atomic(pointer: memory.address(i, T.shaderType)) }
}

/// Where a thread is, as a place that no other thread has.
public struct Own: Sendable { let index: uint, position: uint2 }

extension Reads {
    /// The same memory as values of another type. What is left over at the end is left out.
    public func bound<U>(to type: U.Type) -> Reads<U> { Reads<U>(memory: memory.bound(stride: MemoryLayout<U>.stride)) }
}

// MARK: Arrays in memory

/// Where an array is, as a value that can itself be in an array or in a struct. So shaders find their way from one to the next, without being told about all of them.
///
/// The host makes it of an array that it has. One that is all zeros has nothing in it.
@frozen public struct StoredArray<T>: BitwiseCopyable, Sendable {
    public let address: UInt64, count: UInt32
    public init(address: UInt64, count: UInt32) { self.address = address; self.count = count }
}

// MARK: Structs

/// A struct of the host, as it lies in memory there. Its fields are read by their names.
@dynamicMemberLookup public struct Element<T>: Sendable {
    let memory: Memory, index: uint
    var offset = 0
    @usableFromInline func value<U: HostValue>(_ type: U.Type, at n: Int?) -> U.Shader { loaded(memory.address(index, U.shaderType, offset: offset + (n ?? 0))) }
    @usableFromInline func part<U>(at n: Int?) -> Element<U> { Element<U>(memory: memory, index: index, offset: offset + (n ?? 0)) }
    public subscript<U: HostValue>(dynamicMember field: KeyPath<T, U>) -> U.Shader { @_transparent get { value(U.self, at: MemoryLayout<T>.offset(of: field)) } }
    @_disfavoredOverload public subscript<U>(dynamicMember field: KeyPath<T, U>) -> Element<U> { @_transparent get { part(at: MemoryLayout<T>.offset(of: field)) } }
    public subscript<U>(dynamicMember field: KeyPath<T, StoredArray<U>>) -> Reads<U> { @_transparent get { array(at: MemoryLayout<T>.offset(of: field)) } }
    @usableFromInline func array<U>(at n: Int?) -> Reads<U> {
        let start = offset + (n ?? 0), stride = MemoryLayout<U>.stride, type = ValueType.pointer(to: ValueType(.uint8), in: .device)
        let pointer = Recording.add(.load, type, memory.address(index, ValueType(.uint64), offset: start)), count: uint = loaded(memory.address(index, .uint, offset: start + 8))
        return Reads<U>(memory: Memory(pointer: pointer, count: count, stride: stride))
    }
}
@dynamicMemberLookup public struct MutableElement<T>: Sendable {
    let memory: Memory, index: uint
    var offset = 0
    @usableFromInline func value<U: HostValue>(_ type: U.Type, at n: Int?) -> U.Shader { loaded(memory.address(index, U.shaderType, offset: offset + (n ?? 0))) }
    @usableFromInline func set<U: HostValue>(_ type: U.Type, at n: Int?, _ x: U.Shader) { store(x, at: memory.address(index, U.shaderType, offset: offset + (n ?? 0))) }
    public subscript<U: HostValue>(dynamicMember field: KeyPath<T, U>) -> U.Shader {
        @_transparent get { value(U.self, at: MemoryLayout<T>.offset(of: field)) }
        @_transparent nonmutating set { set(U.self, at: MemoryLayout<T>.offset(of: field), newValue) }
    }
}

// MARK: Atomics

public struct Atomic<T: HostInteger>: Sendable {
    let pointer: Node
    private func change(_ k: AtomicKind, _ x: Value<T> = 0, _ expected: Node = .none) -> Value<T> { Value(.atomic, pointer, x.node, expected, x: Int(k.rawValue)) }
    public func load() -> Value<T> { change(.load) }
    public func store(_ x: Value<T>) { Recording.add(.atomic, .nothing, pointer, x.node, x: Int(AtomicKind.store.rawValue)) }
    /// Each of these gives what was there before.
    @discardableResult public func add(_ x: Value<T>) -> Value<T> { change(.add, x) }
    @discardableResult public func subtract(_ x: Value<T>) -> Value<T> { change(.subtract, x) }
    @discardableResult public func min(_ x: Value<T>) -> Value<T> { change(.min, x) }
    @discardableResult public func max(_ x: Value<T>) -> Value<T> { change(.max, x) }
    @discardableResult public func and(_ x: Value<T>) -> Value<T> { change(.and, x) }
    @discardableResult public func or(_ x: Value<T>) -> Value<T> { change(.or, x) }
    @discardableResult public func xor(_ x: Value<T>) -> Value<T> { change(.xor, x) }
    @discardableResult public func exchange(_ x: Value<T>) -> Value<T> { change(.exchange, x) }
    /// Writes `x` if `expected` is there, and may fail now and then even so. It was written if the result is what was expected.
    public func exchange(_ x: Value<T>, ifItIs expected: Value<T>) -> Value<T> { change(.compareExchange, x, expected.node) }
}

/// Waits until all threads of the group, or of the SIMD group, have come there. Then all see what was written.
public func barrier(_ memory: BarrierMemory = .group, ofSIMDGroup: Bool = false) { Recording.add(.barrier, .nothing, x: memory.rawValue, y: ofSIMDGroup ? 1 : 0) }
public struct BarrierMemory: OptionSet, Sendable {
    public var rawValue: Int
    public init(rawValue: Int) { self.rawValue = rawValue }
    public static let device = BarrierMemory(rawValue: 1), group = BarrierMemory(rawValue: 2), textures = BarrierMemory(rawValue: 4)
}

// MARK: Rooms

/// `count` values that only this thread has. What is in them at first isn't known.
public func room<V: StoredValue>(_ type: V.Type, count: Int) -> Shares<V.Host> { made(.room, count) }
/// `count` values that all threads of a group have.
public func groupRoom<V: StoredValue>(_ type: V.Type, count: Int) -> Shares<V.Host> { made(.groupRoom, count) }
private func made<T: HostValue>(_ op: Op, _ count: Int) -> Shares<T> {
    precondition(count > 0, "a room has space for at least one")
    let p = Recording.add(op, .pointer(to: T.shaderType, in: op == .room ? .thread : .group), x: count)
    return Shares(memory: Memory(pointer: p, count: uint(count), stride: T.shaderType.byteCount))
}
