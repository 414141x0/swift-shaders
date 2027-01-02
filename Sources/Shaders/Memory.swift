// Shaders/Memory.swift
// What is in memory: buffers of the host, and rooms of a thread or of a group of threads.
// An index never leads out of them. If it is too large, it is that of the last one.

public import ShaderIR

extension Value where T == UInt32 {
    /// The largest that it can be, as far as one can tell.
    package var largest: UInt32 { node.isKnown ? UInt32(truncatingIfNeeded: node.bits.x) : Recording.with { $0.largest(node.ref) } }
    /// Itself, or `last` if it is more than that. It costs nothing where one can tell that it isn't.
    package func upTo(_ last: uint) -> uint { last.node.isKnown && UInt64(largest) <= last.node.bits.x ? self : min(self, last) }
}

/// Some memory, and how much there is of it.
@usableFromInline package struct Memory: Sendable {
    package let pointer: Node, stride: Int
    /// Which of the buffers it is, from 1 on, or 0 if it is a room of the shader.
    package let number: Int
    package private(set) var count: uint
    /// The last one there is. If there are none, the host has made room for one.
    private let total: uint, last: uint
    private var start: uint?
    /// How many bytes of nothing but zeros are there if the array is an empty one. It is `nil` if there is room for one of them in any case.
    private var zeros: Int?
    /// Whether other groups see what is written here while they run.
    var isCoherent = false

    package init(pointer: Node, count: uint, stride: Int, number: Int = 0, zeros: Int? = nil) { self.zeros = zeros; self.pointer = pointer; self.count = count; self.stride = stride; self.number = number; total = count; last = count.node.isKnown ? uint(UInt32(truncatingIfNeeded: max(count.node.bits.x, 1) - 1)) : max(count, 1) - 1 }

    /// Where one of them is, or a part of it that is `offset` bytes behind its beginning.
    package func address(_ i: uint, _ type: ValueType, offset: Int = 0) -> Node {
        let i = start.map { $0 + i } ?? i
        // A loop over all of them never leads out.
        let isBelow = Recording.with { $0.isBelow(i.node.ref, total.node.ref) }, inside = isBelow ? i : i.upTo(last), isSafe = inside.node.ref == i.node.ref && inside.node.bits == i.node.bits
        if !isSafe, Recording.with({ $0.tells }) { tell(i) }
        return Recording.add(.address, .pointer(to: type, in: pointer.type.space), pointer, inside.node, x: stride, y: offset)
    }
    /// What is at a place, and zeros if the array is an empty one.
    fileprivate func value<V: ShaderValue>(_ i: uint, offset: Int = 0) -> V {
        func found() -> V { loaded(address(i, V.shaderType, offset: offset), isCoherent) }
        guard let zeros, offset + V.shaderType.byteCount > zeros, !Recording.with({ $0.isBelow((start.map { $0 + i } ?? i).node.ref, total.node.ref) }) else { return found() }
        return Function { give in If(total > 0) { give(found()) } }
    }
    /// The same for those who have made sure that there is one.
    package func place(_ i: uint, _ type: ValueType) -> Node { Recording.add(.address, .pointer(to: type, in: pointer.type.space), pointer, (start.map { $0 + i } ?? i).node, x: stride) }
    /// Says that there is no `i`, if there isn't, and if nobody said anything before.
    private func tell(_ i: uint) {
        If(i >= total) {
            let p = Recording.node(.pointer(to: .uint, in: .device)) { $0.input(.report, .pointer(to: .uint, in: .device)) }
            func word(_ n: Int) -> Node { Recording.add(.address, p.type, p, y: 4 * n) }
            If(Atomic<UInt32>(.memory(p)).exchange(1) == 0) { for (n, x) in [uint(number), i, total].enumerated() { Recording.add(.store, .nothing, word(n + 1), x.node) } }
        }
    }
    /// The same with values of another size.
    package func bound(stride n: Int) -> Memory {
        if n == stride { return self }
        let all = count * uint(stride) / uint(n)
        return start != nil ? Memory(pointer: address(0, pointer.type.pointee), count: all, stride: n, zeros: zeros) : Memory(pointer: pointer, count: all, stride: n, number: number, zeros: zeros)
    }
    /// An array that lies in a struct.
    func row(_ i: uint, _ offset: Int, _ count: Int, _ stride: Int) -> Memory {
        Memory(pointer: address(i, ValueType(.uint8), offset: offset), count: zeros == nil ? uint(count) : select(total > 0, uint(count), 0), stride: stride, zeros: zeros.map { max($0 - offset, 0) })
    }
    /// An array that is somewhere else, and of which a struct says where.
    func array(_ i: uint, _ offset: Int, _ stride: Int) -> Memory {
        let count: uint = value(i, offset: offset + 8)
        // Who says that there is nothing has zeros instead, and these are what one finds then.
        let pointer = Recording.add(.load, .pointer(to: ValueType(.uint8), in: .device), address(i, ValueType(.uint64), offset: offset), .none, count.node)
        return Memory(pointer: pointer, count: count, stride: stride, zeros: 12)
    }
    /// The same with nothing left out in front.
    package var whole: Memory { start == nil ? self : Memory(pointer: address(0, pointer.type.pointee), count: count, stride: stride, zeros: zeros) }
    /// Only so many of them.
    package func upTo(count n: uint) -> Memory { var m = self; m.count = count.node.isKnown && n.node.isKnown && n.node.bits.x <= count.node.bits.x ? n : min(n, count); return m }
    /// Does something with the place of `size` numbers in a row, if there are so many. It is moved back if it would lead beyond the end.
    func within(_ i: uint, _ size: uint, _ type: ValueType, _ body: (Node) -> Void) {
        let i = start.map { $0 + i } ?? i
        func address(_ i: uint) -> Node { Recording.add(.address, .pointer(to: type, in: pointer.type.space), pointer, i.node, x: stride) }
        if total.node.isKnown, size.node.isKnown, UInt64(i.largest) + size.node.bits.x <= total.node.bits.x { return body(address(i)) }
        If(total >= size) { body(address(min(i, total - size))) }
    }
    /// Two to four numbers that lie one after the other, without the distances that vectors of the host have.
    func several<V: HostVector>(_ i: uint) -> Vector<V> {
        @Local var v = Vector<V>(repeating: Value<V.Scalar>(node: Node(known: V.Scalar.shaderType, .zero)))
        within(i, uint(Int(V.shaderType.lanes)), V.shaderType) { v = Vector(node: Recording.add(.load, V.shaderType, $0, y: V.Scalar.shaderType.byteCount)) }
        return v
    }
    func setSeveral<V: HostVector>(_ v: Vector<V>, _ i: uint) { within(i, uint(Int(V.shaderType.lanes)), V.shaderType) { Recording.add(.store, .nothing, $0, v.node, y: V.Scalar.shaderType.byteCount) } }
    /// What is behind `i`, as if nothing were before it.
    package func from(_ i: uint) -> Memory { var m = self; m.start = start.map { $0 + i } ?? i; m.count = select(i < count, count - i, 0); return m }
}

private func loaded<V: ShaderValue>(_ p: Node, _ isCoherent: Bool = false) -> V { V(.load, p, x: isCoherent ? 1 : 0) }
private func store<V: ShaderValue>(_ x: V, at p: Node, _ isCoherent: Bool = false) { Recording.add(.store, .nothing, p, x.node, x: isCoherent ? 1 : 0) }

/// What a shader gets from the host and only reads.
public struct Reads<T>: Sendable {
    package let memory: Memory
    package init(memory m: Memory) { memory = m }
    public var count: uint { memory.count }
    /// Those from `i` on, as if nothing were before them.
    public func from(_ i: uint) -> Reads { Reads(memory: memory.from(i)) }
    /// A struct, whose fields can be read one by one.
    @_disfavoredOverload public subscript(i: uint) -> Element<T> { Element(memory: memory, index: i) }
}
extension Reads where T: HostValue {
    public subscript(i: uint) -> T.Shader { memory.value(i) }
    public subscript<I: HostInteger>(i: Value<I>) -> T.Shader { @_disfavoredOverload get { self[uint(i)] } }
}

/// Numbers that the program brings along itself: `let weights: Reads<Float> = [0.06, 0.24, 0.4, 0.24, 0.06]`. They are for a few hundred bytes that never change.
extension Reads: ExpressibleByArrayLiteral where T: HostValue {
    public init(known all: [T]) {
        precondition(!all.isEmpty, "a table has at least one number")
        let lanes = Int(T.shaderType.lanes), table = Program.Table(T.shaderType, all.flatMap { x in (0..<lanes).map { x.shaderBits[$0] } })
        let number = Recording.with { r in
            if let n = r.program.tables.firstIndex(of: table) { return n }
            r.program.tables.append(table)
            return r.program.tables.count - 1
        }
        self.init(memory: Memory(pointer: Recording.add(.table, .pointer(to: T.shaderType, in: .constant), x: number), count: uint(all.count), stride: T.shaderType.byteCount))
    }
    public init(arrayLiteral all: T...) { self.init(known: all) }
}
extension Reads where T: HostNumber {
    /// Two to four numbers from `i` on, as they lie one after the other: `heights[i, as: float4.self]`. If there aren't as many behind it, it is the last ones.
    public subscript<V: HostVector>(i: uint, as type: Vector<V>.Type) -> Vector<V> where V.Scalar == T { memory.several(i) }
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
    package let memory: Memory
    package init(memory m: Memory) { memory = m }
    public var count: uint { memory.count }
    public func from(_ i: uint) -> Shares { Shares(memory: memory.from(i)) }
    @_disfavoredOverload public subscript(i: uint) -> MutableElement<T> { MutableElement(memory: memory, index: i) }
}
extension Shares where T: HostValue {
    public subscript(i: uint) -> T.Shader {
        get { loaded(memory.address(i, T.shaderType), memory.isCoherent) }
        nonmutating set { store(newValue, at: memory.address(i, T.shaderType), memory.isCoherent) }
    }
    /// The same memory for groups that talk to each other while they run: with a ``fence(_:_:_:)`` between them, one sees what the other has written. Otherwise a core may keep it for itself
    /// until the job is done. It costs a way to the memory that all cores share, so use it for that alone.
    public var coherent: Shares { var m = memory; m.isCoherent = m.pointer.type.space == .device; return Shares(memory: m) }
    public subscript<I: HostInteger>(i: Value<I>) -> T.Shader { @_disfavoredOverload get { self[uint(i)] } nonmutating set { self[uint(i)] = newValue } }
}
extension Shares where T: HostNumber {
    public subscript<V: HostVector>(i: uint, as type: Vector<V>.Type) -> Vector<V> where V.Scalar == T { get { memory.several(i) } nonmutating set { memory.setSeveral(newValue, i) } }
}
extension Shares where T: HostAtomic {
    /// One that several threads can change at once without losing anything.
    public func atomic(_ i: uint) -> Atomic<T> { Atomic(.memory(memory.address(i, T.shaderType))) }
}

/// Where a thread is, as a place that no other thread has.
public struct Own: Sendable { package let index: uint, position: uint3 }

extension Reads {
    /// The same memory as values of another type. What is left over at the end is left out.
    public func bound<U>(to type: U.Type) -> Reads<U> { Reads<U>(memory: memory.bound(stride: MemoryLayout<U>.stride)) }
}

// MARK: Arrays in memory

/// Where an array is, as a value that can itself be in an array or in a struct. So shaders find their way from one to the next, without being told about all of them.
///
/// The host makes it of an array that it has. One that is all zeros has nothing in it, and who looks there all the same finds zeros.
@frozen public struct StoredArray<T>: BitwiseCopyable, Sendable {
    public let address: UInt64, count: UInt32
    public init(address: UInt64, count: UInt32) { self.address = address; self.count = count }
}

// MARK: Structs

/// A struct of the host, as it lies in memory there. Its fields are read by their names.
@dynamicMemberLookup public struct Element<T>: Sendable {
    let memory: Memory, index: uint
    var offset = 0
    @usableFromInline func value<U: HostValue>(_ type: U.Type, at n: Int?) -> U.Shader { memory.value(index, offset: offset + (n ?? 0)) }
    @usableFromInline func part<U>(at n: Int?) -> Element<U> { Element<U>(memory: memory, index: index, offset: offset + (n ?? 0)) }
    public subscript<U: HostValue>(dynamicMember field: KeyPath<T, U>) -> U.Shader { @_transparent get { value(U.self, at: MemoryLayout<T>.offset(of: field)) } }
    @_disfavoredOverload public subscript<U>(dynamicMember field: KeyPath<T, U>) -> Element<U> { @_transparent get { part(at: MemoryLayout<T>.offset(of: field)) } }
    public subscript<U>(dynamicMember field: KeyPath<T, StoredArray<U>>) -> Reads<U> { @_transparent get { array(at: MemoryLayout<T>.offset(of: field)) } }
    /// Several that lie in the struct itself.
    public subscript<let n: Int, U>(dynamicMember field: KeyPath<T, InlineArray<n, U>>) -> Reads<U> { @_transparent get { row(at: MemoryLayout<T>.offset(of: field), count: n) } }
    @usableFromInline func row<U>(at n: Int?, count: Int) -> Reads<U> { Reads(memory: memory.row(index, offset + (n ?? 0), count, MemoryLayout<U>.stride)) }
    @usableFromInline func array<U>(at n: Int?) -> Reads<U> { Reads<U>(memory: memory.array(index, offset + (n ?? 0), MemoryLayout<U>.stride)) }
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
    public subscript<let n: Int, U>(dynamicMember field: KeyPath<T, InlineArray<n, U>>) -> Shares<U> { @_transparent get { row(at: MemoryLayout<T>.offset(of: field), count: n) } }
    @usableFromInline func row<U>(at n: Int?, count: Int) -> Shares<U> { Shares(memory: memory.row(index, offset + (n ?? 0), count, MemoryLayout<U>.stride)) }
}

// MARK: Atomics

/// What several threads can change at once: whole numbers and floats of 32 bits, and whole numbers of 64 bits, of which only the least or the largest can be kept.
public protocol HostAtomic: HostNumberProtocol {}
public protocol HostAtomicWord: HostAtomic {}
extension Int32: HostAtomicWord {}
extension UInt32: HostAtomicWord {}
extension Float: HostAtomicWord {}
extension UInt64: HostAtomic {}

/// A place in memory that several threads can change at once without losing anything. Each change gives what was there before.
public struct Atomic<T: HostScalar>: Sendable {
    enum Place { case memory(Node), pixel(Node, Node, Node, Node) }
    let place: Place
    init(_ p: Place) { place = p }
    fileprivate func change(_ k: AtomicKind, _ x: Node = .none, _ expected: Node = .none, type: ValueType = T.shaderType) -> Node {
        switch place {
        case .memory(let p): Recording.add(.atomic, type, p, x, expected, x: Int(k.rawValue))
        case .pixel(let t, let pixel, let side, let layer): Recording.add(.textureAtomic, type, t, uint(UInt32(k.rawValue)).node, many: [pixel, side, layer, x, expected])
        }
    }
}
extension Atomic where T: HostAtomicWord {
    public func load() -> Value<T> { Value(node: change(.load)) }
    public func store(_ x: Value<T>) { _ = change(.store, x.node, type: .nothing) }
    @discardableResult public func exchange(_ x: Value<T>) -> Value<T> { Value(node: change(.exchange, x.node)) }
    @discardableResult public func add(_ x: Value<T>) -> Value<T> { Value(node: change(.add, x.node)) }
    @discardableResult public func subtract(_ x: Value<T>) -> Value<T> { Value(node: change(.subtract, x.node)) }
}
extension Atomic where T: HostAtomicWord & FixedWidthInteger {
    /// Writes `x` if `expected` is there, and may fail now and then even so. It was written if the result is what was expected.
    public func exchange(_ x: Value<T>, ifItIs expected: Value<T>) -> Value<T> { Value(node: change(.compareExchange, x.node, expected.node)) }
    @discardableResult public func min(_ x: Value<T>) -> Value<T> { Value(node: change(.min, x.node)) }
    @discardableResult public func max(_ x: Value<T>) -> Value<T> { Value(node: change(.max, x.node)) }
    @discardableResult public func and(_ x: Value<T>) -> Value<T> { Value(node: change(.and, x.node)) }
    @discardableResult public func or(_ x: Value<T>) -> Value<T> { Value(node: change(.or, x.node)) }
    @discardableResult public func xor(_ x: Value<T>) -> Value<T> { Value(node: change(.xor, x.node)) }
}
extension Atomic where T == UInt64 {
    /// Keeps the smaller one of both, or the larger one, without saying what was there. That is enough to find the nearest of many things, with its number in the lower half.
    public func keepLeast(_ x: ulong) { _ = change(.min, x.node, type: .nothing) }
    public func keepMost(_ x: ulong) { _ = change(.max, x.node, type: .nothing) }
}

/// Says what other threads may count on: what this one has written before it is there for those who see something that it wrote behind it, and the other way round.
/// It doesn't wait for anybody.
/// - Parameter reach: Who counts on it. Those of other groups need `.device`.
public func fence(_ memory: BarrierMemory = .device, _ order: Order = .sequential, _ reach: Reach = .device) { Recording.add(.fence, .nothing, x: memory.rawValue, y: Int(order.rawValue | reach.rawValue << 3)) }
/// Waits until all threads of the group, or of the SIMD group, have come there. Then all see what was written.
public func barrier(_ memory: BarrierMemory = .group, ofSIMDGroup: Bool = false) { Recording.add(.barrier, .nothing, x: memory.rawValue, y: ofSIMDGroup ? 1 : 0) }
public struct BarrierMemory: OptionSet, Sendable {
    public var rawValue: Int
    public init(rawValue: Int) { self.rawValue = rawValue }
    public static let device = BarrierMemory(rawValue: 1), group = BarrierMemory(rawValue: 2), textures = BarrierMemory(rawValue: 4)
    /// What each pixel keeps on its tile, and what an object shader hands on.
    public static let tile = BarrierMemory(rawValue: 8), payload = BarrierMemory(rawValue: 16)
}

// MARK: Rooms

/// `count` values that only this thread has. What is in them at first isn't known.
public func room<V: StoredValue>(_ type: V.Type, count: Int) -> Shares<V.Host> { made(.room, count) }
extension FragmentInputs {
    /// Memory of the tile that the pixel is on, which stays from one shader to the next as long as a picture is drawn: a kernel for tiles finds the lights of each, and the pixels read which.
    /// Nothing of it goes to other memory. Who knows the same `number` shares it.
    public func tileRoom<V: StoredValue>(_ type: V.Type, count: Int, number: Int = 0) -> Shares<V.Host> { tileMemory(count, number) }
}
extension KernelInputs {
    /// For a kernel that runs for each tile: memory that it shares with the shaders that draw there.
    public func tileRoom<V: StoredValue>(_ type: V.Type, count: Int, number: Int = 0) -> Shares<V.Host> { tileMemory(count, number) }
}
private func tileMemory<T: HostValue>(_ count: Int, _ number: Int) -> Shares<T> {
    precondition(count > 0 && 0..<31 ~= number, "a tile has up to 31 rooms, each with space for at least one")
    let t = ValueType.pointer(to: T.shaderType, in: .group), size = T.shaderType.byteCount
    let p = Recording.node(t) { r in r.program.tileRooms[number] = max(r.program.tileRooms[number] ?? 0, (count * size + 15) & ~15); return r.input(.tileRoom(number), t) }
    return Shares(memory: Memory(pointer: p, count: uint(count), stride: size))
}
/// `count` values that all threads of a group have.
public func groupRoom<V: StoredValue>(_ type: V.Type, count: Int) -> Shares<V.Host> { made(.groupRoom, count) }
private func made<T: HostValue>(_ op: Op, _ count: Int) -> Shares<T> {
    precondition(count > 0, "a room has space for at least one")
    let p = Recording.add(op, .pointer(to: T.shaderType, in: op == .room ? .thread : .group), x: count)
    return Shares(memory: Memory(pointer: p, count: uint(count), stride: T.shaderType.byteCount))
}
