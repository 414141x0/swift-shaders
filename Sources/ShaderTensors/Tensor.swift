// ShaderTensors/Tensor.swift
// Numbers with several indices. They lie in the memory of the host, one row after the other, so that the host, the CPU and every shader see the same.

import ShaderIR
public import Shaders

/// What may be done with the numbers of a tensor.
public protocol TensorAccess: Sendable {}
public enum TensorReading: TensorAccess {}
public enum TensorWriting: TensorAccess {}
public enum TensorSharing: TensorAccess {}

/// A tensor that is only read: `let weights: Tensor<Float16, 2>`, and then `weights[row, column]`.
public typealias Tensor<T: HostNumber, let rank: Int> = TensorOf<TensorReading, T, rank>
/// One of which each thread writes the number at its own place. It has the shape of the threads: the last index is the first of their directions.
public typealias OwnTensor<T: HostNumber, let rank: Int> = TensorOf<TensorWriting, T, rank>
/// One that all threads read and write anywhere.
public typealias MutableTensor<T: HostNumber, let rank: Int> = TensorOf<TensorSharing, T, rank>

/// Numbers with `rank` indices, of which the last one goes along a row without gaps. All others can have any distance, so that it can be a part of a larger one.
///
/// What is known of its shape while the shader is written down is worked out then: the same shader is a general one, or one for that shape alone.
public struct TensorOf<Access: TensorAccess, T: HostNumber, let rank: Int>: ShaderArgument {
    let memory: Memory
    /// How many there are of each index, and how far one is from the next in memory.
    public let shape: [uint], strides: [uint]

    init(memory m: Memory, shape: [uint], strides: [uint]) { memory = m; self.shape = shape; self.strides = strides }
    /// The memory, `rank` numbers for the shape, and the distances of all indices but the last, which is 1.
    public init(from inputs: some ShaderInputs) {
        precondition(rank >= 1 && rank <= 8, "a tensor has one to eight indices")
        let isWriting = Access.self == TensorWriting.self, kind = Access.self == TensorReading.self ? Field.Kind.reads : .writes
        memory = inputs.buffer(kind, T.shaderType, T.shaderType.byteCount, each: isWriting ? 1 : 0)
        shape = (0..<rank).map { _ in inputs.value() }
        strides = (1..<max(rank, 1)).map { _ in inputs.value() } + [1]
    }
    /// The same with a shape that is known while the shader is written down. The host has to keep to it.
    public func known(shape s: [Int]) -> Self {
        precondition(s.count == rank, "each index has its number")
        return Self(memory: memory, shape: s.map { uint($0) }, strides: s.indices.map { i in uint(s[(i + 1)...].reduce(1, *)) })
    }

    /// How many numbers there are.
    public var count: uint { shape.dropFirst().reduce(shape[0], *) }
    /// Where in memory one of them is.
    func place(_ i: [uint]) -> uint {
        precondition(i.count <= rank, "there are fewer indices")
        return i.indices.dropFirst().reduce(i[0] * strides[0]) { $0 + i[$1] * strides[$1] }
    }
    /// All behind the first index.
    func part(_ i: uint) -> (Memory, [uint], [uint]) { (memory.from(i * strides[0]), Array(shape.dropFirst()), Array(strides.dropFirst())) }
    func row(_ i: [uint]) -> Memory { memory.from(place(i)).upTo(count: shape[rank - 1]) }
}

// MARK: To read

extension TensorOf where Access == TensorReading {
    /// Any of them, with as many indices as there are. An index that is too large leads to another number in its memory, never out of it: each number costs one comparison, however many indices it has.
    public subscript(at i: [uint]) -> Value<T> { precondition(i.count == rank, "a number has all indices"); return Reads<T>(memory: memory)[place(i)] }
    /// Several that lie in a row, from there on.
    public subscript<V: HostVector>(at i: [uint], as type: Vector<V>.Type) -> Vector<V> where V.Scalar == T { Reads<T>(memory: memory)[place(i), as: type] }
}
extension TensorOf where Access == TensorReading, rank == 1 {
    public subscript(i: uint) -> Value<T> { self[at: [i]] }
    public var row: Reads<T> { Reads(memory: row([])) }
}
extension TensorOf where Access == TensorReading, rank == 2 {
    public subscript(i: uint, j: uint) -> Value<T> { self[at: [i, j]] }
    /// One row of it.
    public subscript(i: uint) -> Reads<T> { Reads(memory: row([i])) }
}
extension TensorOf where Access == TensorReading, rank == 3 {
    public subscript(i: uint, j: uint, k: uint) -> Value<T> { self[at: [i, j, k]] }
    public subscript(i: uint, j: uint) -> Reads<T> { Reads(memory: row([i, j])) }
    /// One of the matrices that it is made of.
    public subscript(i: uint) -> Tensor<T, 2> { let p = part(i); return Tensor<T, 2>(memory: p.0, shape: p.1, strides: p.2) }
}
extension TensorOf where Access == TensorReading, rank == 4 {
    public subscript(i: uint, j: uint, k: uint, l: uint) -> Value<T> { self[at: [i, j, k, l]] }
    public subscript(i: uint) -> Tensor<T, 3> { let p = part(i); return Tensor<T, 3>(memory: p.0, shape: p.1, strides: p.2) }
}
extension TensorOf where Access == TensorReading, rank == 2, T: HostFraction {
    /// Eight by eight numbers, for the threads of a SIMD group. It is zero if there is no room for them.
    public func matrix(at i: uint, _ j: uint, transposed: Bool = false) -> SIMDGroupMatrix<T> { Reads<T>(memory: memory).matrix(at: place([i, j]), row: strides[0], transposed: transposed) }
}

// MARK: To write

extension TensorOf where Access == TensorWriting {
    /// The place of this thread: where it is in the grid of threads, whose first direction goes along the rows. So these tensors have up to three indices.
    public subscript(own: Own) -> Value<T> {
        get { Reads<T>(memory: memory)[place(own)] }
        nonmutating set { Shares<T>(memory: memory)[place(own)] = newValue }
    }
    private func place(_ own: Own) -> uint {
        precondition(rank <= 3, "threads have three directions")
        return place((0..<rank).map { own.position[rank - 1 - $0] })
    }
}
extension TensorOf where Access == TensorSharing {
    public subscript(at i: [uint]) -> Value<T> {
        get { precondition(i.count == rank, "a number has all indices"); return Shares<T>(memory: memory)[place(i)] }
        nonmutating set { precondition(i.count == rank, "a number has all indices"); Shares<T>(memory: memory)[place(i)] = newValue }
    }
    public subscript<V: HostVector>(at i: [uint], as type: Vector<V>.Type) -> Vector<V> where V.Scalar == T {
        get { Shares<T>(memory: memory)[place(i), as: type] }
        nonmutating set { Shares<T>(memory: memory)[place(i), as: type] = newValue }
    }
}
extension TensorOf where Access == TensorSharing, T: HostAtomic {
    /// One that several threads can change at once without losing anything.
    public func atomic(at i: [uint]) -> Atomic<T> { Shares<T>(memory: memory).atomic(place(i)) }
}
extension TensorOf where Access == TensorSharing, rank == 1 {
    public subscript(i: uint) -> Value<T> { get { self[at: [i]] } nonmutating set { self[at: [i]] = newValue } }
}
extension TensorOf where Access == TensorSharing, rank == 2 {
    public subscript(i: uint, j: uint) -> Value<T> { get { self[at: [i, j]] } nonmutating set { self[at: [i, j]] = newValue } }
    public subscript(i: uint) -> Shares<T> { Shares(memory: row([i])) }
}
extension TensorOf where Access == TensorSharing, rank == 3 {
    public subscript(i: uint, j: uint, k: uint) -> Value<T> { get { self[at: [i, j, k]] } nonmutating set { self[at: [i, j, k]] = newValue } }
    public subscript(i: uint, j: uint) -> Shares<T> { Shares(memory: row([i, j])) }
    public subscript(i: uint) -> MutableTensor<T, 2> { let p = part(i); return MutableTensor<T, 2>(memory: p.0, shape: p.1, strides: p.2) }
}
extension TensorOf where Access == TensorSharing, rank == 4 {
    public subscript(i: uint, j: uint, k: uint, l: uint) -> Value<T> { get { self[at: [i, j, k, l]] } nonmutating set { self[at: [i, j, k, l]] = newValue } }
    public subscript(i: uint) -> MutableTensor<T, 3> { let p = part(i); return MutableTensor<T, 3>(memory: p.0, shape: p.1, strides: p.2) }
}
extension TensorOf where Access == TensorSharing, rank == 2, T: HostFraction {
    public func matrix(at i: uint, _ j: uint, transposed: Bool = false) -> SIMDGroupMatrix<T> { Shares<T>(memory: memory).matrix(at: place([i, j]), row: strides[0], transposed: transposed) }
    public func setMatrix(_ m: SIMDGroupMatrix<T>, at i: uint, _ j: uint, transposed: Bool = false) { Shares<T>(memory: memory).setMatrix(m, at: place([i, j]), row: strides[0], transposed: transposed) }
}
