// ShaderTensors/Products.swift
// The part of a product of matrices that a SIMD group makes at once. The newest GPUs have units for just this.

import ShaderIR
public import Shaders

/// Sums that a SIMD group makes together and holds in its registers: one for each row and column of its part of a product.
///
///     let sums = SIMDGroupSums(of: half.self, half.self, rows: 32, columns: 32)
///     sums.add(a.tile(at: [row, 0]), times: b.tile(at: [0, column]), count: a.shape[1])
///     sums.forEach { i, j, sum in y[at: [row + i, column + j]] = half(sum) }
///
/// From the tenth family of Apple's GPUs on, each core has a unit that multiplies matrices of 16 bits, three to four times as fast as all of its threads can with a ``SIMDGroupMatrix``. This is how a
/// shader gets there. Any other GPU does the same with what it has, and about as fast as anything else would.
///
/// Matrices come from memory: that of the device, or that of the group of threads if something has to be worked out first, see ``groupTensor(_:_:)``. All threads of the SIMD group have to come here
/// together and do the same. Simulators don't know it.
public struct SIMDGroupSums<A: HostFraction, B: HostFraction>: Sendable {
    private let node: Node, form: SumForm
    /// Zeros.
    /// - Parameters:
    ///   - rows: How many rows of the product belong to this SIMD group, and how many columns: multiples of 8, and one of them of 16. Good are 32 of each.
    ///   - turned: Whether the matrices lie the other way in memory, so that their last index is the one that counts the rows of the left matrix, or the numbers that are multiplied in the right one.
    public init(of left: Value<A>.Type, _ right: Value<B>.Type, rows: Int = 32, columns: Int = 32, turned: (left: Bool, right: Bool) = (false, false)) {
        precondition(rows > 0 && columns > 0 && rows % 8 == 0 && columns % 8 == 0 && (rows % 16 == 0 || columns % 16 == 0) && rows <= 128 && columns <= 128, "a SIMD group has multiples of eight, and one of them is a multiple of sixteen")
        form = SumForm(rows: rows, columns: columns, left: .init(A.shaderType.scalar, isTurned: turned.left), right: .init(B.shaderType.scalar, isTurned: turned.right))
        node = Recording.add(.sums, ValueType(form: .sums), x: Int(form.bits.0), y: Int(form.bits.1))
        For(0..<count) { self[$0] = 0 }
    }

    /// Adds a product: each row of `a` times each column of `b`, over so many numbers of them, or as many as there are if that is less. A matrix without as many rows or columns as this has adds nothing;
    /// one that begins too far on is moved back.
    public func add(_ a: TensorTile<A>, times b: TensorTile<B>, count: uint) {
        a.read(form.rows, countsLast: !form.left.isTurned, count) { left, leftRow, n in
            b.read(form.columns, countsLast: form.right.isTurned, n) { right, rightRow, n in If(n > 0) { add(left, leftRow, right, rightRow, n) } }
        }
    }
    /// The same over a number of them that is known, which needs no checks on the way and is faster if a product is made of many parts. A matrix with fewer adds nothing, and a place too far on is moved back
    /// in this direction too.
    public func add(_ a: TensorTile<A>, times b: TensorTile<B>, exactly count: Int) {
        precondition(count > 0, "a product is over some numbers")
        a.read(form.rows, countsLast: !form.left.isTurned, exactly: count) { left, leftRow, _ in
            b.read(form.columns, countsLast: form.right.isTurned, exactly: count) { right, rightRow, n in add(left, leftRow, right, rightRow, n) }
        }
    }
    private func add(_ left: Node, _ leftRow: uint, _ right: Node, _ rightRow: uint, _ count: uint) {
        Recording.add(.addProduct, .nothing, node, many: [left, leftRow.node, right, rightRow.node, count.node])
    }
    /// Does something with each of the sums that this thread has. Each of them belongs to one thread.
    public func forEach(_ body: (_ row: uint, _ column: uint, _ sum: float) -> Void) {
        For(0..<count) { i in
            let place = uint3(node: Recording.add(.placeOfSum, ValueType(.uint32, 3), node, i.node))
            If(place.z != 0) { body(place.x, place.y, self[i]) }
        }
    }
    /// Makes something else of each of them: `sums.update { row, _, sum in sum * share[row] }`.
    public func update(_ body: (_ row: uint, _ column: uint, _ sum: float) -> float) {
        For(0..<count) { i in
            let place = uint3(node: Recording.add(.placeOfSum, ValueType(.uint32, 3), node, i.node))
            If(place.z != 0) { self[i] = body(place.x, place.y, self[i]) }
        }
    }
    private var count: uint { uint(node: Recording.add(.sumCount, .uint, node)) }
    private subscript(i: uint) -> float {
        get { float(node: Recording.add(.load, .init(.float), at(i))) }
        nonmutating set { Recording.add(.store, .nothing, at(i), newValue.node) }
    }
    private func at(_ i: uint) -> Node { Recording.add(.sumAt, .pointer(to: ValueType(.float), in: .thread), node, i.node) }
}

/// The matrix that a tensor has in its last two indices, from some place on.
public struct TensorTile<T: HostFraction>: Sendable {
    fileprivate let memory: Memory, shape: [uint], strides: [uint], start: [uint], least: [Int]

    /// Finds as many of the index that stays as somebody needs, and up to `count` of the other one.
    fileprivate func read(_ stays: Int, countsLast: Bool, _ count: uint, _ body: (_ place: Node, _ row: uint, _ count: uint) -> Void) {
        let c = shape.count - (countsLast ? 1 : 2), from = start[c].upTo(shape[c])
        read(stays, countsLast, from, min(count, shape[c] - from), atLeast: 0, body)
    }
    /// Finds as many as somebody needs of both.
    fileprivate func read(_ stays: Int, countsLast: Bool, exactly count: Int, _ body: (_ place: Node, _ row: uint, _ count: uint) -> Void) {
        let c = shape.count - (countsLast ? 1 : 2)
        read(stays, countsLast, TensorTile<T>.upTo(start[c], shape[c], count, least: least.isEmpty ? 0 : least[c]), uint(count), atLeast: count, body)
    }
    private func read(_ stays: Int, _ countsLast: Bool, _ from: uint, _ n: uint, atLeast count: Int, _ body: (_ place: Node, _ row: uint, _ count: uint) -> Void) {
        let rank = shape.count, (s, c) = countsLast ? (rank - 2, rank - 1) : (rank - 1, rank - 2)
        let here = TensorTile<T>.upTo(start[s], shape[s], stays, least: least.isEmpty ? 0 : least[s])
        func inside(_ n: uint) {
            let place = (0..<rank).reduce(uint(0)) { $0 + ($1 == s ? here : $1 == c ? from : start[$1]) * strides[$1] }
            body(memory.place(place, T.shaderType), strides[rank - 2], n)
        }
        if least.count == rank, least[s] >= stays, least[c] >= count { inside(n) } else { If(shape[s] >= uint(stays) && shape[c] >= uint(count) && end <= ulong(memory.count)) { inside(n) } }
    }
    private static func upTo(_ i: uint, _ size: uint, _ n: Int, least: Int) -> uint { Int(i.largest) <= least - n ? i : min(i, select(size < uint(n), 0, size - uint(n))) }
    /// Behind the last number of all.
    private var end: ulong { zip(shape, strides).reduce(ulong(1)) { $0 + ulong($1.0 - 1) * ulong($1.1) } }
}
extension TensorOf where T: HostFraction {
    /// The matrix of the last two indices, from the number at `i` on, for ``SIMDGroupSums``.
    public func tile(at i: [uint]) -> TensorTile<T> {
        precondition(i.count == rank && rank >= 2, "a matrix is where its first number is")
        return TensorTile(memory: memory, shape: shape, strides: strides, start: i.indices.map { $0 < rank - 2 ? upTo(i[$0], $0, 1) : i[$0] }, least: least)
    }
}

/// A tensor in the memory of a group of threads, where things are put that several of them need: a shape that is known, and nothing in it to begin with.
public func groupTensor<T: HostNumber, let rank: Int>(_ type: Value<T>.Type, _ shape: InlineArray<rank, Int>) -> MutableTensor<T, rank> {
    let shape = (0..<rank).map { shape[$0] }, room = groupRoom(type, count: shape.reduce(1, *))
    return MutableTensor(memory: room.memory, shape: shape.map { uint(UInt32($0)) }, strides: shape.indices.map { i in uint(UInt32(shape[(i + 1)...].reduce(1, *))) }, least: shape)
}
