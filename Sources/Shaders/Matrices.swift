// Shaders/Matrices.swift

import ShaderIR

/// A matrix whose columns are vectors: for turning, scaling and moving.
public struct Matrix<Column: FractionValue & VectorValue>: Sendable {
    public var columns: [Column]
    /// As many columns as a column has numbers.
    public init(_ columns: Column...) { precondition(columns.count == Int(Column.shaderType.lanes), "the matrix isn't a square"); self.columns = columns }

    public static func * (m: Matrix, v: Column) -> Column { m.columns.indices.dropFirst().reduce(m.columns[0] * v[0]) { fma(m.columns[$1], Column(repeating: v[$1]), $0) } }
    public static func * (a: Matrix, b: Matrix) -> Matrix { var c = a; c.columns = b.columns.map { a * $0 }; return c }
}
public typealias float2x2 = Matrix<float2>
public typealias float3x3 = Matrix<float3>
public typealias float4x4 = Matrix<float4>

/// Eight by eight numbers that the threads of a SIMD group hold and multiply together. All of them have to do the same with it.
///
/// Large products are made of these, as the GPU has instructions for them.
public struct SIMDGroupMatrix<T: HostFraction>: ShaderValue {
    public let node: Node
    public init(node: Node) { self.node = node }
    public static var shaderType: ValueType { ValueType(form: .matrix, scalar: T.shaderType.scalar) }
    /// Zeros everywhere.
    public init() { self.init(diagonal: 0) }
    /// Zeros, but for the line from the first number to the last.
    public init(diagonal x: Value<T>) { self.init(.call, x.node, function: .matrixFill) }

    public static func * (a: Self, b: Self) -> Self { Self(.call, a.node, b.node, function: .matrixMultiply) }
    /// Adds a · b in one step.
    public mutating func add(_ a: Self, times b: Self) { self = adding(a, times: b) }
    public func adding(_ a: Self, times b: Self) -> Self { Self(.call, a.node, b.node, node, function: .matrixMultiplyAdd) }
}
public typealias float8x8 = SIMDGroupMatrix<Float>
public typealias half8x8 = SIMDGroupMatrix<Float16>

extension Memory {
    /// Does something with the place of a matrix whose rows are `row` numbers apart, if there is room for one. It is moved back if it would lead beyond the end.
    fileprivate func atMatrix(_ i: uint, _ type: ValueType, row: Int, _ body: (Node) -> Void) {
        precondition(row >= 8, "rows of eight numbers would overlap")
        let size = UInt32(7 * row + 8)
        if count.node.isKnown, UInt64(i.largest) + UInt64(size) <= UInt64(count.node.bits.x) { return body(address(i, type)) }
        let needed = uint(size)
        If(count >= needed) { body(address(min(i, count - needed), type)) }
    }
    fileprivate func matrix<T: HostFraction>(_ i: uint, row: Int) -> SIMDGroupMatrix<T> {
        @Local var m = SIMDGroupMatrix<T>()
        atMatrix(i, T.shaderType, row: row) { m = SIMDGroupMatrix(.call, $0, x: row, function: .matrixLoad) }
        return m
    }
}
extension Reads where T: HostFraction {
    /// The matrix that starts at `i` and whose rows are `row` numbers apart. It is zero if there is no room for one.
    public func matrix(at i: uint, row: Int) -> SIMDGroupMatrix<T> { memory.matrix(i, row: row) }
}
extension Shares where T: HostFraction {
    public func matrix(at i: uint, row: Int) -> SIMDGroupMatrix<T> { memory.matrix(i, row: row) }
    public func setMatrix(_ m: SIMDGroupMatrix<T>, at i: uint, row: Int) { memory.atMatrix(i, T.shaderType, row: row) { Recording.add(.call, .nothing, m.node, $0, x: row, function: .matrixStore) } }
}
