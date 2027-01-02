// Shaders/Matrices.swift
// Two kinds: small ones that turn and move things, and those of eight by eight numbers that a SIMD group multiplies together.

import ShaderIR

/// A matrix of two to four columns. Its type says what it is multiplied with and what comes of it: `Matrix<float3, float4>` takes a `float4` and gives a `float3`.
public struct Matrix<Column: FractionValue & VectorValue, Row: FractionValue & VectorValue>: Sendable where Column.Single == Row.Single {
    /// As many as a row has numbers.
    public var columns: [Column]
    public init(columns: [Column]) { precondition(columns.count == Int(Row.shaderType.lanes), "a matrix has as many columns as a row has numbers"); self.columns = columns }
    public init(_ columns: Column...) { self.init(columns: columns) }
    /// Zeros, but for the line from the first number to the last.
    public init(diagonal x: Column.Single) { columns = (0..<Int(Row.shaderType.lanes)).map { i in var c = Column(every: 0); if i < Int(Column.shaderType.lanes) { c[i] = x }; return c } }
    /// Its columns, one after the other in memory. In a struct of the host they are an `InlineArray`: `float4x4(things[i].place)`.
    public init<T: HostValue>(_ stored: Reads<T>) where T.Shader == Column { self.init(columns: (0..<Int(Row.shaderType.lanes)).map { stored[uint($0)] }) }

    public subscript(column: Int) -> Column { get { columns[column] } set { columns[column] = newValue } }
    public var transposed: Matrix<Row, Column> { Matrix<Row, Column>(columns: (0..<Int(Column.shaderType.lanes)).map { i in Row(lanes: columns.map { $0[i] }) }) }

    public static func * (m: Self, v: Row) -> Column { m.columns.indices.dropFirst().reduce(m.columns[0] * v[0]) { fma(m.columns[$1], Column(repeating: v[$1]), $0) } }
    public static func * (v: Column, m: Self) -> Row { Row(lanes: m.columns.map { dot(v, $0) }) }
    public static func * <R>(a: Self, b: Matrix<Row, R>) -> Matrix<Column, R> { Matrix<Column, R>(columns: b.columns.map { a * $0 }) }
    public static func * (m: Self, x: Column.Single) -> Self { Self(columns: m.columns.map { $0 * x }) }
    public static func * (x: Column.Single, m: Self) -> Self { m * x }
    public static func + (a: Self, b: Self) -> Self { Self(columns: zip(a.columns, b.columns).map { $0 + $1 }) }
    public static func - (a: Self, b: Self) -> Self { Self(columns: zip(a.columns, b.columns).map { $0 - $1 }) }
    public static prefix func - (m: Self) -> Self { Self(columns: m.columns.map { -$0 }) }
}
/// One that turns and moves things in space: the first three columns say where the axes go to, the last one how far all of it is moved.
extension Matrix where Column == float3, Row == float4 {
    /// Where a place goes to, and where a direction does, which isn't moved.
    public func place(_ p: float3) -> float3 { columns[0] * p.x + columns[1] * p.y + columns[2] * p.z + columns[3] }
    public func direction(_ d: float3) -> float3 { columns[0] * d.x + columns[1] * d.y + columns[2] * d.z }
}
/// By how much it makes things larger: areas with two columns, volumes with three. It is negative if it mirrors them.
public func determinant<S>(_ m: Matrix<Vector<SIMD2<S>>, Vector<SIMD2<S>>>) -> Value<S> { let (a, b) = (m[0], m[1]); return a.x * b.y - a.y * b.x }
public func determinant<S>(_ m: Matrix<Vector<SIMD3<S>>, Vector<SIMD3<S>>>) -> Value<S> { dot(m[0], cross(m[1], m[2])) }
public func determinant<S>(_ m: Matrix<Vector<SIMD4<S>>, Vector<SIMD4<S>>>) -> Value<S> {
    let (a, b, c, d) = (m[0].xyz, m[1].xyz, m[2].xyz, m[3].xyz), near = cross(a, b), far = cross(c, d)
    let first = b * m[0].w - a * m[1].w, second = d * m[2].w - c * m[3].w
    return dot(near, second) * -1 - dot(far, first)
}
public typealias float2x2 = Matrix<float2, float2>
public typealias float2x3 = Matrix<float3, float2>
public typealias float2x4 = Matrix<float4, float2>
public typealias float3x2 = Matrix<float2, float3>
public typealias float3x3 = Matrix<float3, float3>
public typealias float3x4 = Matrix<float4, float3>
public typealias float4x2 = Matrix<float2, float4>
public typealias float4x3 = Matrix<float3, float4>
public typealias float4x4 = Matrix<float4, float4>
public typealias half2x2 = Matrix<half2, half2>
public typealias half3x3 = Matrix<half3, half3>
public typealias half4x4 = Matrix<half4, half4>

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
extension SIMDGroupMatrix {
    /// Which numbers a thread of the SIMD group has in its registers: one at this row and column, and the next one of the row. Apple doesn't say so, but that is how it is, and a test looks after it.
    public static func place(ofLane lane: uint) -> (row: uint, column: uint) { ((lane >> 2 & 4) + (lane >> 1 & 3), (lane >> 1 & 4) + (lane & 1) * 2) }
    /// Made of what each thread has at its ``place(ofLane:)``, without a way through memory.
    public init(lanes two: Vector<SIMD2<T>>) { self.init(.call, two.node, function: .matrixOfLanes) }
    /// The two numbers of this thread.
    public var lanes: Vector<SIMD2<T>> { Vector<SIMD2<T>>(.call, node, function: .lanesOfMatrix) }
}
public typealias float8x8 = SIMDGroupMatrix<Float>
public typealias half8x8 = SIMDGroupMatrix<Float16>
public typealias bfloat8x8 = SIMDGroupMatrix<BFloat16>

extension Memory {
    /// Rows of fewer than eight numbers would overlap.
    fileprivate static func row(_ n: uint) -> uint { precondition(!n.node.isKnown || n.node.bits.x >= 8, "rows of eight numbers would overlap"); return max(n, 8) }
    fileprivate func matrix<T: HostFraction>(_ i: uint, _ row: uint, _ isTransposed: Bool) -> SIMDGroupMatrix<T> {
        @Local var m = SIMDGroupMatrix<T>()
        let row = Memory.row(row)
        within(i, row * 7 + 8, T.shaderType) { m = SIMDGroupMatrix(.call, $0, .none, row.node.isKnown ? .none : row.node, x: Int(row.node.bits.x), y: isTransposed ? 1 : 0, function: .matrixLoad) }
        return m
    }
}
extension Memory {
    /// The same for those who have made sure that there is room.
    package func square<T: HostFraction>(_ i: uint, _ row: uint, _ isTransposed: Bool) -> SIMDGroupMatrix<T> {
        SIMDGroupMatrix(.call, place(i, T.shaderType), .none, row.node.isKnown ? .none : row.node, x: Int(row.node.bits.x), y: isTransposed ? 1 : 0, function: .matrixLoad)
    }
    package func severalThere<V: HostVector>(_ i: uint) -> Vector<V> { Vector(node: Recording.add(.load, V.shaderType, place(i, V.shaderType), y: V.Scalar.shaderType.byteCount)) }
    package func setSeveralThere<V: HostVector>(_ v: Vector<V>, _ i: uint) { Recording.add(.store, .nothing, place(i, V.shaderType), v.node, y: V.Scalar.shaderType.byteCount) }
    package func setSquare<T: HostFraction>(_ m: SIMDGroupMatrix<T>, _ i: uint, _ row: uint, _ isTransposed: Bool) {
        Recording.add(.call, .nothing, m.node, place(i, T.shaderType), row.node.isKnown ? .none : row.node, x: Int(row.node.bits.x), y: isTransposed ? 1 : 0, function: .matrixStore)
    }
}
extension Reads where T: HostFraction {
    /// The matrix that starts at `i` and whose rows are `row` numbers apart, or the one that it is with rows and columns exchanged. It is zero if there is no room for one.
    public func matrix(at i: uint, row: uint, transposed: Bool = false) -> SIMDGroupMatrix<T> { memory.matrix(i, row, transposed) }
}
extension Shares where T: HostFraction {
    public func matrix(at i: uint, row: uint, transposed: Bool = false) -> SIMDGroupMatrix<T> { memory.matrix(i, row, transposed) }
    public func setMatrix(_ m: SIMDGroupMatrix<T>, at i: uint, row: uint, transposed: Bool = false) {
        let row = Memory.row(row)
        memory.within(i, row * 7 + 8, T.shaderType) { Recording.add(.call, .nothing, m.node, $0, row.node.isKnown ? .none : row.node, x: Int(row.node.bits.x), y: transposed ? 1 : 0, function: .matrixStore) }
    }
}
