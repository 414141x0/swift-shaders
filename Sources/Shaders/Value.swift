// Shaders/Value.swift
// Values on the GPU. What is done with them is written down, and the GPU does it later.

public import ShaderIR

/// A value on the GPU: a number, a vector, or whether something is so.
public protocol ShaderValue: Sendable {
    static var shaderType: ValueType { get }
    var node: Node { get }
    init(node: Node)
}
/// Those that can be in memory, as a type of Swift.
public protocol StoredValue: ShaderValue { associatedtype Host: HostValue where Host.Shader == Self }
/// Numbers, and vectors of them.
public protocol NumberValue: ShaderValue {
    /// What a comparison of two gives: `bool`, or as many as there are lanes.
    associatedtype Truth: ShaderValue
}
/// Those with a fraction, and whole ones.
public protocol FractionValue: NumberValue {
    /// As many whole numbers.
    associatedtype Whole: IntegerValue
    /// How much something changes with each lane of it: as many `float`s, so that small ones don't vanish.
    associatedtype Slope: FractionValue
}
public protocol IntegerValue: NumberValue {}
/// Two to four numbers.
public protocol VectorValue: NumberValue { associatedtype Single: NumberValue }
public protocol ThreeLanes: VectorValue {}
public protocol FourLanes: ThreeLanes {}

/// One number, or whether something is so.
public struct Value<T: HostScalar>: StoredValue {
    public typealias Host = T
    public let node: Node
    @inlinable public init(node: Node) { self.node = node }
    @inlinable public static var shaderType: ValueType { T.shaderType }
}
/// Two to four numbers.
public struct Vector<T: HostVector>: VectorValue, StoredValue where T.Scalar: HostNumber {
    public typealias Host = T
    public typealias Truth = Flags<T.Truth>
    public typealias Single = Value<T.Scalar>
    public let node: Node
    @inlinable public init(node: Node) { self.node = node }
    @inlinable public static var shaderType: ValueType { T.shaderType }
}
/// Whether something is so, for each lane.
public struct Flags<Count: FlagCount>: ShaderValue {
    public let node: Node
    @inlinable public init(node: Node) { self.node = node }
    @inlinable public static var shaderType: ValueType { ValueType(.bool, Count.count) }
}
extension Value: NumberValue where T: HostNumber { public typealias Truth = bool }
extension Value: FractionValue where T: HostFraction { public typealias Whole = int; public typealias Slope = float }
extension Value: IntegerValue where T: HostInteger {}
extension Vector: FractionValue where T.Scalar: HostFraction { public typealias Whole = Vector<T.Whole>; public typealias Slope = Vector<T.Floats> }
extension Vector: IntegerValue where T.Scalar: HostInteger {}

// MARK: Names

public typealias bool = Value<Bool>
public typealias float = Value<Float>
public typealias half = Value<Float16>
public typealias int = Value<Int32>
public typealias uint = Value<UInt32>
public typealias short = Value<Int16>
public typealias ushort = Value<UInt16>
public typealias char = Value<Int8>
public typealias uchar = Value<UInt8>
public typealias long = Value<Int64>
public typealias ulong = Value<UInt64>
public typealias bfloat = Value<BFloat16>
public typealias bool2 = Flags<Lanes2>
public typealias float2 = Vector<SIMD2<Float>>
public typealias half2 = Vector<SIMD2<Float16>>
public typealias int2 = Vector<SIMD2<Int32>>
public typealias uint2 = Vector<SIMD2<UInt32>>
public typealias short2 = Vector<SIMD2<Int16>>
public typealias ushort2 = Vector<SIMD2<UInt16>>
public typealias uchar2 = Vector<SIMD2<UInt8>>
public typealias long2 = Vector<SIMD2<Int64>>
public typealias ulong2 = Vector<SIMD2<UInt64>>
public typealias bfloat2 = Vector<SIMD2<BFloat16>>
public typealias char2 = Vector<SIMD2<Int8>>
public typealias bool3 = Flags<Lanes3>
public typealias float3 = Vector<SIMD3<Float>>
public typealias half3 = Vector<SIMD3<Float16>>
public typealias int3 = Vector<SIMD3<Int32>>
public typealias uint3 = Vector<SIMD3<UInt32>>
public typealias short3 = Vector<SIMD3<Int16>>
public typealias ushort3 = Vector<SIMD3<UInt16>>
public typealias char3 = Vector<SIMD3<Int8>>
public typealias uchar3 = Vector<SIMD3<UInt8>>
public typealias long3 = Vector<SIMD3<Int64>>
public typealias ulong3 = Vector<SIMD3<UInt64>>
public typealias bfloat3 = Vector<SIMD3<BFloat16>>
public typealias bool4 = Flags<Lanes4>
public typealias float4 = Vector<SIMD4<Float>>
public typealias half4 = Vector<SIMD4<Float16>>
public typealias int4 = Vector<SIMD4<Int32>>
public typealias uint4 = Vector<SIMD4<UInt32>>
public typealias short4 = Vector<SIMD4<Int16>>
public typealias ushort4 = Vector<SIMD4<UInt16>>
public typealias char4 = Vector<SIMD4<Int8>>
public typealias uchar4 = Vector<SIMD4<UInt8>>
public typealias long4 = Vector<SIMD4<Int64>>
public typealias ulong4 = Vector<SIMD4<UInt64>>
public typealias bfloat4 = Vector<SIMD4<BFloat16>>

// MARK: What they are in Swift

/// A type of Swift that the GPU has too: the same bits in memory.
public protocol HostValue: Storable, Sendable {
    associatedtype Shader: ShaderValue
    static var shaderType: ValueType { get }
    /// The bits of each lane.
    var shaderBits: SIMD4<UInt64> { get }
    init(shaderBits: SIMD4<UInt64>)
}
public protocol HostScalar: HostValue where Shader == Value<Self> {}
public protocol HostNumberProtocol: HostScalar {}
public protocol HostFractionProtocol: HostNumberProtocol {}
public protocol HostIntegerProtocol: HostNumberProtocol {}
public typealias HostNumber = HostNumberProtocol & SIMDScalar
public typealias HostFraction = HostFractionProtocol & SIMDScalar
public typealias HostInteger = HostIntegerProtocol & SIMDScalar
public protocol HostVector: HostValue, SIMD where Scalar: HostNumber, Shader == Vector<Self> {
    associatedtype Truth: FlagCount
    associatedtype Whole: HostVector where Whole.Scalar == Int32
    associatedtype Floats: HostVector where Floats.Scalar == Float
}
public protocol FlagCount { static var count: Int { get } }
public enum Lanes2: FlagCount { @inlinable public static var count: Int { 2 } }
public enum Lanes3: FlagCount { @inlinable public static var count: Int { 3 } }
public enum Lanes4: FlagCount { @inlinable public static var count: Int { 4 } }

extension Bool: HostScalar {
    public typealias Shader = Value<Bool>
    @inlinable public static var shaderType: ValueType { .bool }
    @inlinable public var shaderBits: SIMD4<UInt64> { [self ? 1 : 0, 0, 0, 0] }
    @inlinable public init(shaderBits b: SIMD4<UInt64>) { self = b.x & 1 != 0 }
}
extension Float: HostFractionProtocol {
    public typealias Shader = Value<Float>
    @inlinable public static var shaderType: ValueType { ValueType(.float) }
    @inlinable public var shaderBits: SIMD4<UInt64> { [UInt64(bitPattern), 0, 0, 0] }
    @inlinable public init(shaderBits b: SIMD4<UInt64>) { self.init(bitPattern: UInt32(truncatingIfNeeded: b.x)) }
}
extension Float16: HostFractionProtocol {
    public typealias Shader = Value<Float16>
    @inlinable public static var shaderType: ValueType { ValueType(.half) }
    @inlinable public var shaderBits: SIMD4<UInt64> { [UInt64(bitPattern), 0, 0, 0] }
    @inlinable public init(shaderBits b: SIMD4<UInt64>) { self.init(bitPattern: UInt16(truncatingIfNeeded: b.x)) }
}
extension FixedWidthInteger where Self: HostInteger {
    @inlinable public var shaderBits: SIMD4<UInt64> { [UInt64(truncatingIfNeeded: self) & Self.shaderType.scalar.mask, 0, 0, 0] }
    @inlinable public init(shaderBits b: SIMD4<UInt64>) { self.init(truncatingIfNeeded: b.x) }
}
extension Int64: HostIntegerProtocol { public typealias Shader = Value<Int64>; @inlinable public static var shaderType: ValueType { ValueType(.int64) } }
extension UInt64: HostIntegerProtocol { public typealias Shader = Value<UInt64>; @inlinable public static var shaderType: ValueType { ValueType(.uint64) } }
extension Int32: HostIntegerProtocol { public typealias Shader = Value<Int32>; @inlinable public static var shaderType: ValueType { ValueType(.int32) } }
extension UInt32: HostIntegerProtocol { public typealias Shader = Value<UInt32>; @inlinable public static var shaderType: ValueType { ValueType(.uint32) } }
extension Int16: HostIntegerProtocol { public typealias Shader = Value<Int16>; @inlinable public static var shaderType: ValueType { ValueType(.int16) } }
extension UInt16: HostIntegerProtocol { public typealias Shader = Value<UInt16>; @inlinable public static var shaderType: ValueType { ValueType(.uint16) } }
extension Int8: HostIntegerProtocol { public typealias Shader = Value<Int8>; @inlinable public static var shaderType: ValueType { ValueType(.int8) } }
extension UInt8: HostIntegerProtocol { public typealias Shader = Value<UInt8>; @inlinable public static var shaderType: ValueType { ValueType(.uint8) } }
extension SIMD2: Storable, HostValue, HostVector where Scalar: HostNumber {
    public typealias Shader = Vector<Self>
    public typealias Truth = Lanes2
    public typealias Whole = SIMD2<Int32>
    public typealias Floats = SIMD2<Float>
    @inlinable public static var shaderType: ValueType { ValueType(Scalar.shaderType.scalar, 2) }
    @inlinable public var shaderBits: SIMD4<UInt64> { [x.shaderBits.x, y.shaderBits.x, 0, 0] }
    @inlinable public init(shaderBits b: SIMD4<UInt64>) { self.init(Scalar(lane: b, 0), Scalar(lane: b, 1)) }
}
extension SIMD3: Storable, HostValue, HostVector where Scalar: HostNumber {
    public typealias Shader = Vector<Self>
    public typealias Truth = Lanes3
    public typealias Whole = SIMD3<Int32>
    public typealias Floats = SIMD3<Float>
    @inlinable public static var shaderType: ValueType { ValueType(Scalar.shaderType.scalar, 3) }
    @inlinable public var shaderBits: SIMD4<UInt64> { [x.shaderBits.x, y.shaderBits.x, z.shaderBits.x, 0] }
    @inlinable public init(shaderBits b: SIMD4<UInt64>) { self.init(Scalar(lane: b, 0), Scalar(lane: b, 1), Scalar(lane: b, 2)) }
}
extension SIMD4: Storable, HostValue, HostVector where Scalar: HostNumber {
    public typealias Shader = Vector<Self>
    public typealias Truth = Lanes4
    public typealias Whole = SIMD4<Int32>
    public typealias Floats = SIMD4<Float>
    @inlinable public static var shaderType: ValueType { ValueType(Scalar.shaderType.scalar, 4) }
    @inlinable public var shaderBits: SIMD4<UInt64> { [x.shaderBits.x, y.shaderBits.x, z.shaderBits.x, w.shaderBits.x] }
    @inlinable public init(shaderBits b: SIMD4<UInt64>) { self.init(Scalar(lane: b, 0), Scalar(lane: b, 1), Scalar(lane: b, 2), Scalar(lane: b, 3)) }
}
extension HostScalar { @inlinable init(lane b: SIMD4<UInt64>, _ i: Int) { self.init(shaderBits: [b[i], 0, 0, 0]) } }

// MARK: Values that are known while the shader is written down

extension Value {
    /// A value of the host, which becomes a part of the program.
    @inlinable public init(_ x: T) { self.init(node: Node(known: T.shaderType, x.shaderBits)) }
}
extension Value where T: HostNumber {
    @inlinable public init(_ x: Int) { self.init(whole: x) }
    @inlinable public init(_ x: Double) { self.init(number: x) }
}
extension FractionValue {
    /// The same number in every lane, for functions that are for numbers and vectors alike.
    @inlinable public init(every x: Double) { self.init(number: x) }
    public static var pi: Self { Self(number: .pi) }
    public static var infinity: Self { Self(number: .infinity) }
    /// The largest number that isn't infinite. Unless a shader is `precise`, the driver may take for granted that there is nothing infinite, so start here when looking for the smallest.
    public static var greatestFiniteMagnitude: Self { Self(number: shaderType.scalar == .half ? 65504 : shaderType.scalar == .bfloat ? 0x1.FEp127 : Double(Float.greatestFiniteMagnitude)) }
}
extension Value: ExpressibleByIntegerLiteral where T: HostNumber { @inlinable public init(integerLiteral x: Int) { self.init(whole: x) } }
extension Value: ExpressibleByFloatLiteral where T: HostFraction { @inlinable public init(floatLiteral x: Double) { self.init(number: x) } }
extension Value: ExpressibleByBooleanLiteral where T == Bool { @inlinable public init(booleanLiteral x: Bool) { self.init(x) } }
extension Vector {
    /// Zero. It has to be stated here, as `float2()` would be an array literal without lanes otherwise.
    @inlinable public init() { self.init(node: Node(known: T.shaderType, .zero)) }
    @inlinable public init(_ v: T) { self.init(node: Node(known: T.shaderType, v.shaderBits)) }
}
extension Vector: ExpressibleByArrayLiteral { public init(arrayLiteral lanes: Value<T.Scalar>...) { self.init(lanes: lanes) } }

extension NumberValue {
    /// Zero.
    @inlinable public init() { self.init(node: Node(known: Self.shaderType, .zero)) }
    /// The same number in every lane.
    @inlinable package init(whole x: Int) {
        if Self.shaderType.scalar.isFloat { self.init(number: Double(x)) } else { self.init(bits: UInt64(bitPattern: Int64(x))) }
    }
    @inlinable package init(number x: Double) {
        let bits: UInt64 = switch Self.shaderType.scalar {
        case .float: UInt64(Float(x).bitPattern)
        case .half: UInt64(Float16(x).bitPattern)
        case .bfloat: UInt64(BFloat16(Float(x)).bitPattern)
        default: UInt64(bitPattern: Int64(x))
        }
        self.init(bits: bits)
    }
    @inlinable init(bits: UInt64) {
        var all = SIMD4<UInt64>.zero
        for i in 0..<Int(Self.shaderType.lanes) { all[i] = bits & Self.shaderType.scalar.mask }
        self.init(node: Node(known: Self.shaderType, all))
    }
}
extension ShaderValue {
    @usableFromInline package init(_ op: Op, _ a: Node = .none, _ b: Node = .none, _ c: Node = .none, x: Int = 0, y: Int = 0, function: Function = .sin) {
        self.init(node: Recording.add(op, Self.shaderType, a, b, c, x: x, y: y, function: function))
    }
}
