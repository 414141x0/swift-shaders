// Shaders/BFloat.swift
// A number in 16 bits that reaches as far as a `Float`, with eight bits for what comes behind the first. Neural networks are often kept in it.

public import ShaderIR

/// The upper half of a `Float`: as far from zero and as near to it, but with two to three digits only.
@frozen public struct BFloat16: BitwiseCopyable, Hashable, Sendable, SIMDScalar {
    public var bitPattern: UInt16
    @inlinable public init(bitPattern: UInt16) { self.bitPattern = bitPattern }
    /// The nearest one; of two that are as near, the even one.
    @inlinable public init(_ x: Float) {
        let b = x.bitPattern
        if x.isNaN { bitPattern = UInt16(truncatingIfNeeded: b >> 16) | 0x40 } else { bitPattern = UInt16(truncatingIfNeeded: (b &+ 0x7FFF &+ (b >> 16 & 1)) >> 16) }
    }
    public typealias SIMDMaskScalar = Int16
    public typealias SIMD2Storage = BFloatStorage<UInt16.SIMD2Storage>
    public typealias SIMD4Storage = BFloatStorage<UInt16.SIMD4Storage>
    public typealias SIMD8Storage = BFloatStorage<UInt16.SIMD8Storage>
    public typealias SIMD16Storage = BFloatStorage<UInt16.SIMD16Storage>
    public typealias SIMD32Storage = BFloatStorage<UInt16.SIMD32Storage>
    public typealias SIMD64Storage = BFloatStorage<UInt16.SIMD64Storage>
}
#if !hasFeature(Embedded)
/// Swift asks for it of everything that is in a vector.
extension BFloat16: Codable {
    public init(from decoder: some Decoder) throws { self.init(try Float(from: decoder)) }
    public func encode(to encoder: some Encoder) throws { try Float(self).encode(to: encoder) }
}
#endif
extension BFloat16: ExpressibleByFloatLiteral { @inlinable public init(floatLiteral x: Float) { self.init(x) } }
extension Float { @inlinable public init(_ x: BFloat16) { self.init(bitPattern: UInt32(x.bitPattern) << 16) } }

/// Several of them in one register, as the same number of `UInt16`.
@frozen public struct BFloatStorage<Bits: SIMDStorage>: SIMDStorage, Sendable where Bits.Scalar == UInt16, Bits: Sendable {
    public typealias Scalar = BFloat16
    @usableFromInline var bits: Bits
    @inlinable public init() { bits = Bits() }
    @inlinable public var scalarCount: Int { bits.scalarCount }
    @inlinable public subscript(i: Int) -> BFloat16 { get { BFloat16(bitPattern: bits[i]) } set { bits[i] = newValue.bitPattern } }
}

extension BFloat16: HostFractionProtocol {
    public typealias Shader = Value<BFloat16>
    @inlinable public static var shaderType: ValueType { ValueType(.bfloat) }
    @inlinable public var shaderBits: SIMD4<UInt64> { [UInt64(bitPattern), 0, 0, 0] }
    @inlinable public init(shaderBits b: SIMD4<UInt64>) { self.init(bitPattern: UInt16(truncatingIfNeeded: b.x)) }
}
