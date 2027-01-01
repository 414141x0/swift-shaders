// ShaderIR/Types.swift
// What values there are on a GPU.

/// What one number is.
public enum Scalar: UInt8, BitwiseCopyable, Sendable {
    case bool, int8, uint8, int16, uint16, int32, uint32, int64, uint64, half, float

    @inlinable public var byteCount: Int {
        switch self {
        case .bool, .int8, .uint8: 1
        case .int16, .uint16, .half: 2
        case .int32, .uint32, .float: 4
        case .int64, .uint64: 8
        }
    }
    @inlinable public var isFloat: Bool { rawValue >= Scalar.half.rawValue }
    @inlinable public var isSigned: Bool { isFloat || (self != .bool && rawValue & 1 == 1) }
    @inlinable public var isInteger: Bool { !isFloat && self != .bool }
}

/// Which memory something is in.
public enum Space: UInt8, BitwiseCopyable, Sendable {
    /// Of one thread.
    case thread
    /// Of everybody.
    case device
    /// Small, and nobody writes to it.
    case constant
    /// Of the threads of a group.
    case group
    /// What an object shader hands to its mesh shaders.
    case payload
}

public enum TextureShape: UInt8, BitwiseCopyable, Sendable { case flat, layers, cube, volume, depth }
public enum TextureAccess: UInt8, BitwiseCopyable, Sendable { case sample, read, write, readWrite }

/// What a value is, in four bytes.
public struct ValueType: Equatable, BitwiseCopyable, Sendable {
    public enum Form: UInt8, BitwiseCopyable, Sendable {
        case nothing, number
        /// Where numbers of this kind are.
        case pointer
        case texture, sampler
        /// Eight by eight numbers that the threads of a SIMD group hold together.
        case matrix
    }
    public var form: Form, scalar: Scalar, lanes: UInt8
    /// The space of a pointer, or the shape of a texture with eight times its access.
    public var detail: UInt8

    @inlinable public init(form: Form, scalar: Scalar = .float, lanes: Int = 1, detail: UInt8 = 0) { self.form = form; self.scalar = scalar; self.lanes = UInt8(truncatingIfNeeded: lanes); self.detail = detail }
    @inlinable public init(_ scalar: Scalar, _ lanes: Int = 1) { self.init(form: .number, scalar: scalar, lanes: lanes) }
    @inlinable public static var nothing: Self { Self(form: .nothing) }
    @inlinable public static var bool: Self { Self(.bool) }
    @inlinable public static var uint: Self { Self(.uint32) }
    @inlinable public static var sampler: Self { Self(form: .sampler) }
    @inlinable public static func pointer(to type: ValueType, in space: Space) -> Self { Self(form: .pointer, scalar: type.scalar, lanes: Int(type.lanes), detail: space.rawValue) }
    @inlinable public static func texture(_ shape: TextureShape, of scalar: Scalar, _ access: TextureAccess) -> Self { Self(form: .texture, scalar: scalar, detail: shape.rawValue | access.rawValue << 3) }

    /// One lane of it.
    @inlinable public var lane: ValueType { ValueType(scalar) }
    /// What is where a pointer points to.
    @inlinable public var pointee: ValueType { ValueType(scalar, Int(lanes)) }
    @inlinable public func with(_ scalar: Scalar) -> ValueType { var t = self; t.scalar = scalar; return t }
    @inlinable public var space: Space { Space(rawValue: detail) ?? .thread }
    @inlinable public var shape: TextureShape { TextureShape(rawValue: detail & 7) ?? .flat }
    @inlinable public var access: TextureAccess { TextureAccess(rawValue: detail >> 3) ?? .sample }
    /// The room that it takes, and what its place is a multiple of. Three lanes take as much as four, in Swift as on the GPU.
    @inlinable public var byteCount: Int { form == .number ? scalar.byteCount * (lanes == 3 ? 4 : Int(lanes)) : 8 }
    @inlinable public var key: UInt32 { UInt32(form.rawValue) | UInt32(scalar.rawValue) << 8 | UInt32(lanes) << 16 | UInt32(detail) << 24 }
}

/// A value of a program: the instruction that makes it, or a constant.
public struct Ref: Equatable, BitwiseCopyable, Sendable {
    public var rawValue: Int32
    @inlinable public init(rawValue: Int32) { self.rawValue = rawValue }
    @inlinable init(instruction i: Int) { rawValue = Int32(truncatingIfNeeded: i) }
    @inlinable init(constant i: Int) { rawValue = ~Int32(truncatingIfNeeded: i) }
    /// Of an operand that isn't there.
    @inlinable public static var none: Ref { Ref(rawValue: .min) }
    @inlinable public var isConstant: Bool { rawValue < 0 && rawValue != .min }
    @inlinable public var isInstruction: Bool { rawValue >= 0 }
    /// Its place among the instructions or the constants.
    @inlinable public var index: Int { Int(rawValue >= 0 ? rawValue : ~rawValue) }
}

/// Up to four numbers that are known, as bits. One of 64 bits takes the first two places.
public struct Constant: Equatable, BitwiseCopyable, Sendable {
    public var type: ValueType, bits: SIMD4<UInt32>
    @inlinable public init(_ type: ValueType, _ bits: SIMD4<UInt32>) { self.type = type; self.bits = bits }
    @inlinable public static func uint(_ x: UInt32) -> Constant { Constant(.uint, [x, 0, 0, 0]) }
    @inlinable public var wide: UInt64 { UInt64(bits.x) | UInt64(bits.y) << 32 }
    @inlinable public var isZero: Bool { bits == .zero }
}
