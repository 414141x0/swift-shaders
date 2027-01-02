// ShaderIR/Types.swift
// What values there are on a GPU.

/// What one number is.
public enum Scalar: UInt8, BitwiseCopyable, Sendable {
    case bool, int8, uint8, int16, uint16, int32, uint32, int64, uint64, half
    /// As far as a `float` reaches, in half of its bits. GPUs add and multiply them; for anything else they become a `float` and back.
    case bfloat
    case float

    @inlinable public var byteCount: Int {
        switch self {
        case .bool, .int8, .uint8: 1
        case .int16, .uint16, .half, .bfloat: 2
        case .int32, .uint32, .float: 4
        case .int64, .uint64: 8
        }
    }
    @inlinable public var isFloat: Bool { rawValue >= Scalar.half.rawValue }
    @inlinable public var isSigned: Bool { isFloat || (self != .bool && rawValue & 1 == 1) }
    /// The bits that it has.
    @inlinable public var mask: UInt64 { self == .bool ? 1 : byteCount == 8 ? .max : 1 << UInt64(8 * byteCount) - 1 }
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
    /// Of one pixel, on the tile that it is on.
    case tile
    /// What goes along with a ray, for the functions that the GPU calls on its way.
    case ray
}

/// How the pixels of a texture lie, and what there is of them.
public struct TextureShape: Equatable, BitwiseCopyable, Sendable {
    public enum Form: UInt8, BitwiseCopyable, Sendable { case line, flat, cube, volume }
    public var rawValue: UInt8
    @inlinable public init(rawValue: UInt8) { self.rawValue = rawValue }
    /// - Parameters:
    ///   - isLayered: Whether there are several of them, one on top of the other.
    ///   - hasSamples: Whether each pixel has several colours.
    ///   - isDepth: Whether it says how far away things are, in one number.
    @inlinable public init(_ form: Form, isLayered: Bool = false, hasSamples: Bool = false, isDepth: Bool = false) { rawValue = form.rawValue | (isLayered ? 4 : 0) | (hasSamples ? 8 : 0) | (isDepth ? 16 : 0) }
    @inlinable public var form: Form { Form(rawValue: rawValue & 3) ?? .flat }
    @inlinable public var isLayered: Bool { rawValue & 4 != 0 }
    @inlinable public var hasSamples: Bool { rawValue & 8 != 0 }
    @inlinable public var isDepth: Bool { rawValue & 16 != 0 }
    /// Several of them, one on top of the other.
    @inlinable public var layered: Self { Self(rawValue: rawValue | 4) }
    @inlinable public static var flat: Self { Self(.flat) }
    @inlinable public static var depth: Self { Self(.flat, isDepth: true) }
}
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
        /// What rays can hit: one shape, or a scene of many if `detail` is 1.
        case scene
        /// What a ray has hit, and a search that is still going on.
        case hit, search
        /// Functions of which the GPU chooses one.
        case functions
        /// Where the GPU writes down what is to be done later, and what does it: for draws if `detail` is 0, for kernels if it is 1.
        case commands, pipeline
        /// What the corners gave, before it is known where in the pixel it is wanted.
        case between
        /// Sums that a SIMD group holds: see `SumForm`.
        case sums
    }
    public var form: Form, scalar: Scalar, lanes: UInt8
    /// The space of a pointer, the shape of a texture with 32 times its access, or what else there is to say.
    public var detail: UInt8

    @inlinable public init(form: Form, scalar: Scalar = .float, lanes: Int = 1, detail: UInt8 = 0) { self.form = form; self.scalar = scalar; self.lanes = UInt8(truncatingIfNeeded: lanes); self.detail = detail }
    @inlinable public init(_ scalar: Scalar, _ lanes: Int = 1) { self.init(form: .number, scalar: scalar, lanes: lanes) }
    @inlinable public static var nothing: Self { Self(form: .nothing) }
    @inlinable public static var bool: Self { Self(.bool) }
    @inlinable public static var uint: Self { Self(.uint32) }
    @inlinable public static var sampler: Self { Self(form: .sampler) }
    @inlinable public static func pointer(to type: ValueType, in space: Space) -> Self { Self(form: .pointer, scalar: type.scalar, lanes: Int(type.lanes), detail: space.rawValue) }
    @inlinable public static func texture(_ shape: TextureShape, of scalar: Scalar, _ access: TextureAccess) -> Self { Self(form: .texture, scalar: scalar, detail: shape.rawValue | access.rawValue << 5) }

    /// One lane of it.
    @inlinable public var lane: ValueType { ValueType(scalar) }
    /// What is where a pointer points to.
    @inlinable public var pointee: ValueType { ValueType(scalar, Int(lanes)) }
    @inlinable public func with(_ scalar: Scalar) -> ValueType { var t = self; t.scalar = scalar; return t }
    @inlinable public var space: Space { Space(rawValue: detail) ?? .thread }
    @inlinable public var shape: TextureShape { TextureShape(rawValue: detail & 31) }
    @inlinable public var access: TextureAccess { TextureAccess(rawValue: detail >> 5) ?? .sample }
    /// The room that it takes, and what its place is a multiple of. Three lanes take as much as four, in Swift as on the GPU.
    @inlinable public var byteCount: Int { form == .number ? scalar.byteCount * (lanes == 3 ? 4 : Int(lanes)) : 8 }
    @inlinable public var key: UInt32 { UInt32(form.rawValue) | UInt32(scalar.rawValue) << 8 | UInt32(lanes) << 16 | UInt32(detail) << 24 }
}

/// A value of a program: the instruction that makes it, or a constant.
public struct Ref: Equatable, BitwiseCopyable, Sendable {
    public var rawValue: Int32
    @inlinable public init(rawValue: Int32) { self.rawValue = rawValue }
    @inlinable package init(instruction i: Int) { rawValue = Int32(truncatingIfNeeded: i) }
    @inlinable init(constant i: Int) { rawValue = ~Int32(truncatingIfNeeded: i) }
    /// Of an operand that isn't there.
    @inlinable public static var none: Ref { Ref(rawValue: .min) }
    @inlinable public var isConstant: Bool { rawValue < 0 && rawValue != .min }
    @inlinable public var isInstruction: Bool { rawValue >= 0 }
    /// Its place among the instructions or the constants.
    @inlinable public var index: Int { Int(rawValue >= 0 ? rawValue : ~rawValue) }
}

/// Up to four numbers that are known, as bits.
public struct Constant: Equatable, BitwiseCopyable, Sendable {
    public var type: ValueType, bits: SIMD4<UInt64>
    @inlinable public init(_ type: ValueType, _ bits: SIMD4<UInt64>) { self.type = type; self.bits = bits }
    @inlinable public static func uint(_ x: UInt32) -> Constant { Constant(.uint, [UInt64(x), 0, 0, 0]) }
    /// The first of them, if it is a `uint`.
    @inlinable public var uint: UInt32 { UInt32(truncatingIfNeeded: bits.x) }
    @inlinable public var isZero: Bool { bits == .zero }
}
