// Shaders/Storing.swift
// How values of the host get into the memory of the GPU, and back: field by field, each at the place where Swift has it.

public import ShaderIR

/// What the host can write into memory that shaders read: numbers, vectors, and structs of them.
///
/// `@Storable` from `ShaderDialect` makes it of a struct. Only its fields are written, and not what is between them, so nothing unsafe is needed for it.
///
///     @Storable struct Lamp { var place: SIMD3<Float>, strength: Float, picture: Stored<Texture<Float16>> }
///     let lamps = try gpu.makeArray([Lamp(…), Lamp(…)])
public protocol Storable {
    func store(into bytes: inout MutableRawSpan, at place: Int)
    init(from bytes: RawSpan, at place: Int)
}

/// Where the fields of a struct are, one after the other, as Swift lays them out. What `@Storable` writes uses it.
@frozen public struct FieldPlaces {
    @usableFromInline var end: Int
    @inlinable public init(from place: Int) { end = place }
    /// The place of the next field.
    @inline(always) public mutating func callAsFunction<T: Storable>(_ field: borrowing T) -> Int { place(T.self) }
    /// The next field.
    @inline(always) public mutating func take<T: Storable>(from bytes: RawSpan) -> T { T(from: bytes, at: place(T.self)) }
    @inlinable mutating func place<T>(_ type: T.Type) -> Int {
        let edge = MemoryLayout<T>.alignment &- 1, place = (end &+ edge) & ~edge
        end = place &+ MemoryLayout<T>.size
        return place
    }
}

extension HostValue {
    @inlinable public func store(into bytes: inout MutableRawSpan, at place: Int) {
        let type = Self.shaderType, b = shaderBits
        // Three lanes take the room of four.
        switch (type.scalar.byteCount, type.lanes) {
        case (1, 1): bytes.storeBytes(of: UInt8(truncatingIfNeeded: b.x), toByteOffset: place, as: UInt8.self)
        case (1, 2): bytes.storeBytes(of: SIMD2<UInt8>(truncatingIfNeeded: b.lowHalf), toByteOffset: place, as: SIMD2<UInt8>.self)
        case (1, _): bytes.storeBytes(of: SIMD4<UInt8>(truncatingIfNeeded: b), toByteOffset: place, as: SIMD4<UInt8>.self)
        case (2, 1): bytes.storeBytes(of: UInt16(truncatingIfNeeded: b.x), toByteOffset: place, as: UInt16.self)
        case (2, 2): bytes.storeBytes(of: SIMD2<UInt16>(truncatingIfNeeded: b.lowHalf), toByteOffset: place, as: SIMD2<UInt16>.self)
        case (2, _): bytes.storeBytes(of: SIMD4<UInt16>(truncatingIfNeeded: b), toByteOffset: place, as: SIMD4<UInt16>.self)
        case (4, 1): bytes.storeBytes(of: UInt32(truncatingIfNeeded: b.x), toByteOffset: place, as: UInt32.self)
        case (4, 2): bytes.storeBytes(of: SIMD2<UInt32>(truncatingIfNeeded: b.lowHalf), toByteOffset: place, as: SIMD2<UInt32>.self)
        case (4, _): bytes.storeBytes(of: SIMD4<UInt32>(truncatingIfNeeded: b), toByteOffset: place, as: SIMD4<UInt32>.self)
        case (_, 1): bytes.storeBytes(of: b.x, toByteOffset: place, as: UInt64.self)
        case (_, 2): bytes.storeBytes(of: b.lowHalf, toByteOffset: place, as: SIMD2<UInt64>.self)
        default: bytes.storeBytes(of: b, toByteOffset: place, as: SIMD4<UInt64>.self)
        }
    }
    @inlinable public init(from bytes: RawSpan, at place: Int) {
        let type = Self.shaderType, size = type.scalar.byteCount
        var b = SIMD4<UInt64>.zero
        for i in 0..<Int(type.lanes) {
            let at = place &+ i &* size
            b[i] = switch size {
            case 1: UInt64(bytes.load(fromByteOffset: at, as: UInt8.self))
            case 2: UInt64(bytes.load(fromByteOffset: at, as: UInt16.self))
            case 4: UInt64(bytes.load(fromByteOffset: at, as: UInt32.self))
            default: bytes.load(fromByteOffset: at, as: UInt64.self)
            }
        }
        self.init(shaderBits: b)
    }
}
extension InlineArray: Storable where Element: Storable {
    @inlinable public func store(into bytes: inout MutableRawSpan, at place: Int) { for i in indices { self[i].store(into: &bytes, at: place &+ i &* MemoryLayout<Element>.stride) } }
    @inlinable public init(from bytes: RawSpan, at place: Int) { self.init { i in Element(from: bytes, at: place &+ i &* MemoryLayout<Element>.stride) } }
}
extension Stored: Storable {
    @inlinable public func store(into bytes: inout MutableRawSpan, at place: Int) { id.store(into: &bytes, at: place) }
    @inlinable public init(from bytes: RawSpan, at place: Int) { self.init(id: UInt64(from: bytes, at: place)) }
}
extension StoredArray: Storable {
    @inlinable public func store(into bytes: inout MutableRawSpan, at place: Int) { address.store(into: &bytes, at: place); count.store(into: &bytes, at: place &+ 8) }
    @inlinable public init(from bytes: RawSpan, at place: Int) { self.init(address: UInt64(from: bytes, at: place), count: UInt32(from: bytes, at: place &+ 8)) }
}
