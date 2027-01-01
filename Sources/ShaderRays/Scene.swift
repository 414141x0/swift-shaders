// ShaderRays/Scene.swift
// What shapes and scenes are built of, as it lies in memory. The host writes it, or a shader does.

import ShaderDialect
public import Shaders

/// A box that may have something in it. Rays find the box, and the shader says what is in it.
@Storable @frozen public struct RayBox: BitwiseCopyable, Sendable {
    public var minX: Float, minY: Float, minZ: Float, maxX: Float, maxY: Float, maxZ: Float
    public init(from a: SIMD3<Float>, to b: SIMD3<Float>) { minX = a.x; minY = a.y; minZ = a.z; maxX = b.x; maxY = b.y; maxZ = b.z }
}

/// Where a shape is in the world: how it was turned, made larger and moved. A place p goes to (x · p, y · p, z · p), each with its fourth number added.
@Storable @frozen public struct RayPlace: BitwiseCopyable, Sendable {
    public var x: SIMD4<Float>, y: SIMD4<Float>, z: SIMD4<Float>
    public init(x: SIMD4<Float>, y: SIMD4<Float>, z: SIMD4<Float>) { self.x = x; self.y = y; self.z = z }
    /// Moved there, and larger.
    public init(at place: SIMD3<Float> = .zero, scale: Float = 1) { x = SIMD4(scale, 0, 0, place.x); y = SIMD4(0, scale, 0, place.y); z = SIMD4(0, 0, scale, place.z) }
    public func callAsFunction(_ p: SIMD3<Float>) -> SIMD3<Float> { let p = SIMD4(p, 1); return SIMD3((x * p).sum(), (y * p).sum(), (z * p).sum()) }
}

/// How rays see one instance of a shape.
public struct RayLook: OptionSet, BitwiseCopyable, Sendable {
    public let rawValue: UInt32
    public init(rawValue: UInt32) { self.rawValue = rawValue }
    /// Rays that ignore fronts or backs see both even so.
    public static let bothSides = RayLook(rawValue: 1)
    /// The front of a triangle is where its corners go against the clock.
    public static let counterclockwise = RayLook(rawValue: 2)
    /// Whatever the shape was built as.
    public static let opaque = RayLook(rawValue: 4), open = RayLook(rawValue: 8)
}

/// One of the shapes in a scene.
///
///     let out = p.shares(of: RayInstance.self)          // in a shader that builds a scene
///     out[i].label = i; out[i].target = trees[kind]; out[i].setPlace(at: seeds[i], scale: 1)
@Storable @frozen public struct RayInstance: BitwiseCopyable, Sendable {
    public var x: SIMD4<Float>, y: SIMD4<Float>, z: SIMD4<Float>
    public var look: UInt32
    /// Only rays see it whose mask has a bit in common with this one.
    public var mask: UInt32
    private var table: UInt32 = 0
    /// A number that hits tell.
    public var label: UInt32
    /// The number that stands for the shape, or for a scene in this one.
    public var target: UInt64

    public init<Level: RayLevel>(_ target: Stored<RayTarget<Level>>, at place: RayPlace = RayPlace(), label: UInt32 = 0, mask: UInt32 = 0xFF, look: RayLook = []) {
        x = place.x; y = place.y; z = place.z; self.look = look.rawValue; self.mask = mask; self.label = label; self.target = target.id
    }
}
extension MutableElement<RayInstance> {
    public func setPlace(x: float4, y: float4, z: float4) { self.x = x; self.y = y; self.z = z }
    public func setPlace(at p: float3, scale: float = 1) { setPlace(x: float4(scale, 0, 0, p.x), y: float4(0, scale, 0, p.y), z: float4(0, 0, scale, p.z)) }
}

/// One that moves: its places are in an array of their own, and are spread evenly over the time from `start` to `end`.
@Storable @frozen public struct RayMovingInstance: BitwiseCopyable, Sendable {
    public var look: UInt32, mask: UInt32
    private var table: UInt32 = 0
    public var label: UInt32, target: UInt64
    public var firstPlace: UInt32, placeCount: UInt32
    /// Whether it is gone before the start and after the end, or stays where it is then.
    public var isGoneBefore: UInt32, isGoneAfter: UInt32
    public var start: Float, end: Float

    public init<Level: RayLevel>(_ target: Stored<RayTarget<Level>>, places: Range<Int>, from start: Float = 0, to end: Float = 1, label: UInt32 = 0, mask: UInt32 = 0xFF, look: RayLook = []) {
        self.look = look.rawValue; self.mask = mask; self.label = label; self.target = target.id; firstPlace = UInt32(places.lowerBound); placeCount = UInt32(places.count)
        isGoneBefore = 0; isGoneAfter = 0; self.start = start; self.end = end
    }
}
