// Shaders/Textures.swift

import ShaderIR

/// How a texture is looked at between its pixels and beyond its edge.
public struct Sampler: Sendable {
    public enum Filter: UInt64, Sendable { case nearest, linear }
    public enum Edge: UInt64, Sendable { case zero, clamp, `repeat`, mirror }
    /// When a depth counts as one: if what one asks for is less than what is in the texture, and so on.
    public enum Comparison: UInt64, Sendable { case less = 1, lessOrEqual, greater, greaterOrEqual, equal, notEqual, always, never }
    let node: @Sendable () -> Node
    /// One that the shader brings with it.
    /// - Parameters:
    ///   - inPixels: Whether places are counted in pixels and not from 0 to 1.
    ///   - comparing: For `TextureDepth.compare`.
    public init(_ filter: Filter = .linear, _ edge: Edge = .clamp, inPixels: Bool = false, levels: Filter? = nil, comparing: Comparison = .never) {
        let e = edge.rawValue, f = filter.rawValue
        var bits: UInt64 = 0x7B_FF00_0000_0000 | comparing.rawValue << 16 | e | e << 3 | e << 6 | f << 9 | f << 11 | (inPixels ? 1 << 15 : 0)
        if let levels { bits |= (levels.rawValue + 1) << 13 }
        let (low, high) = (Int(Int32(truncatingIfNeeded: bits)), Int(Int32(truncatingIfNeeded: bits >> 32)))
        node = { Recording.add(.fixedSampler, .sampler, x: low, y: high) }
    }
    init(_ n: Node) { node = { n } }
}

/// What looking at a texture takes, whatever its shape is.
struct Handle: Sendable {
    let node: Node
    init(_ n: Node) { node = n }
    func sample<V: ShaderValue>(_ s: Sampler, _ place: Node, layer: uint = 0, level: float?, against: Node = .none) -> V { look(level == nil ? .fitting : .level, s, place, layer: layer, [(level ?? 0).node], against: against) }
    func look<V: ShaderValue>(_ look: Look, _ s: Sampler, _ place: Node, layer: uint = 0, _ more: [Node], against: Node = .none) -> V {
        V(node: Recording.add(.sample, V.shaderType, node, uint(look.rawValue).node, against, many: [s.node(), place, layer.node] + more))
    }
    func read<V: ShaderValue>(_ pixel: Node, layer: uint = 0, level: uint) -> V { V(node: Recording.add(.readTexture, V.shaderType, node, many: [pixel, layer.node, level.node])) }
    func write<V: ShaderValue>(_ pixel: Node, layer: uint = 0, _ colour: V) { Recording.add(.writeTexture, .nothing, node, many: [pixel, layer.node, colour.node]) }
    /// 0 is the width, 1 the height, and 2 the depth or the number of layers.
    func size(_ n: Int) -> uint { uint(.textureSize, node, x: n) }
    var size: uint2 { uint2(size(0), size(1)) }
}

/// A flat picture. `T` is what its pixels are made of: `Float`, `Float16` or a whole number.
public struct Texture<T: HostNumber>: Sendable {
    let handle: Handle
    init(_ n: Node) { handle = Handle(n) }
    public typealias Color = Vector<SIMD4<T>>

    /// The colour at a place between pixels. Without a level, the GPU takes the one that fits, which only works for pixels; elsewhere it is the largest.
    public func sample(_ place: float2, _ s: Sampler = Sampler(), level: float? = nil) -> Color { handle.sample(s, place.node, level: level) }
    /// The colour of one pixel. Beyond the edge it is zero.
    /// The level that fits, and `bias` more.
    public func sample(_ place: float2, _ s: Sampler = Sampler(), bias: float) -> Color { handle.look(.bias, s, place.node, [bias.node]) }
    /// Says how far it is to the next pixels, for which the level has to fit. Kernels have no such pixels, and where only some of them come nobody knows.
    public func sample(_ place: float2, _ s: Sampler = Sampler(), dx: float2, dy: float2) -> Color { handle.look(.steps, s, place.node, [dx.node, dy.node]) }
    /// One lane of each of the four pixels around a place: that below on the left, below on the right, above on the right, and above on the left.
    public func gather(_ place: float2, _ s: Sampler = Sampler(), lane: Int = 0) -> Color { precondition(0..<4 ~= lane, "a colour has four lanes"); return handle.look(.gather, s, place.node, [uint(lane).node]) }
    public func read(_ pixel: uint2, level: uint = 0) -> Color { handle.read(pixel.node, level: level) }
    public subscript(pixel: uint2) -> Color { read(pixel) }
    public var size: uint2 { handle.size }
    public var width: uint { handle.size(0) }
    public var height: uint { handle.size(1) }
}
/// Several pictures of one size, one on top of the other.
public struct TextureLayers<T: HostNumber>: Sendable {
    let handle: Handle
    public func sample(_ place: float2, layer: uint, _ s: Sampler = Sampler(), level: float? = nil) -> Vector<SIMD4<T>> { handle.sample(s, place.node, layer: layer, level: level) }
    public func sample(_ place: float2, layer: uint, _ s: Sampler = Sampler(), bias: float) -> Vector<SIMD4<T>> { handle.look(.bias, s, place.node, layer: layer, [bias.node]) }
    public func sample(_ place: float2, layer: uint, _ s: Sampler = Sampler(), dx: float2, dy: float2) -> Vector<SIMD4<T>> { handle.look(.steps, s, place.node, layer: layer, [dx.node, dy.node]) }
    public func gather(_ place: float2, layer: uint, _ s: Sampler = Sampler(), lane: Int = 0) -> Vector<SIMD4<T>> { precondition(0..<4 ~= lane, "a colour has four lanes"); return handle.look(.gather, s, place.node, layer: layer, [uint(lane).node]) }
    public func read(_ pixel: uint2, layer: uint, level: uint = 0) -> Vector<SIMD4<T>> { handle.read(pixel.node, layer: layer, level: level) }
    public var size: uint2 { handle.size }
    public var count: uint { handle.size(2) }
}
/// The six sides of a cube, seen from its middle.
public struct TextureCube<T: HostNumber>: Sendable {
    let handle: Handle
    public func sample(_ direction: float3, _ s: Sampler = Sampler(), level: float? = nil) -> Vector<SIMD4<T>> { handle.sample(s, direction.node, level: level) }
    public func sample(_ direction: float3, _ s: Sampler = Sampler(), bias: float) -> Vector<SIMD4<T>> { handle.look(.bias, s, direction.node, [bias.node]) }
    public func sample(_ direction: float3, _ s: Sampler = Sampler(), dx: float3, dy: float3) -> Vector<SIMD4<T>> { handle.look(.steps, s, direction.node, [dx.node, dy.node]) }
    public func read(_ pixel: uint2, side: uint, level: uint = 0) -> Vector<SIMD4<T>> { handle.read(pixel.node, layer: side, level: level) }
    public var size: uint2 { handle.size }
}
/// Colours in space.
public struct TextureVolume<T: HostNumber>: Sendable {
    let handle: Handle
    public func sample(_ place: float3, _ s: Sampler = Sampler(), level: float? = nil) -> Vector<SIMD4<T>> { handle.sample(s, place.node, level: level) }
    public func sample(_ place: float3, _ s: Sampler = Sampler(), bias: float) -> Vector<SIMD4<T>> { handle.look(.bias, s, place.node, [bias.node]) }
    public func sample(_ place: float3, _ s: Sampler = Sampler(), dx: float3, dy: float3) -> Vector<SIMD4<T>> { handle.look(.steps, s, place.node, [dx.node, dy.node]) }
    public func read(_ pixel: uint3, level: uint = 0) -> Vector<SIMD4<T>> { handle.read(pixel.node, level: level) }
    public var size: uint3 { uint3(handle.size, handle.size(2)) }
}
/// How far away things are, for shadows.
public struct TextureDepth: Sendable {
    let handle: Handle
    /// How much of what is there compares with `depth` as the sampler says, which has to be one with a comparison: 0 is nothing, 1 is all.
    public func compare(_ place: float2, with depth: float, _ s: Sampler, level: float? = nil) -> float { handle.sample(s, place.node, level: level, against: depth.node) }
    /// The depth itself, and those of the four pixels around a place, or whether each of them counts.
    public func sample(_ place: float2, _ s: Sampler = Sampler(), level: float? = nil) -> float { handle.sample(s, place.node, level: level) }
    public func gather(_ place: float2, _ s: Sampler = Sampler()) -> float4 { handle.look(.gather, s, place.node, []) }
    public func gather(_ place: float2, comparing depth: float, _ s: Sampler) -> float4 { handle.look(.gather, s, place.node, [], against: depth.node) }
}

/// A picture that is written to.
public struct Canvas<T: HostNumber>: Sendable {
    let handle: Handle, isRead: Bool
    /// Reading needs a canvas that was asked for with `isRead`.
    public subscript(pixel: uint2) -> Vector<SIMD4<T>> {
        get { precondition(isRead, "this canvas is only written to"); return handle.read(pixel.node, level: 0) }
        nonmutating set { handle.write(pixel.node, newValue) }
    }
    /// The pixel that is this thread's own.
    public subscript(own: Own) -> Vector<SIMD4<T>> { get { self[own.position] } nonmutating set { self[own.position] = newValue } }
    public var size: uint2 { handle.size }
}
public struct CanvasLayers<T: HostNumber>: Sendable {
    let handle: Handle
    public func write(_ colour: Vector<SIMD4<T>>, at pixel: uint2, layer: uint) { handle.write(pixel.node, layer: layer, colour) }
    public var size: uint2 { handle.size }
    public var count: uint { handle.size(2) }
}
public struct CanvasVolume<T: HostNumber>: Sendable {
    let handle: Handle
    public func write(_ colour: Vector<SIMD4<T>>, at pixel: uint3) { handle.write(pixel.node, colour) }
    public var size: uint3 { uint3(handle.size, handle.size(2)) }
}

/// Several textures, of which the GPU chooses.
public struct Textures<T: HostNumber>: Sendable {
    /// They are in a field of the arguments, or their numbers are in a buffer.
    enum Source { case field(Int), memory(Memory) }
    let source: Source
    public let count: uint
    /// If there is no such texture, it is the last one.
    public subscript(i: uint) -> Texture<T> {
        let type = ValueType.texture(.flat, of: T.shaderType.scalar, .sample)
        switch source {
        case .field(let n): return Texture(Recording.add(.handle, type, i.upTo(count - 1).node, x: n))
        case .memory(let m): return Texture(Recording.add(.load, type, m.address(i, ValueType(.uint64))))
        }
    }
}
