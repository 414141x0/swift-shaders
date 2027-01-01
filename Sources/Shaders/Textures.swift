// Shaders/Textures.swift

import ShaderIR

/// How a texture is looked at between its pixels and beyond its edge.
public struct Sampler: Sendable {
    public enum Filter: UInt64, Sendable { case nearest, linear }
    public enum Edge: UInt64, Sendable { case zero, clamp, `repeat`, mirror }
    let node: @Sendable () -> Node
    /// One that the shader brings with it. In `inPixels`, places are counted in pixels and not from 0 to 1.
    public init(_ filter: Filter = .linear, _ edge: Edge = .clamp, inPixels: Bool = false, levels: Filter? = nil) {
        let e = edge.rawValue, f = filter.rawValue
        var bits: UInt64 = 0x7B_FF00_0008_0000 | e | e << 3 | e << 6 | f << 9 | f << 11 | (inPixels ? 1 << 15 : 0)
        if let levels { bits |= (levels.rawValue + 1) << 13 }
        let (low, high) = (Int(Int32(truncatingIfNeeded: bits)), Int(Int32(truncatingIfNeeded: bits >> 32)))
        node = { Recording.add(.fixedSampler, .sampler, x: low, y: high) }
    }
    init(_ n: Node) { node = { n } }
}

/// What a texture's pixels are: `Float`, `Float16` or a whole number.
public struct Texture<T: HostNumber>: Sendable {
    let handle: Node
    init(_ n: Node) { handle = n }
    public typealias Color = Vector<SIMD4<T>>

    /// The colour at a place between pixels. Without a level, the GPU takes the one that fits, which only works for pixels; elsewhere it is the largest.
    public func sample(_ place: float2, _ s: Sampler = Sampler(), level: float? = nil) -> Color {
        Color(node: Recording.add(.sample, SIMD4<T>.shaderType, handle, (level == nil ? uint(0) : uint(1)).node, many: [s.node(), place.node, uint(0).node, (level ?? 0).node]))
    }
    /// The colour of one pixel. Beyond the edge it is zero.
    public func read(_ pixel: uint2, level: uint = 0) -> Color { Color(node: Recording.add(.readTexture, SIMD4<T>.shaderType, handle, many: [pixel.node, uint(0).node, level.node])) }
    public subscript(pixel: uint2) -> Color { read(pixel) }
    public var width: uint { size(0) }
    public var height: uint { size(1) }
    public var size: uint2 { uint2(width, height) }
    private func size(_ n: Int) -> uint { uint(.textureSize, handle, x: n) }
}

/// A texture that is written to.
public struct Canvas<T: HostNumber>: Sendable {
    let handle: Node
    init(_ n: Node) { handle = n }
    public subscript(pixel: uint2) -> Vector<SIMD4<T>> {
        get { Texture<T>(handle).read(pixel) }
        nonmutating set { Recording.add(.writeTexture, .nothing, handle, many: [pixel.node, uint(0).node, newValue.node]) }
    }
    /// The pixel that is this thread's own.
    public subscript(own: Own) -> Vector<SIMD4<T>> { get { self[own.position] } nonmutating set { self[own.position] = newValue } }
    public var width: uint { uint(.textureSize, handle, x: 0) }
    public var height: uint { uint(.textureSize, handle, x: 1) }
    public var size: uint2 { uint2(width, height) }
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
        case .field(let n): return Texture(Recording.add(.handle, type, min(i, count - 1).node, x: n))
        case .memory(let m): return Texture(Recording.add(.load, type, m.address(i, ValueType(.uint64))))
        }
    }
}
