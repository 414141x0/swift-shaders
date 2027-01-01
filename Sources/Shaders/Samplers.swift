// Shaders/Samplers.swift

import ShaderIR

/// How a texture is looked at between its pixels and beyond its edge. What isn't usual is said afterwards: `Sampler(.linear, .repeat).sharp(8)`.
public struct Sampler: Sendable {
    public enum Filter: UInt64, Sendable { case nearest, linear }
    /// What is beyond the edge: nothing (or what `beyond` says), the last pixel, the texture again, or its mirror image.
    public enum Edge: UInt64, Sendable { case zero, clamp, `repeat`, mirror }
    /// When a depth counts as one: if what one asks for is less than what is in the texture, and so on.
    public enum Comparison: UInt64, Sendable { case less = 1, lessOrEqual, greater, greaterOrEqual, equal, notEqual, always, never }
    public enum Beyond: UInt64, Sendable { case clear, black, white }
    /// What becomes of the pixels around a place: their mean, or the least or the largest of them.
    public enum Mixture: UInt64, Sendable { case mean, least, most }

    private enum Source { case known(UInt64, bias: UInt16), given(Node) }
    private let source: Source
    /// One that the shader brings with it.
    /// - Parameters:
    ///   - inPixels: Whether places are counted in pixels and not from 0 to 1.
    ///   - levels: How it goes from one level to the next. Without it, there is only the largest.
    ///   - comparing: For `compare` of a depth.
    public init(_ filter: Filter = .linear, _ edge: Edge = .clamp, inPixels: Bool = false, levels: Filter? = nil, comparing: Comparison = .never) {
        let e = edge.rawValue, f = filter.rawValue, way: UInt64 = levels.map { ($0.rawValue + 1) << 13 } ?? 0
        source = .known(0x7B_FF00_0000_0000 | comparing.rawValue << 16 | e | e << 3 | e << 6 | f << 9 | f << 11 | (inPixels ? 1 << 15 : 0) | way, bias: 0)
    }
    private init(_ s: Source) { source = s }

    private func with(_ bits: UInt64, in mask: UInt64, bias: UInt16? = nil) -> Sampler {
        guard case .known(let all, let old) = source else { preconditionFailure("only the host can change a sampler that it gives") }
        return Sampler(.known(all & ~mask | bits, bias: bias ?? old))
    }
    /// Another edge in each direction.
    public func edges(_ x: Edge, _ y: Edge, _ z: Edge = .clamp) -> Sampler { with(x.rawValue | y.rawValue << 3 | z.rawValue << 6, in: 0x1FF) }
    /// What is beyond an edge that is `zero`.
    public func beyond(_ b: Beyond) -> Sampler { with(b.rawValue << 56, in: 3 << 56) }
    /// What it does where the texture is seen smaller than it is.
    public func smaller(_ f: Filter) -> Sampler { with(f.rawValue << 11, in: 3 << 11) }
    /// Takes up to `n` places along the direction in which a surface is seen from the side.
    public func sharp(_ n: Int) -> Sampler { precondition(1...16 ~= n, "that is between 1 and 16 places"); return with(UInt64(n - 1) << 20, in: 15 << 20) }
    /// Only looks at these levels.
    public func levels(_ range: ClosedRange<Float>) -> Sampler { with(UInt64(Float16(range.lowerBound).bitPattern) << 24 | UInt64(Float16(range.upperBound).bitPattern) << 40, in: 0xFFFF_FFFF << 24) }
    /// Looks at a level that is so much smaller than the one that fits. GPUs before the Apple 10 family don't: there, it is said where it is looked at (`bias`).
    public func shifted(by levels: Float) -> Sampler { with(0, in: 0, bias: Float16(levels).bitPattern) }
    /// Instead of the mean of the pixels around a place, their least or largest number. GPUs before the Apple 10 family give the mean: there, `gather` and `min` do it.
    public func taking(_ m: Mixture) -> Sampler { with(m.rawValue << 58, in: 3 << 58) }

    var node: Node {
        switch source {
        case .given(let n): n
        case .known(let bits, let bias): Recording.add(.fixedSampler, .sampler, uint(UInt32(bias)).node, x: Int(Int32(truncatingIfNeeded: bits)), y: Int(Int32(truncatingIfNeeded: bits >> 32)))
        }
    }
}
extension Sampler: ShaderHandle {
    public static var handleType: ValueType { .sampler }
    public init(handle: Node) { self.init(.given(handle)) }
}
