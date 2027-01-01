// ShaderShapes/RoundedBox.swift
// The shape that interfaces are made of, for pixels: how far they are from its edge, and how dark its shadow is there.

import ShaderDialect
public import Shaders

/// What a point knows of the edge of a shape.
public struct Edge: Sendable {
    /// How far the point is outside. Inside, it is less than 0.
    public var distance: float
    /// Which way the nearest part of the edge faces, with the length 1.
    public var normal: float2
    public init(distance: float, normal: float2) { self.distance = distance; self.normal = normal }
    /// How much of a pixel there is inside. `pixel` is how large one is.
    public func coverage(pixel: float = 1) -> float { saturate(0.5 - distance / pixel) }
}

/// A box with round corners. Places are counted from its middle.
///
///     let box = RoundedBox(extent: size / 2, radius: 12)
///     return color * half(box.edge(at: place).coverage())
public struct RoundedBox: Sendable {
    /// Half of its size.
    public var extent: float2
    public var radius: float
    /// Whether corners bend slowly, as Apple draws them. A circle meets a straight line with a jump: all at once the edge is bent, and light that runs along it stops there. These begin 1.53 radii
    /// before the corner, or later if there is no room, for each side on its own, and lie up to 1.4 % of the radius inside of the circle. Up to a few millionths of the radius they are the curve of
    /// `RoundedRectangle(style: .continuous)`: the middle as a polynomial, and the way there as the cubic it is, in two steps of Newton's method.
    public var isContinuous: bool

    public init(extent: float2, radius: float, isContinuous: bool = true) { self.extent = extent; self.radius = radius; self.isContinuous = isContinuous }

    /// - Parameter depth: Farther inside than that, it doesn't have to be exact. That is quicker.
    public func edge(at p: float2, depth: float = 1e9) -> Edge { let e = found(p, depth); return Edge(distance: e.x, normal: e.yz) }

    @OnGPU private func found(_ p: float2, _ depth: float) -> float3 {
        let r = radius, q = abs(p) - extent + r, side = select(p >= 0, float2(1, 1), float2(-1, -1)), farthest = max(q.x, q.y)
        let d = length(max(q, 0)) + min(farthest, 0) - r
        let n = farthest > 0 ? normalize(max(q, 1e-4)) : q.x > q.y ? float2(1, 0) : float2(0, 1), plain = float3(d, n.x * side.x, n.y * side.y)
        if !isContinuous || r <= 0 || d < -depth || farthest <= 0 { return plain }
        let isSteep = q.x > q.y, rooms = saturate((extent / r - 1) / 0.52866), u = (isSteep ? q.yx : q) / r, room = isSteep ? rooms.y : rooms.x
        if u.x <= -0.52866 * room { return plain }

        let h = normalize(float2(max(u.x, 0), u.y)), w = (h.y - h.x) * 0.70710678
        var out: float3
        if w < 0.39549 {
            let w2 = w * w, turn = (0.07562172 + 0.04472888 * w2) * w * (h.x + h.y) * -0.70710678
            out = float3(-0.00196382 + (0.03781086 + 0.01118222 * w2) * w2, h.x + turn * h.y, h.y - turn * h.x)
        } else { out = Self.bend(u.x, h, room) }
        // What is as round as it can be on all sides is a circle.
        let share = saturate(max(rooms.x, rooms.y) * 20), m = mix(n, isSteep ? out[2, 1] : out.yz, share) * side
        return float3(d + out.x * r * share, m.x, m.y)
    }
    /// The way from a straight side to a corner with the radius 1: how far outside of the circle it is, and which way it faces.
    private static func bend(_ along: float, _ h: float2, _ room: float) -> float3 {
        let start = 1 + 0.52866 * room, b1 = 0.96 + 0.12849 * room, b2 = 0.82 + 0.04841 * room, off = min(along, 0), isStraight = along < 0
        let k1 = 3 * (b1 - start), k2 = 3 * (start - 2 * b1 + b2), k3 = 0.63149 - start + 3 * (b1 - b2)
        func place(_ t: float) -> (x: float, y: float, dx: float, dy: float) {
            (start + t * (k1 + t * (k2 + t * k3)), 0.07491 * t * t * t, k1 + t * (2 * k2 + 3 * k3 * t), 0.22473 * t * t)
        }
        var t = saturate((start - 1 + select(isStraight, along, h.x)) / (start - 0.63149))
        for _ in 0..<2 {
            let p = place(t), miss = (1 - p.x) * h.y - (1 - p.y) * h.x - off
            t = saturate(t - miss / (p.dy * h.x - p.dx * h.y))
        }
        let p = place(t), m = normalize(float2(p.dy, -p.dx))
        return float3(select(isStraight, p.y, 1 - length(1 - float2(p.x, p.y))), m.x, m.y)
    }

    /// How much there is of it at a point if it is blurred, as shadows are. Its corners are circles then, which nobody can see.
    /// - Parameters:
    ///   - sigma: That of the bell curve. It is more than 0.
    ///   - rows: A row of it is exact. That many are added up.
    public func blurred(at p: float2, sigma: float, rows: Int = 4) -> float {
        let low = p.y - extent.y, high = p.y + extent.y, start = clamp(-3 * sigma, low, high), end = clamp(3 * sigma, low, high), h = (end - start) / float(rows)
        var sum = float(0), y = start + h / 2
        for _ in 0..<rows {
            let d = min(extent.y - radius - abs(p.y - y), 0), wide = extent.x - radius + sqrt(max(0, radius * radius - d * d))
            let part = errorFunction((p.x + float2(-wide, wide)) * (0.70710678 / sigma)), bell = exp(-(y * y) / (2 * sigma * sigma)) / (2.50662827 * sigma)
            sum += (part.y - part.x) * 0.5 * bell * h
            y += h
        }
        return sum
    }
    /// That of a step that is blurred, up to 0.0005.
    private func errorFunction(_ x: float2) -> float2 {
        let s = sign(x), a = abs(x), y = 1 + (0.278393 + (0.230389 + 0.078108 * (a * a)) * a) * a, y2 = y * y
        return s - s / (y2 * y2)
    }
}
