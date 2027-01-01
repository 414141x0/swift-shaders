// ShaderShapes/Curve.swift
// Curves between points, of numbers or of vectors.

public import Shaders

/// A curve of up to the third degree. However it is given, it is kept as what Bézier made of it: it begins at the first of its points and ends at the last, and both exactly.
///
///     let way = Curve.through(a, b, c, d)
///     let here = way.at(t), ahead = normalize(way.slope.at(t))
public struct Curve<V: FractionValue>: Sendable {
    /// One to four points. Those between the first and the last pull it towards them.
    public let points: [V]
    public init(points: [V]) { precondition(1...4 ~= points.count, "a curve has one to four points"); self.points = points }

    public static func line(_ a: V, _ b: V) -> Curve { Curve(points: [a, b]) }
    public static func bezier(_ a: V, _ b: V, _ c: V) -> Curve { Curve(points: [a, b, c]) }
    public static func bezier(_ a: V, _ b: V, _ c: V, _ d: V) -> Curve { Curve(points: [a, b, c, d]) }
    /// Goes near the points, and from one piece to the next as smoothly as it can: each piece takes the points of the one before but the first, and one more.
    public static func spline(_ a: V, _ b: V, _ c: V) -> Curve { Curve(points: [(a + b) * half, b, (b + c) * half]) }
    public static func spline(_ a: V, _ b: V, _ c: V, _ d: V) -> Curve {
        let third = each(1 / 3), first = b + (c - b) * third, second = c + (b - c) * third
        return Curve(points: [(a + (b - a) * each(2 / 3) + first) * half, first, second, (second + d + (c - d) * each(2 / 3)) * half])
    }
    /// From `b` to `c`, through both of them, as it comes from `a` and goes on to `d`. (Catmull and Rom)
    public static func through(_ a: V, _ b: V, _ c: V, _ d: V) -> Curve { let sixth = each(1 / 6); return Curve(points: [b, b + (c - a) * sixth, c - (d - b) * sixth, c]) }
    /// From one place to another, and how fast it is at both of them. (Hermite)
    public static func going(from a: V, at speed: V, to b: V, at last: V) -> Curve { let third = each(1 / 3); return Curve(points: [a, a + speed * third, b - last * third, b]) }

    /// Where it is, from 0 to 1.
    public func at(_ t: float) -> V {
        let s = Self.each(1 - t), t = Self.each(t)
        switch points.count {
        case 1: return points[0]
        case 2: return fma(points[0], s, points[1] * t)
        case 3: return fma(points[0], s * s, fma(points[1], Self.each(2) * s * t, points[2] * (t * t)))
        default:
            let three = Self.each(3)
            return fma(points[0], s * s * s, fma(points[1], three * s * s * t, fma(points[2], three * s * t * t, points[3] * (t * t * t))))
        }
    }
    /// How it changes, which is a curve itself: where it goes to, and how it bends (`slope.slope`).
    public var slope: Curve {
        if points.count == 1 { return Curve(points: [Self.each(0)]) }
        let n = Self.each(float(Float(points.count - 1)))
        return Curve(points: zip(points, points.dropFirst()).map { ($1 - $0) * n })
    }
    private static var half: V { each(0.5) }
    private static func each(_ x: float) -> V { V(inEach: x) }
}
