// ShaderShapes/Patches.swift
// Surfaces that are cut into as many triangles as they need where they are seen from: hills, cloth, everything that bends.

public import Shaders

/// Into how many pieces a patch is cut, from 1 to 64. Fractions count as the next whole number, and nothing is left of a patch where the largest is 0.
public struct Fineness: Sendable {
    /// Along its sides: where x is 0, where y is 0, where x is 1, and where y is 1. Two patches that share a side have to say the same for it. Then there is no gap between them.
    public var sides: float4
    /// At least so many inside. Where a side has more, the inside has as many.
    public var inside: float
    public init(sides: float4, inside: float) { self.sides = sides; self.inside = inside }
    public init(_ all: float) { self.init(sides: float4(repeating: all), inside: all) }
}

/// Two shaders that draw patches: squares from 0 to 1, each of which says how finely it is cut, and then where each of its points is.
///
///     let hills = Patches("hills", of: Ground.self) { o, i in
///         let patch = o.reads(of: Patch.self)[i]
///         return Fineness(sides: patch.sides, inside: 16)
///     } point: { m, i, at in
///         let patch = m.reads(of: Patch.self)[i], place = float3(patch.corner + at * patch.size, height(at))
///         return (camera * float4(place, 1), Ground(normal: …))
///     }
///
/// The host starts as many threads of `object` as there are patches, and `mesh` makes up to 128 triangles in each of its groups. A patch with three corners is a square of which one side is
/// so short that it is a point: `Patches.inTriangle`.
public struct Patches: Sendable {
    public let object: Shader, mesh: Shader
    private struct Order: BitwiseCopyable { var patch: UInt32, pieces: UInt32, sides: SIMD4<Float> }

    public init<V: Varyings>(_ name: String, of: V.Type = V.self, fineness: @escaping @Sendable (ObjectInputs, _ patch: uint) -> Fineness, point: @escaping @Sendable (MeshInputs, _ patch: uint, _ at: float2) -> (float4, V)) {
        object = .object(name + ".cut", group: 1, most: 64) { o in
            let f = fineness(o, o.index), s = f.sides, most = max(max(max(s.x, s.y), max(s.z, s.w)), f.inside)
            let pieces = uint(ceil(clamp(most, 0, 64))), tiles = (pieces + 7) / 8, order = o.payload(of: Order.self)[0 as uint]
            order.patch = o.index; order.pieces = pieces; order.sides = clamp(ceil(s), 1, float(max(pieces, 1)))
            o.setMeshGroups(uint3(tiles, tiles, 1))
        }
        // Each group makes a part of 8 × 8 squares, with the corners around them.
        mesh = .mesh(name + ".fill", group: 81, corners: 81, triangles: 128, of: V.self) { m, out in
            let order = m.payload(of: Order.self)[0 as uint], n = order.pieces, from = m.group.xy * 8, size = min(n - from, 8), i = m.indexInGroup
            let corner = min(from + uint2(i % 9, i / 9), n), place = float2(corner) / float(n), sides = order.sides
            /// On a side, the corners go to where the patch beside it has its own.
            func moved(_ x: float, _ pieces: float) -> float { rint(x * pieces) / pieces }
            let x = select(corner.y == 0, moved(place.x, sides.y), select(corner.y == n, moved(place.x, sides.w), place.x))
            let y = select(corner.x == 0, moved(place.y, sides.x), select(corner.x == n, moved(place.y, sides.z), place.y))
            let (at, value) = point(m, order.patch, float2(x, y))
            out.setCorner(i, at: at, value)
            If(i == 0) { out.setTriangleCount(size.x * size.y * 2) }
            let square = uint2(i % 8, i / 8)
            If(square.x < size.x && square.y < size.y) {
                let k = (square.y * size.x + square.x) * 2, a = square.y * 9 + square.x
                out.setTriangle(k, corners: uint3(a, a + 1, a + 9)); out.setTriangle(k + 1, corners: uint3(a + 10, a + 9, a + 1))
            }
        }
    }
    /// How near a point of a patch is to each of three corners. The side where y is 1 is the third corner, and the other sides are those of the triangle.
    public static func inTriangle(_ at: float2) -> float3 { float3((1 - at.x) * (1 - at.y), at.x * (1 - at.y), at.y) }
}
