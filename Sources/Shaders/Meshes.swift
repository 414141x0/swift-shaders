// Shaders/Meshes.swift
// Shaders that make triangles by themselves: an object shader says how many groups there are, and each group of a mesh shader makes some.

import ShaderIR

public struct ObjectInputs: GroupInputs {
    /// How many groups of the mesh shader there are. One thread says it for its whole group.
    public func setMeshGroups(_ n: uint3) { Recording.add(.setMesh, .nothing, .none, n.node, x: Int(MeshPart.gridSize.rawValue)) }
    /// What is handed on to all of these groups: `count` values that the threads of this group fill together.
    public func payload<V: StoredValue>(_ type: V.Type, count: Int) -> Shares<V.Host> { Shares(memory: handed(V.shaderType, V.shaderType.byteCount, count)) }
    public func payload<T: BitwiseCopyable>(of type: T.Type, count: Int = 1) -> Shares<T> { Shares(memory: handed(ValueType(.uint8), MemoryLayout<T>.stride, count)) }
}
public struct MeshInputs: GroupInputs {
    /// What the object shader hands on, which has to be declared in the same way there.
    public func payload<V: StoredValue>(_ type: V.Type, count: Int) -> Reads<V.Host> { Reads(memory: handed(V.shaderType, V.shaderType.byteCount, count)) }
    public func payload<T: BitwiseCopyable>(of type: T.Type, count: Int = 1) -> Reads<T> { Reads(memory: handed(ValueType(.uint8), MemoryLayout<T>.stride, count)) }
}
private func handed(_ type: ValueType, _ stride: Int, _ count: Int) -> Memory {
    precondition(count > 0 && stride * count <= 16384, "a payload has up to 16,384 bytes")
    let p = Recording.node(.pointer(to: type, in: .payload)) { r in
        precondition(r.program.payloadBytes == 0, "there is one payload only")
        r.program.payloadBytes = stride * count
        return r.add(Instruction(.payload, .pointer(to: type, in: .payload)))
    }
    return Memory(pointer: p, count: uint(count), stride: stride)
}

/// Nothing besides their places.
public struct Nothing: Varyings { public init() {}; public mutating func visit(_ v: inout VaryingVisitor) {} }

/// What a mesh shader makes of its corners.
public enum MeshKind: Int, Sendable { case points = 1, lines, triangles }

/// What a group of a mesh shader makes. Any of its threads can say any part of it.
public struct Mesh<Corner: Varyings, Triangle: Varyings>: Sendable {
    private let corners: uint, triangles: uint, indices: uint, kind: MeshKind
    init(corners: Int, triangles: Int, kind: MeshKind) {
        precondition(1...256 ~= corners && 1...512 ~= triangles, "a group makes up to 256 corners and 512 triangles")
        let c = Corner().written(), t = Triangle().written()
        var mesh = Program.Mesh(corners: corners, triangles: triangles, each: kind.rawValue, cornerData: c.values.map { $0.type }, triangleData: t.values.map { $0.type })
        mesh.cornerOthers = c.others.map { $0.0 }; mesh.triangleOthers = t.others.map { $0.0 }
        Recording.with { [mesh] in $0.program.mesh = mesh }
        self.corners = uint(corners); self.triangles = uint(triangles); indices = uint(kind.rawValue * triangles); self.kind = kind
    }
    private func set(_ part: MeshPart, _ i: uint, _ x: Node, _ n: Int = 0) { Recording.add(.setMesh, .nothing, i.node, x, x: Int(part.rawValue), y: n) }
    private func set(_ others: [(Output, Node)], _ i: uint) {
        for (o, x) in others {
            switch o {
            case .clip(let n): set(.clip, i, x, n)
            case .pointSize: precondition(kind == .points, "only points have a size"); set(.pointSize, i, x)
            case .layer: set(.layer, i, x)
            case .viewport: set(.viewport, i, x)
            case .isHidden: set(.isHidden, i, x)
            default: set(.number, i, x)
            }
        }
    }

    /// How many triangles there are. One thread says it for its group.
    public func setTriangleCount(_ n: uint) { Recording.add(.setMesh, .nothing, .none, n.upTo(triangles).node, x: Int(MeshPart.triangleCount.rawValue)) }
    public func setCorner(_ i: uint, at place: float4, _ corner: Corner = Corner()) {
        let i = i.upTo(corners - 1), w = corner.written()
        set(.position, i, place.node)
        for (n, x) in w.values.enumerated() { set(.cornerData, i, x, n) }
        set(w.others, i)
    }
    /// Which corner is the `i`th: each triangle has three, one after the other. (A line has two, and a point one.)
    public func setIndex(_ i: uint, _ corner: uint) { set(.index, i.upTo(indices - 1), uchar(corner.upTo(corners - 1)).node) }
    /// The three corners of a triangle.
    public func setTriangle(_ i: uint, corners c: uint3) { for k in 0..<3 { setIndex(i * 3 + uint(k), c[k]) } }
    public func setTriangle(_ i: uint, _ triangle: Triangle) {
        let i = i.upTo(triangles - 1), w = triangle.written()
        for (n, x) in w.values.enumerated() { set(.triangleData, i, x, n) }
        set(w.others, i)
    }
}
