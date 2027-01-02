// Shaders/Parts.swift
// Structs whose values a shader goes through one by one: what pixels keep on their tile, and what functions are given.

public import ShaderIR

/// A struct of values. Whoever writes it and whoever reads it go through it in the same way, so they can't misunderstand each other.
///
///     struct Surface: Parts {
///         var colour = half4(), normal = half3(), roughness = half()
///         mutating func visit(_ v: inout PartVisitor) { v(&colour); v(&normal); v(&roughness) }
///     }
///
/// A single value is one as well.
public protocol Parts: Sendable {
    init()
    mutating func visit(_ v: inout PartVisitor)
}
public struct PartVisitor {
    enum Mode { case writing, reading((Int, ValueType) -> Node) }
    private let mode: Mode
    fileprivate private(set) var nodes: [Node] = []
    private var number = 0
    init(_ m: Mode) { mode = m }

    public mutating func callAsFunction<V: ShaderValue>(_ x: inout V) { x = V(node: next(V.shaderType, x.node)) }
    /// Another struct inside of it.
    @_disfavoredOverload public mutating func callAsFunction<P: Parts>(_ p: inout P) { p.visit(&self) }
    /// Memory of the host, for a function. It doesn't fit into a tile.
    public mutating func callAsFunction<T>(_ x: inout Reads<T>) { x = Reads(memory: next(x.memory)) }
    public mutating func callAsFunction<T>(_ x: inout Shares<T>) { x = Shares(memory: next(x.memory)) }
    private mutating func next(_ m: Memory) -> Memory { let m = m.whole; return Memory(pointer: next(.pointer(to: m.pointer.type.pointee, in: .device), m.pointer), count: uint(node: next(.uint, m.count.node)), stride: m.stride) }
    private mutating func next(_ type: ValueType, _ x: Node) -> Node {
        defer { number += 1 }
        switch mode {
        case .writing: nodes.append(x); return x
        case .reading(let read): return read(number, type)
        }
    }
}
extension Parts {
    /// Its values, one after the other.
    var nodes: [Node] { var v = PartVisitor(.writing), p = self; p.visit(&v); return v.nodes }
}
extension Value: Parts where T: HostNumber { public mutating func visit(_ v: inout PartVisitor) { v(&self) } }
extension Vector: Parts { public mutating func visit(_ v: inout PartVisitor) { v(&self) } }
extension Reads {
    /// None, as long as nobody gave any.
    public init() { memory = Memory(nowhere: T.self) }
}
extension Shares { public init() { memory = Memory(nowhere: T.self) } }
extension Memory {
    fileprivate init<T>(nowhere: T.Type) { self.init(pointer: Node(known: .pointer(to: ValueType(.uint8), in: .device), .zero), count: 0, stride: MemoryLayout<T>.stride) }
}

// MARK: Functions

/// A function that other shaders call. Its type says what it is given and what it makes, so that no table has one in it that its callers don't expect.
public struct ShaderFunction<Given: Parts, Result: ShaderValue>: Sendable { public let shader: Shader }

/// Functions that are given `Given` and make `Result` of it, and of which the GPU chooses one: `materials[surface.material](surface)`.
///
/// What is known while a shader is written down is better said with a `switch`: then the compiler sees all of it. This is for functions that come later, or that are so many that no
/// shader should have all of them in it. Each of them is a `Shader.function`.
public struct Functions<Given: Parts, Result: ShaderValue>: ShaderHandle {
    let node: Node
    public static var handleType: ValueType { ValueType(form: .functions) }
    public init(handle: Node) { node = handle }
    public var count: uint { uint(.textureFact, node, x: Int(TextureFact.width.rawValue)) }
    /// If there is no such one, it is the last.
    public subscript(i: uint) -> Chosen { Chosen(table: node, number: i.upTo(count - 1).node) }
    public struct Chosen: Sendable {
        let table: Node, number: Node
        public func callAsFunction(_ g: Given) -> Result { Result(node: Recording.add(.invoke, Result.shaderType, table, number, many: g.nodes)) }
    }
}

// MARK: Tiles

extension Recording {
    /// Says what pixels keep. All that a shader says about it has to be the same.
    static func setTile<P: Parts>(of type: P.Type) {
        let tile = Program.Tile(P().nodes.map { $0.type })
        precondition(!tile.types.contains { $0.form != .number || $0.scalar == .bool }, "a tile only keeps numbers")
        with { r in precondition(r.program.tile == nil || r.program.tile == tile, "a shader knows one kind of pixel only"); r.program.tile = tile }
    }
}

/// What a kernel for tiles finds of each pixel: whatever shaders for pixels have kept there (`Targets.keeping`), and what it leaves for those that come.
/// Nothing of it ever goes to memory.
///
///     let gpuPass = Shader.kernel("light", group: 1024) { t in
///         let pixels = TileMemory<Surface>()
///         let s = pixels[t.pixel]
///         TileColor<half4>()[t.pixel] = lit(s)
///     }
public struct TileMemory<P: Parts>: Sendable {
    private let sample: uint
    public init() { Recording.setTile(of: P.self); sample = 0 }
    private init(sample: uint) { self.sample = sample }
    /// The same for another sample of each pixel.
    public func sample(_ n: uint) -> TileMemory { TileMemory(sample: n) }
    public subscript(pixel: ushort2) -> P {
        get { var p = P(), v = PartVisitor(.reading { n, type in Recording.add(.load, type, place(pixel, n)) }); p.visit(&v); return p }
        nonmutating set { for (n, x) in newValue.nodes.enumerated() { Recording.add(.store, .nothing, place(pixel, n), x) } }
    }
    /// Where the first pixel keeps one of its parts.
    func place<V: NumberValue>(of part: (P) -> V) -> Node {
        let all = self[ushort2(0, 0)], chosen = part(all).node
        guard let n = all.nodes.firstIndex(where: { $0.isSame(as: chosen) }) else { preconditionFailure("only a part as it is can be taken, and nothing that is worked out from it") }
        return place(ushort2(0, 0), n)
    }
    private func place(_ pixel: ushort2, _ n: Int) -> Node {
        let tile = Recording.with { $0.program.tile }, t = ValueType.pointer(to: tile?.types[n] ?? .nothing, in: .tile)
        return Recording.add(.tilePixel, t, pixel.node, sample.node, x: tile?.offsets[n] ?? 0)
    }
}
/// A colour that is being painted, as a kernel for tiles finds it: no texture is read or written for it.
public struct TileColor<V: NumberValue>: Sendable {
    private let target: Int, sample: uint
    public init(target: Int = 0) { precondition(0..<8 ~= target, "there are up to eight targets"); Recording.with { $0.program.tileTargets[target] = V.shaderType }; self.init(target, 0) }
    private init(_ t: Int, _ s: uint) { target = t; sample = s }
    public func sample(_ n: uint) -> TileColor { TileColor(target, n) }
    public subscript(pixel: ushort2) -> V {
        get { V(.readTarget, pixel.node, sample.node, x: target) }
        nonmutating set { Recording.add(.writeTarget, .nothing, pixel.node, sample.node, newValue.node, x: target) }
    }
}
extension KernelInputs {
    /// For a kernel that runs for each tile: which pixel of it this thread has, and which one that is in the whole picture.
    public var pixel: ushort2 { ushort2(positionInGroup.xy) }
    public var pixelInPicture: uint2 { position.xy }
    /// Where in the picture the tile begins.
    public var corner: uint2 { group.xy * groupSize.xy }
}
