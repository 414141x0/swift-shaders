// Shaders/Shader.swift
// A whole shader: what it gets, what it does, and what it gives.

public import ShaderIR

/// A program for the GPU, written in Swift.
public struct Shader: Sendable {
    public let program: Program
    private let record: @Sendable (_ tells: Bool) -> Program
    /// The same program, but one that tells when it was given an index that there isn't, instead of silently taking the last one. That is for finding mistakes: it takes time, and
    /// it also tells of values that a `select` doesn't take in the end. The host gives it room for that, see `Input.report`.
    public var telling: Shader { Shader(program: record(true), record: record) }

    /// A program that many threads do at once.
    /// - Parameters:
    ///   - group: How many threads run together and share memory, up to 1024, for programs that count on it. All groups are whole then: threads also run for what is left of the
    ///     last one. 0 leaves it to the device.
    ///   - precise: Whether nothing may be computed in another order, and what isn't a number has to stay so.
    public static func kernel(_ name: String, group: Int = 0, precise: Bool = false, _ body: @escaping @Sendable (KernelInputs) -> Void) -> Shader {
        Shader(name, .kernel, precise, group: group) { body(KernelInputs()); return [] }
    }
    /// Where a corner of a triangle is, and nothing else.
    public static func vertex(_ name: String, _ body: @escaping @Sendable (VertexInputs) -> float4) -> Shader {
        Shader(name, .vertex, false) { [(.position, body(VertexInputs()).node)] }
    }
    /// Where a corner of a triangle is, and what the pixels get to know from it.
    public static func vertex<V: Varyings>(_ name: String, _ body: @escaping @Sendable (VertexInputs) -> (float4, V)) -> Shader {
        Shader(name, .vertex, false) {
            let (position, v) = body(VertexInputs()), (values, size) = v.written()
            return [(.position, position.node)] + (size.map { [(.pointSize, $0)] } ?? []) + values.enumerated().map { (.varying($0), $1) }
        }
    }
    /// The colour of a pixel, or several for as many textures: `Targets`.
    public static func fragment<C: FragmentResult>(_ name: String, precise: Bool = false, _ body: @escaping @Sendable (FragmentInputs) -> C) -> Shader {
        Shader(name, .fragment, precise) { body(FragmentInputs()).outputs }
    }
    /// The same for a shader that gets something from the corners.
    public static func fragment<V: Varyings, C: FragmentResult>(_ name: String, of: V.Type = V.self, precise: Bool = false, _ body: @escaping @Sendable (FragmentInputs, V) -> C) -> Shader {
        Shader(name, .fragment, precise) { body(FragmentInputs(), V.read()).outputs }
    }
    /// The same for what a mesh shader makes: `T` is that of the whole triangle.
    public static func fragment<V: Varyings, T: Varyings, C: FragmentResult>(_ name: String, of: V.Type = V.self, _ triangle: T.Type, precise: Bool = false, _ body: @escaping @Sendable (FragmentInputs, V, T) -> C) -> Shader {
        Shader(name, .fragment, precise) { body(FragmentInputs(), V.read(), T.read(isOfTriangle: true)).outputs }
    }
    /// Makes triangles by itself, in groups of threads, instead of one corner after another.
    /// - Parameters:
    ///   - group: How many threads a group has.
    ///   - corners: How many corners a group makes at most, up to 256.
    ///   - triangle: What is the same for a whole triangle.
    public static func mesh<V: Varyings, T: Varyings>(_ name: String, group: Int, corners: Int, triangles: Int, of: V.Type, _ triangle: T.Type, _ body: @escaping @Sendable (MeshInputs, Mesh<V, T>) -> Void) -> Shader {
        Shader(name, .mesh, false, group: group) { body(MeshInputs(), Mesh(corners: corners, triangles: triangles)); return [] }
    }
    public static func mesh<V: Varyings>(_ name: String, group: Int, corners: Int, triangles: Int, of: V.Type, _ body: @escaping @Sendable (MeshInputs, Mesh<V, Nothing>) -> Void) -> Shader {
        mesh(name, group: group, corners: corners, triangles: triangles, of: of, Nothing.self, body)
    }
    /// Decides how many groups of a mesh shader there are, and hands something on to them.
    public static func object(_ name: String, group: Int = 1, _ body: @escaping @Sendable (ObjectInputs) -> Void) -> Shader {
        Shader(name, .object, false, group: group) { body(ObjectInputs()); return [] }
    }

    private init(_ name: String, _ stage: Stage, _ isPrecise: Bool, group: Int = 0, _ body: @escaping @Sendable () -> [(Output, Node)]) {
        precondition(0...1024 ~= group, "a group has up to 1024 threads")
        let record: @Sendable (Bool) -> Program = { tells in
            var p = Recording.record(name, stage, group: group, tells: tells, body)
            p.isPrecise = isPrecise
            return p
        }
        self.init(program: record(false), record: record)
    }
    private init(program: Program, record: @escaping @Sendable (Bool) -> Program) { self.program = program; self.record = record }
}

// MARK: What a shader gets

/// The arguments, in the order in which the host gives them.
public protocol ShaderInputs: Sendable {}
extension ShaderInputs {
    public func reads<V: StoredValue>(_ type: V.Type) -> Reads<V.Host> { Reads(memory: buffer(.reads, V.shaderType, V.shaderType.byteCount)) }
    /// Structs, as the host has them.
    public func reads<T: BitwiseCopyable>(of type: T.Type) -> Reads<T> { Reads(memory: buffer(.reads, ValueType(.uint8), MemoryLayout<T>.stride)) }
    public func shares<V: StoredValue>(_ type: V.Type) -> Shares<V.Host> { Shares(memory: buffer(.writes, V.shaderType, V.shaderType.byteCount)) }
    public func shares<T: BitwiseCopyable>(of type: T.Type) -> Shares<T> { Shares(memory: buffer(.writes, ValueType(.uint8), MemoryLayout<T>.stride)) }
    public func value<V: ShaderValue>(_ type: V.Type = V.self) -> V { V(node: Recording.node(V.shaderType) { $0.field(.value, V.shaderType) }) }
    public func texture<T: HostNumber>(of type: T.Type = Float16.self) -> Texture<T> { Texture(handle(.flat, T.self)) }
    public func textureLayers<T: HostNumber>(of type: T.Type = Float16.self) -> TextureLayers<T> { TextureLayers(handle: Handle(handle(.layers, T.self))) }
    public func textureCube<T: HostNumber>(of type: T.Type = Float16.self) -> TextureCube<T> { TextureCube(handle: Handle(handle(.cube, T.self))) }
    public func textureVolume<T: HostNumber>(of type: T.Type = Float16.self) -> TextureVolume<T> { TextureVolume(handle: Handle(handle(.volume, T.self))) }
    public func textureDepth() -> TextureDepth { TextureDepth(handle: Handle(handle(.depth, Float.self))) }
    /// A texture to write to. Not every format can be read from as well.
    public func canvas<T: HostNumber>(of type: T.Type = Float16.self, isRead: Bool = false) -> Canvas<T> { Canvas(handle: Handle(handle(.flat, T.self, isRead ? .readWrite : .write)), isRead: isRead) }
    public func canvasLayers<T: HostNumber>(of type: T.Type = Float16.self) -> CanvasLayers<T> { CanvasLayers(handle: Handle(handle(.layers, T.self, .write))) }
    public func canvasVolume<T: HostNumber>(of type: T.Type = Float16.self) -> CanvasVolume<T> { CanvasVolume(handle: Handle(handle(.volume, T.self, .write))) }
    public func textures<T: HostNumber>(of type: T.Type = Float16.self, count: Int) -> Textures<T> {
        Textures(source: .field(handles(.texture(.flat, of: T.shaderType.scalar, .sample), count)), count: uint(count))
    }
    /// Textures whose handles are in a buffer.
    public func textures<T: HostNumber>(of type: T.Type = Float16.self) -> Textures<T> { let m = buffer(.reads, ValueType(.uint64), 8); return Textures(source: .memory(m), count: m.count) }
    public func sampler() -> Sampler { Sampler(Recording.add(.handle, .sampler, x: Recording.with { $0.handles(.sampler, .sampler, count: 1) })) }

    private func handle<T: HostNumber>(_ shape: TextureShape, _ t: T.Type, _ access: TextureAccess = .sample) -> Node { let type = ValueType.texture(shape, of: T.shaderType.scalar, access); return Recording.add(.handle, type, x: handles(type, 1)) }
    private func handles(_ type: ValueType, _ count: Int) -> Int { precondition(count > 0, "there has to be a texture"); return Recording.with { $0.handles(.texture, type, count: count) } }
    fileprivate func buffer(_ kind: Field.Kind, _ type: ValueType, _ stride: Int, each: Int = 0) -> Memory {
        let t = ValueType.pointer(to: type, in: .device)
        var number = 0, count = Ref.none
        let p = Recording.node(t) { r in let b = r.buffer(kind, t, stride: stride, each: each); (count, number) = (b.count, b.number); return b.pointer }
        return Memory(pointer: p, count: uint(node: Recording.node(.uint) { _ in count }), stride: stride, number: number)
    }
    fileprivate func input<V: ShaderValue>(_ i: Input) -> V { V(node: Recording.node(V.shaderType) { $0.input(i, V.shaderType) }) }
}

/// What can be asked for without saying more than its type: the next of the arguments.
public protocol ShaderArgument: Sendable { init(from inputs: some ShaderInputs) }
extension Value: ShaderArgument { public init(from inputs: some ShaderInputs) { self = inputs.value() } }
extension Vector: ShaderArgument { public init(from inputs: some ShaderInputs) { self = inputs.value() } }
extension Reads: ShaderArgument { public init(from inputs: some ShaderInputs) { self.init(memory: inputs.buffer(.reads, ValueType(.uint8), MemoryLayout<T>.stride)) } }
extension Shares: ShaderArgument { public init(from inputs: some ShaderInputs) { self.init(memory: inputs.buffer(.writes, ValueType(.uint8), MemoryLayout<T>.stride)) } }
extension Writes: ShaderArgument { public init(from inputs: some ShaderInputs) { self.init(memory: inputs.buffer(.writes, ValueType(.uint8), MemoryLayout<T>.stride, each: 1), each: 1) } }
extension Texture: ShaderArgument { public init(from inputs: some ShaderInputs) { self = inputs.texture(of: T.self) } }
extension TextureLayers: ShaderArgument { public init(from inputs: some ShaderInputs) { self = inputs.textureLayers(of: T.self) } }
extension TextureCube: ShaderArgument { public init(from inputs: some ShaderInputs) { self = inputs.textureCube(of: T.self) } }
extension TextureVolume: ShaderArgument { public init(from inputs: some ShaderInputs) { self = inputs.textureVolume(of: T.self) } }
extension TextureDepth: ShaderArgument { public init(from inputs: some ShaderInputs) { self = inputs.textureDepth() } }
/// As many as there are, whose handles are in an array.
extension Textures: ShaderArgument { public init(from inputs: some ShaderInputs) { self = inputs.textures(of: T.self) } }
extension Canvas: ShaderArgument { public init(from inputs: some ShaderInputs) { self = inputs.canvas(of: T.self) } }
extension CanvasLayers: ShaderArgument { public init(from inputs: some ShaderInputs) { self = inputs.canvasLayers(of: T.self) } }
extension CanvasVolume: ShaderArgument { public init(from inputs: some ShaderInputs) { self = inputs.canvasVolume(of: T.self) } }
extension Sampler: ShaderArgument { public init(from inputs: some ShaderInputs) { self = inputs.sampler() } }

/// What shaders get that run in groups of threads.
public protocol GroupInputs: ShaderInputs {}
extension GroupInputs {
    /// Where the thread is, in up to three directions, and in the first of them.
    public var position: uint3 { input(.threadPosition) }
    public var index: uint { position.x }
    /// Which group it is, and where the thread is in it.
    public var group: uint3 { input(.groupPosition) }
    public var positionInGroup: uint3 { input(.positionInGroup) }
    public var indexInGroup: uint { input(.indexInGroup) }
    public var simdGroup: uint { input(.simdIndex) }
    public var simdLane: uint { input(.simdLane) }
    public var simdWidth: uint { input(.simdWidth) }
}

public struct KernelInputs: GroupInputs {
    /// The place that only this thread writes to.
    public var own: Own { let p = position, n = size; return Own(index: p.x + n.x * (p.y + n.y * p.z), position: p.xy) }
    /// How many threads there are in each direction, and how many are in a group.
    public var size: uint3 { input(.gridSize) }
    public var groupSize: uint3 { input(.groupSize) }

    /// What each thread writes at its own place: `each` values, one after the other.
    public func writes<V: StoredValue>(_ type: V.Type, each: Int = 1) -> Writes<V.Host> { Writes(memory: buffer(.writes, V.shaderType, V.shaderType.byteCount, each: each), each: each) }
    public func writes<T: BitwiseCopyable>(of type: T.Type) -> Writes<T> { Writes(memory: buffer(.writes, ValueType(.uint8), MemoryLayout<T>.stride, each: 1), each: 1) }
}

public struct VertexInputs: ShaderInputs {
    public var vertex: uint { input(.vertex) }
    public var instance: uint { input(.instance) }
}

public struct FragmentInputs: ShaderInputs {
    /// Where the middle of the pixel is, how deep it is, and 1 / w.
    public var position: float4 { input(.position) }
    public var isFront: bool { input(.frontFacing) }
    /// Where the pixel is in the point that is drawn, from 0 to 1.
    public var placeInPoint: float2 { input(.pointCoordinate) }
    /// Which sample of the pixel it is. A shader that asks runs for each of them.
    public var sampleIndex: uint { input(.sampleIndex) }
    /// What is painted there already, read from the tile.
    public func painted<V: NumberValue>(_ type: V.Type = half4.self, target: Int = 0) -> V { input(.target(target)) }
    /// Paints nothing at this pixel.
    public func discard() { Recording.add(.discard, .nothing) }
}

/// What a shader for pixels can give.
public protocol FragmentResult: Sendable { var outputs: [(Output, Node)] { get } }
extension Value: FragmentResult { public var outputs: [(Output, Node)] { [(.target(0), colour(node))] } }
extension Vector: FragmentResult { public var outputs: [(Output, Node)] { [(.target(0), colour(node))] } }
/// A colour with fewer than four numbers is opaque. Without that, nobody knows what becomes of it where colours are blended.
private func colour(_ n: Node) -> Node {
    let scalar = n.type.scalar, lanes = Int(n.type.lanes)
    guard scalar.isFloat, lanes < 4 else { return n }
    var all = Node(known: ValueType(scalar, 4), [0, 0, 0, scalar == .half ? UInt32(Float16(1).bitPattern) : Float(1).bitPattern])
    for i in 0..<lanes { all = Recording.add(.insert, all.type, all, lanes == 1 ? n : Recording.add(.extract, n.type.lane, n, x: i), x: i) }
    return all
}
/// Colours for several textures, and how far away the pixel is, if the shader decides that.
public struct Targets: FragmentResult {
    public let outputs: [(Output, Node)]
    private init(_ colors: [Node], _ depth: float?) { outputs = colors.enumerated().map { (.target($0), colour($1)) } + (depth.map { [(.depth, $0.node)] } ?? []) }
    public init<A: NumberValue>(_ a: A, depth: float? = nil) { self.init([a.node], depth) }
    public init<A: NumberValue, B: NumberValue>(_ a: A, _ b: B, depth: float? = nil) { self.init([a.node, b.node], depth) }
    public init<A: NumberValue, B: NumberValue, C: NumberValue>(_ a: A, _ b: B, _ c: C, depth: float? = nil) { self.init([a.node, b.node, c.node], depth) }
    public init<A: NumberValue, B: NumberValue, C: NumberValue, D: NumberValue>(_ a: A, _ b: B, _ c: C, _ d: D, depth: float? = nil) { self.init([a.node, b.node, c.node, d.node], depth) }
}

// MARK: From the corners to the pixels

/// What the corners of a triangle say to its pixels. Both shaders go through it in the same way, so they can't misunderstand each other.
public protocol Varyings: Sendable {
    init()
    mutating func visit(_ v: inout VaryingVisitor)
}
public struct VaryingVisitor {
    fileprivate let isReading: Bool, isOfTriangle: Bool
    fileprivate var number = 0, written: [Node] = [], size: Node?

    private mutating func next<V: ShaderValue>(_ x: inout V, _ blend: Blend) {
        if isReading { let n = number, isOfTriangle = isOfTriangle; x = V(node: Recording.node(V.shaderType) { $0.input(isOfTriangle ? .ofTriangle(n) : .varying(n, blend), V.shaderType) }) } else { written.append(x.node) }
        number += 1
    }
    /// Goes smoothly from one corner to the next, as it would be seen in space.
    public mutating func smooth<V: FractionValue>(_ x: inout V) { next(&x, .smooth) }
    /// The same on the screen, which is quicker to compute where nothing is near or far.
    public mutating func straight<V: FractionValue>(_ x: inout V) { next(&x, .straight) }
    /// That of the first corner, for the whole triangle.
    public mutating func flat<V: NumberValue>(_ x: inout V) { next(&x, .flat) }
    /// How many pixels wide a point is, if points are drawn. Pixels don't get to know it: for them it is what it is at first.
    public mutating func pointSize(_ x: inout float) { if !isReading { size = x.node } }
}
extension Varyings {
    /// What it is for the pixel that the shader is at.
    static func read(isOfTriangle: Bool = false) -> Self {
        var visitor = VaryingVisitor(isReading: true, isOfTriangle: isOfTriangle), v = Self()
        v.visit(&visitor)
        return v
    }
    /// Its values, one after the other, and the size of a point.
    func written() -> (values: [Node], pointSize: Node?) {
        var visitor = VaryingVisitor(isReading: false, isOfTriangle: false), v = self
        v.visit(&visitor)
        return (visitor.written, visitor.size)
    }
}
