// Shaders/Inputs.swift
// What a shader gets: from the host, in the order in which it asks, and from the GPU.

import ShaderIR

/// The arguments, in the order in which the host gives them.
public protocol ShaderInputs: Sendable {}
extension ShaderInputs {
    public func reads<V: StoredValue>(_ type: V.Type) -> Reads<V.Host> { Reads(memory: buffer(.reads, V.shaderType, V.shaderType.byteCount)) }
    /// Structs, as the host has them.
    public func reads<T: BitwiseCopyable>(of type: T.Type) -> Reads<T> { Reads(memory: buffer(.reads, ValueType(.uint8), MemoryLayout<T>.stride)) }
    public func shares<V: StoredValue>(_ type: V.Type) -> Shares<V.Host> { Shares(memory: buffer(.writes, V.shaderType, V.shaderType.byteCount)) }
    public func shares<T: BitwiseCopyable>(of type: T.Type) -> Shares<T> { Shares(memory: buffer(.writes, ValueType(.uint8), MemoryLayout<T>.stride)) }
    public func value<V: ShaderValue>(_ type: V.Type = V.self) -> V { V(node: Recording.node(V.shaderType) { $0.field(.value, V.shaderType) }) }
    public func texture<T: HostNumber>(of type: T.Type = Float16.self) -> Texture<T> { Texture(from: self) }
    /// A texture to paint on.
    public func canvas<T: HostNumber>(of type: T.Type = Float16.self) -> Canvas<T> { Canvas(from: self) }
    public func sampler() -> Sampler { Sampler(from: self) }
    /// The next argument, whatever it is: `inputs.next(Layers<TextureCube<Float>>.self)`.
    public func next<A: ShaderArgument>(_ type: A.Type = A.self) -> A { A(from: self) }
    /// Textures that the host gives one by one, and of which the GPU chooses.
    public func textures<T: HostNumber>(of type: T.Type = Float16.self, count: Int) -> Textures<T> {
        precondition(count > 0, "there has to be a texture")
        return Textures(source: .field(Recording.with { $0.handles(.texture, Texture<T>.handleType, count: count) }), count: uint(count))
    }
    /// As many as there are, whose numbers are in an array of the host.
    public func textures<T: HostNumber>(of type: T.Type = Float16.self) -> Textures<T> { Textures(from: self) }

    package func buffer(_ kind: Field.Kind, _ type: ValueType, _ stride: Int, each: Int = 0, in space: Space = .device) -> Memory {
        let t = ValueType.pointer(to: type, in: space)
        var number = 0, count = Ref.none
        let p = Recording.node(t) { r in let b = r.buffer(kind, t, stride: stride, each: each); (count, number) = (b.count, b.number); return b.pointer }
        return Memory(pointer: p, count: uint(node: Recording.node(.uint) { _ in count }), stride: stride, number: number)
    }
    func input<V: ShaderValue>(_ i: Input) -> V { V(node: Recording.node(V.shaderType) { $0.input(i, V.shaderType) }) }
}

/// What can be asked for without saying more than its type: the next of the arguments.
public protocol ShaderArgument: Sendable { init(from inputs: some ShaderInputs) }
extension Value: ShaderArgument { public init(from inputs: some ShaderInputs) { self = inputs.value() } }
extension Vector: ShaderArgument { public init(from inputs: some ShaderInputs) { self = inputs.value() } }
extension Reads: ShaderArgument { public init(from inputs: some ShaderInputs) { self.init(memory: inputs.buffer(.reads, ValueType(.uint8), MemoryLayout<T>.stride)) } }
extension Shares: ShaderArgument { public init(from inputs: some ShaderInputs) { self.init(memory: inputs.buffer(.writes, ValueType(.uint8), MemoryLayout<T>.stride)) } }
extension Writes: ShaderArgument { public init(from inputs: some ShaderInputs) { self.init(memory: inputs.buffer(.writes, ValueType(.uint8), MemoryLayout<T>.stride, each: 1), each: 1) } }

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
    /// How many SIMD groups there are in a group.
    public var simdCount: uint { input(.simdCount) }
    /// The same for four threads that go side by side.
    public var quad: uint { input(.quadIndex) }
    public var quadLane: uint { input(.quadLane) }
    /// How many threads are in a group, and how many groups there are, in each direction.
    public var groupSize: uint3 { input(.groupSize) }
    public var groupCount: uint3 { input(.groupCount) }
}

public struct KernelInputs: GroupInputs {
    /// The place that only this thread writes to.
    public var own: Own { let p = position, n = size; return Own(index: p.x + n.x * (p.y + n.y * p.z), position: p) }
    /// How many threads there are in each direction.
    public var size: uint3 { input(.gridSize) }

    /// What each thread writes at its own place: `each` values, one after the other.
    public func writes<V: StoredValue>(_ type: V.Type, each: Int = 1) -> Writes<V.Host> { Writes(memory: buffer(.writes, V.shaderType, V.shaderType.byteCount, each: each), each: each) }
    public func writes<T: BitwiseCopyable>(of type: T.Type) -> Writes<T> { Writes(memory: buffer(.writes, ValueType(.uint8), MemoryLayout<T>.stride, each: 1), each: 1) }
}

public struct VertexInputs: ShaderInputs {
    public var vertex: uint { input(.vertex) }
    public var instance: uint { input(.instance) }
    /// Where the numbers of both begin, as the draw says.
    public var firstVertex: uint { input(.firstVertex) }
    public var firstInstance: uint { input(.firstInstance) }
    /// Which of several views it is for, if the same things are drawn for two eyes at once, and how many there are.
    public var view: uint { input(.view) }
    public var viewCount: uint { input(.viewCount) }
    /// Makes sure that the same numbers give the same place in every shader, so that what is drawn twice covers itself.
    public func keepPlaces() { Recording.with { $0.program.isInvariant = true } }
}

public struct FragmentInputs: ShaderInputs {
    /// Where the middle of the pixel is, how deep it is, and 1 / w.
    public var position: float4 { input(.position) }
    public var isFront: bool { input(.frontFacing) }
    /// Where the pixel is in the point that is drawn, from 0 to 1.
    public var placeInPoint: float2 { input(.pointCoordinate) }
    /// Which sample of the pixel it is. A shader that asks runs for each of them.
    public var sampleIndex: uint { input(.sampleIndex) }
    /// How near the pixel is to each corner: three numbers that are 1 together. Or those for its centroid, which is never outside of the triangle.
    public var nearness: float3 { input(.barycentric(.center)) }
    public var nearnessInside: float3 { input(.barycentric(.centroid)) }
    /// Which triangle it is, which view it is for, and into which layer and viewport it is drawn.
    public var triangle: uint { input(.primitive) }
    public var view: uint { input(.view) }
    public var layer: uint { input(.layer) }
    public var viewport: uint { input(.viewport) }
    /// Which samples of the pixel the triangle covers, one bit each.
    public var coverage: uint { only(.coverage, .coverageLeft) }
    /// The same, without the samples that something in front of it hides. What is hidden is left out before the shader runs then. A shader can ask for one of both.
    public var coverageLeft: uint { testFirst(); return only(.coverageLeft, .coverage) }
    private func only(_ one: Input, _ other: Input) -> uint { precondition(!Recording.with { $0.program.inputs.contains { $0.0 == other } }, "a shader knows either what a triangle covers or what is left of it"); return input(one) }
    /// What an earlier shader kept in the memory of the pixel.
    public func kept<P: Parts>(_ type: P.Type = P.self) -> P {
        var p = P(), v = PartVisitor(.reading { n, type in Recording.node(type) { $0.input(.ofTile(n), type) } })
        Recording.setTile(of: P.self)
        p.visit(&v)
        return p
    }
    /// What is painted there already, read from the tile.
    public func painted<V: NumberValue>(_ type: V.Type = half4.self, target: Int = 0) -> V { input(.target(target)) }
    /// Paints nothing at this pixel.
    public func discard() { Recording.add(.discard, .nothing) }
    /// Leaves out pixels that are hidden before the shader runs, even if it writes to memory. Without that, it also runs for some of them.
    public func testFirst() { Recording.with { $0.program.testsFirst = true } }
    /// Waits for whoever was at this pixel before, so that what the shader reads and writes in buffers and textures goes in the order of the triangles.
    public func takeTurns() { Recording.with { $0.program.isOrdered = true } }
}
