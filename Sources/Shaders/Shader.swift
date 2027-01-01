// Shaders/Shader.swift
// A whole shader: what it gets, what it does, and what it gives.

public import ShaderIR

/// A program for the GPU, written in Swift.
public struct Shader: Sendable {
    public let program: Program

    /// A program that many threads do at once.
    public static func kernel(_ name: String, precise: Bool = false, _ body: (KernelInputs) -> Void) -> Shader {
        Shader(name, .kernel, precise) { body(KernelInputs()); return [] }
    }
    /// Where a corner of a triangle is, and nothing else.
    public static func vertex(_ name: String, _ body: (VertexInputs) -> float4) -> Shader {
        Shader(name, .vertex, false) { [(.position, body(VertexInputs()).node)] }
    }
    /// Where a corner of a triangle is, and what the pixels get to know from it.
    public static func vertex<V: Varyings>(_ name: String, _ body: (VertexInputs) -> (float4, V)) -> Shader {
        Shader(name, .vertex, false) {
            var (position, v) = body(VertexInputs())
            var visitor = VaryingVisitor(isReading: false)
            v.visit(&visitor)
            return [(.position, position.node)] + visitor.outputs
        }
    }
    /// The colour of a pixel.
    public static func fragment<C: NumberValue>(_ name: String, precise: Bool = false, _ body: (FragmentInputs) -> C) -> Shader {
        Shader(name, .fragment, precise) { [(.target(0), body(FragmentInputs()).node)] }
    }
    public static func fragment<V: Varyings, C: NumberValue>(_ name: String, of: V.Type = V.self, precise: Bool = false, _ body: (FragmentInputs, V) -> C) -> Shader {
        Shader(name, .fragment, precise) {
            var visitor = VaryingVisitor(isReading: true), v = V()
            v.visit(&visitor)
            return [(.target(0), body(FragmentInputs(), v).node)]
        }
    }

    private init(_ name: String, _ stage: Stage, _ isPrecise: Bool, _ body: () -> [(Output, Node)]) {
        var p = Recording.record(name, stage, body)
        p.isPrecise = isPrecise
        program = p
    }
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
    public func texture<T: HostNumber>(of type: T.Type = Float16.self) -> Texture<T> { Texture(Recording.add(.handle, .texture(.flat, of: T.shaderType.scalar, .sample), x: handles(.texture(.flat, of: T.shaderType.scalar, .sample)))) }
    public func canvas<T: HostNumber>(of type: T.Type = Float16.self) -> Canvas<T> { Canvas(Recording.add(.handle, .texture(.flat, of: T.shaderType.scalar, .write), x: handles(.texture(.flat, of: T.shaderType.scalar, .write)))) }
    public func textures<T: HostNumber>(of type: T.Type = Float16.self, count: Int) -> Textures<T> {
        Textures(source: .field(handles(.texture(.flat, of: T.shaderType.scalar, .sample), count)), count: uint(count))
    }
    /// Textures whose handles are in a buffer.
    public func textures<T: HostNumber>(of type: T.Type = Float16.self) -> Textures<T> { let m = buffer(.reads, ValueType(.uint64), 8); return Textures(source: .memory(m), count: m.count) }
    public func sampler() -> Sampler { Sampler(Recording.add(.handle, .sampler, x: Recording.with { $0.handles(.sampler, .sampler, count: 1) })) }

    private func handles(_ type: ValueType, _ count: Int = 1) -> Int { precondition(count > 0, "there has to be a texture"); return Recording.with { $0.handles(.texture, type, count: count) } }
    fileprivate func buffer(_ kind: Field.Kind, _ type: ValueType, _ stride: Int, each: Int = 0) -> Memory {
        let t = ValueType.pointer(to: type, in: .device)
        let p = Recording.node(t) { $0.field(kind, t, stride: stride, each: each) }
        return Memory(pointer: p, count: uint(node: Recording.node(.uint) { $0.countOfBuffer() }), stride: stride)
    }
    fileprivate func input<V: ShaderValue>(_ i: Input) -> V { V(node: Recording.node(V.shaderType) { $0.input(i, V.shaderType) }) }
}

public struct KernelInputs: ShaderInputs {
    /// Where the thread is, in up to three directions, and in the first of them.
    public var position: uint3 { input(.threadPosition) }
    public var index: uint { position.x }
    /// The place that only this thread writes to.
    public var own: Own { Own(index: index, position: position.xy) }
    /// How many threads there are, how many are in a group and in a SIMD group.
    public var size: uint3 { input(.gridSize) }
    public var groupSize: uint3 { input(.groupSize) }
    public var simdWidth: uint { input(.simdWidth) }
    /// Which group it is, and where the thread is in it.
    public var group: uint3 { input(.groupPosition) }
    public var positionInGroup: uint3 { input(.positionInGroup) }
    public var indexInGroup: uint { input(.indexInGroup) }
    public var simdGroup: uint { input(.simdIndex) }
    public var simdLane: uint { input(.simdLane) }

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
    /// What is painted there already, read from the tile.
    public func painted<V: NumberValue>(_ type: V.Type = half4.self, target: Int = 0) -> V { input(.target(target)) }
    /// Paints nothing at this pixel.
    public func discard() { Recording.add(.discard, .nothing) }
}

// MARK: From the corners to the pixels

/// What the corners of a triangle say to its pixels. Both shaders go through it in the same way, so they can't misunderstand each other.
public protocol Varyings {
    init()
    mutating func visit(_ v: inout VaryingVisitor)
}
public struct VaryingVisitor {
    let isReading: Bool
    var number = 0, outputs: [(Output, Node)] = []
    init(isReading: Bool) { self.isReading = isReading }

    private mutating func next<V: ShaderValue>(_ x: inout V, _ blend: Blend) {
        if isReading { let n = number; x = V(node: Recording.node(V.shaderType) { $0.input(.varying(n, blend), V.shaderType) }) } else { outputs.append((.varying(number), x.node)) }
        number += 1
    }
    /// Goes smoothly from one corner to the next, as it would be seen in space.
    public mutating func smooth<V: FractionValue>(_ x: inout V) { next(&x, .smooth) }
    /// The same on the screen, which is quicker to compute where nothing is near or far.
    public mutating func straight<V: FractionValue>(_ x: inout V) { next(&x, .straight) }
    /// That of the first corner, for the whole triangle.
    public mutating func flat<V: NumberValue>(_ x: inout V) { next(&x, .flat) }
}
