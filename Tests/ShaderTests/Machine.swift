// A small host: gives a shader its arguments and brings back what it wrote.
import AIR
import Foundation
import Metal
import ShaderIR
import Shaders
import Testing

// C has a type of this name too.
typealias uint = Shaders.uint

enum Argument { case buffer([UInt32]), value([UInt32]), texture(any MTLTexture), handle(MTLResourceID, [any MTLResource]) }
func floats(_ x: [Float]) -> Argument { .buffer(x.map(\.bitPattern)) }
func value(_ x: Float) -> Argument { .value([x.bitPattern]) }
func number(_ x: UInt32) -> Argument { .value([x]) }

extension Trait where Self == ConditionTrait {
    static var onNewerGPUs: Self { .enabled(if: Machine.isNewer, "this GPU doesn't have that") }
}

struct Machine {
    let device: any MTLDevice
    var queue: any MTLCommandQueue
    static let shared = Machine()
    /// Whether the GPU is of the Apple 9 family or newer. Older ones don't have all that the language has: M1, M2, and phones up to the A16.
    static let isNewer = shared.device.supportsFamily(.apple9)
    init() { device = MTLCreateSystemDefaultDevice()!; queue = device.makeCommandQueue()! }

    /// Writes each shader as a text into the folder that `SHADERS` names, for `Tools/compare.sh`. The same one is the same file.
    private static let folder = ProcessInfo.processInfo.environment["SHADERS"]
    static func keep(_ p: Program) {
        guard let folder else { return }
        let text = p.text, hash = text.utf8.reduce(0xCBF2_9CE4_8422_2325 as UInt64) { ($0 ^ UInt64($1)) &* 0x100_0000_01B3 }
        try? text.write(toFile: "\(folder)/\(p.name).\(String(hash, radix: 16)).txt", atomically: true, encoding: .utf8)
    }

    func function(_ s: Shader, bindsTextures: Bool = false) throws -> any MTLFunction {
        Self.keep(s.program)
        let bytes = AIR.library([s.program], bindsTextures: bindsTextures)
        let library = try device.makeLibrary(data: bytes.withUnsafeBytes { unsafe DispatchData(bytes: $0) })
        return try #require(library.makeFunction(name: s.program.name))
    }

    /// The struct of arguments, and the buffers in it.
    func arguments(_ p: Program, _ given: [Argument]) -> (bytes: [UInt8], buffers: [any MTLBuffer], textures: [any MTLTexture], others: [any MTLResource]) {
        var bytes = [UInt8](repeating: 0, count: p.hostBytes), buffers: [any MTLBuffer] = [], textures: [any MTLTexture] = [], others: [any MTLResource] = []
        func put(_ x: UInt64, _ n: Int, at i: Int) { for k in 0..<n { bytes[i + k] = UInt8(truncatingIfNeeded: x >> (8 * UInt64(k))) } }
        precondition(given.count == p.fields.reduce(0) { $0 + ($1.kind == .texture ? $1.count : 1) - ($1.stride > 0 ? 1 : 0) })
        var i = 0, isCount = false
        for f in p.fields {
            // Behind a buffer there is its count.
            if isCount { isCount = false; continue }
            isCount = f.stride > 0
            for k in 0..<f.count {
                switch given[i] {
                case .buffer(let words):
                    let b = device.makeBuffer(length: max(16, words.count * 4))!
                    words.withUnsafeBytes { if $0.count > 0 { unsafe b.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) } }
                    put(UInt64(words.count * 4 / f.stride), 4, at: f.offset + 8)
                    buffers.append(b)
                    put(b.gpuAddress, 8, at: f.offset)
                case .value(let words): for (j, w) in words.enumerated() { put(UInt64(w), 4, at: f.offset + 4 * j) }
                case .handle(let id, let all): others += all; put(id._impl, 8, at: f.offset + 8 * k)
                case .texture(let t): textures.append(t); put(t.gpuResourceID._impl, 8, at: f.offset + 8 * k)
                }
                i += 1
            }
        }
        return (bytes, buffers, textures, others)
    }

    /// What is in each buffer afterwards. `instead` is another program that gets the same arguments.
    @discardableResult func run(_ s: Shader, threads: MTLSize, group: MTLSize? = nil, report: (any MTLBuffer)? = nil, instead: (any MTLFunction)? = nil, _ given: [Argument]) throws -> [[UInt32]] {
        if let instead { return try run(s, on: device.makeComputePipelineState(function: instead), threads: threads, group: group, report: report, given) }
        let (pipeline, called) = try pipeline(s)
        return try run(s, on: pipeline, threads: threads, group: group, report: report, called: called, given)
    }
    /// A pipeline, and where the functions are that the GPU calls on the way of its rays.
    func pipeline(_ s: Shader) throws -> (any MTLComputePipelineState, (any MTLBuffer)?) {
        Self.keep(s.program)
        let parts = s.program.split(), d = MTLComputePipelineDescriptor(), bytes = AIR.library(parts)
        let library = try device.makeLibrary(data: bytes.withUnsafeBytes { unsafe DispatchData(bytes: $0) }), all = try parts.map { try #require(library.makeFunction(name: $0.name)) }
        d.computeFunction = all[0]
        if all.count > 1 { let l = MTLLinkedFunctions(); l.functions = Array(all.dropFirst()); d.linkedFunctions = l }
        let state = try device.makeComputePipelineState(descriptor: d, options: []).0
        if all.count == 1 { return (state, nil) }
        var numbers = [UInt64](repeating: 0, count: Meeting.mostPlaces)
        for (p, f) in zip(parts, all).dropFirst() { numbers[try #require(p.meeting).place] = try #require(state.functionHandle(function: f)).gpuResourceID._impl }
        return (state, numbers.withUnsafeBytes { unsafe device.makeBuffer(bytes: $0.baseAddress!, length: $0.count) })
    }
    @discardableResult func run(_ s: Shader, on pipeline: any MTLComputePipelineState, threads: MTLSize, group: MTLSize? = nil, report: (any MTLBuffer)? = nil, called: (any MTLBuffer)? = nil, _ given: [Argument]) throws -> [[UInt32]] {
        let (bytes, buffers, textures, others) = arguments(s.program, given)
        let commands = queue.makeCommandBuffer()!, encoder = commands.makeComputeCommandEncoder()!
        if let report { encoder.setBuffer(report, offset: 0, index: 1) }
        if let called { encoder.setBuffer(called, offset: 0, index: 2) }
        encoder.setComputePipelineState(pipeline)
        if !bytes.isEmpty { unsafe encoder.setBytes(bytes, length: bytes.count, index: 0) }
        for b in buffers { encoder.useResource(b, usage: [.read, .write]) }
        for o in others { encoder.useResource(o, usage: .read) }
        for t in textures { encoder.useResource(t, usage: t.usage.contains(.shaderWrite) ? [.read, .write] : .read) }
        encoder.dispatchThreads(threads, threadsPerThreadgroup: group ?? MTLSize(width: min(threads.width, 64), height: 1, depth: 1))
        encoder.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        try #require(commands.error == nil)
        return buffers.enumerated().map { i, b in unsafe Array(UnsafeRawBufferPointer(start: b.contents(), count: b.length).bindMemory(to: UInt32.self)) }
    }
    func run(_ s: Shader, threads: Int, group: Int? = nil, _ given: [Argument]) throws -> [[UInt32]] {
        try run(s, threads: MTLSize(width: threads, height: 1, depth: 1), group: group.map { MTLSize(width: $0, height: 1, depth: 1) }, given)
    }
    func texture(_ format: MTLPixelFormat, _ width: Int, _ height: Int, _ usage: MTLTextureUsage, _ pixels: [UInt8]? = nil) -> any MTLTexture {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: width, height: height, mipmapped: false)
        d.usage = usage; d.storageMode = .shared
        let t = device.makeTexture(descriptor: d)!
        if let pixels { unsafe t.replace(region: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0, withBytes: pixels, bytesPerRow: pixels.count / height) }
        return t
    }
    func pixels(_ t: any MTLTexture, size: Int) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: t.width * t.height * size)
        unsafe t.getBytes(&out, bytesPerRow: t.width * size, from: MTLRegionMake2D(0, 0, t.width, t.height), mipmapLevel: 0)
        return out
    }
}
extension [UInt32] { var floats: [Float] { map { Float(bitPattern: $0) } } }
