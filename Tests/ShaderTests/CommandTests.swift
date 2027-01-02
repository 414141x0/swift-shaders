// What a shader brings along, what it writes down for the GPU and for the host, and textures that are only there in parts.
import AIR
import Metal
import ShaderCommands
import ShaderIR
import Shaders
import Synchronization
import Testing

@Suite struct CommandTests {
    let m = Machine.shared

    @Test func tables() throws {
        let s = Shader.kernel("tables") { p in
            let one: Reads<Float> = [0.5, 1.5, 2.5, 3.5], three: Reads<SIMD3<Float>> = [[1, 2, 3], [4, 5, 6]], small: Reads<UInt16> = [7, 8, 9], flags: Reads<Bool> = [true, false, true], again: Reads<Float> = [0.5, 1.5, 2.5, 3.5]
            let out = p.writes(float4.self), i = p.index
            out[p.own] = float4(one[i] + again[i], three[i].z, float(small[i]), If(flags[i]) { 1 } else: { 0 })
        }
        #expect(s.program.tables.count == 4)
        let out = try m.run(s, threads: 5, [floats([Float](repeating: 0, count: 20))])[0].floats
        #expect(out == [1, 3, 7, 1, 3, 6, 8, 0, 5, 6, 9, 1, 7, 6, 9, 1, 7, 6, 9, 1])
    }

    /// Kernels that a kernel starts, each with arguments of its own, and some that it leaves out.
    @Test func dispatches() throws {
        struct Given { var address: UInt64, count: UInt32, number: UInt32, pad: SIMD2<UInt64> = .zero }
        let adds = Shader.kernel("adds") { p in let to = p.writes(uint.self), n = p.value(uint.self); to[p.own] = to[p.own] + n + p.index }
        let writes = Shader.kernel("writes") { p in
            let list = p.next(DispatchList.self), kernel = p.next(KernelPipeline.self), given = p.reads(of: Given.self), i = p.index, c = list[i]
            If(i % 2 == 0) { c.use(kernel); c.give(given.from(i)); c.threads(uint3(8 + i, 1, 1), group: uint3(4, 1, 1)) } else: { c.leave() }
        }
        let d = MTLComputePipelineDescriptor()
        d.computeFunction = try m.function(adds); d.supportIndirectCommandBuffers = true
        let kernel = unsafe try m.device.makeComputePipelineState(descriptor: d, options: [], reflection: nil)
        let l = MTLIndirectCommandBufferDescriptor()
        l.commandTypes = [.concurrentDispatchThreads]; l.inheritBuffers = false; l.inheritPipelineState = false; l.maxKernelBufferBindCount = 1
        let list = m.device.makeIndirectCommandBuffer(descriptor: l, maxCommandCount: 4, options: [])!
        let buffers = (0..<4).map { _ in let b = m.device.makeBuffer(length: 64)!; unsafe b.contents().initializeMemory(as: UInt8.self, repeating: 0, count: 64); return b }
        #expect(adds.program.hostBytes == 16)
        let given = buffers.enumerated().flatMap { i, b -> [UInt32] in [UInt32(truncatingIfNeeded: b.gpuAddress), UInt32(b.gpuAddress >> 32), 16, UInt32(i * 100), 0, 0, 0, 0] }
        let (bytes, mine, _, _) = m.arguments(writes.program, [.handle(list.gpuResourceID, []), .handle(kernel.gpuResourceID, []), .buffer(given)])
        let commands = m.queue.makeCommandBuffer()!, first = commands.makeComputeCommandEncoder()!
        first.setComputePipelineState(try m.device.makeComputePipelineState(function: m.function(writes)))
        unsafe first.setBytes(bytes, length: bytes.count, index: 0); first.useResource(mine[0], usage: .read); first.useResource(list, usage: .write)
        first.dispatchThreads(MTLSize(width: 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 4, height: 1, depth: 1)); first.endEncoding()
        let second = commands.makeComputeCommandEncoder()!
        for b in buffers + mine { second.useResource(b, usage: [.read, .write]) }
        second.executeCommandsInBuffer(list, range: 0..<4); second.endEncoding(); commands.commit(); commands.waitUntilCompleted()
        try #require(commands.error == nil)
        let found = buffers.map { b in unsafe Array(UnsafeRawBufferPointer(start: b.contents(), count: 64).bindMemory(to: UInt32.self)) }
        for (i, b) in found.enumerated() { #expect(b == (0..<16).map { i % 2 == 0 && $0 < 8 + i ? UInt32(i * 100 + $0) : 0 }) }
    }

    /// Draws that a kernel writes.
    @Test func draws() throws {
        let corner = Shader.vertex("corner") { v in
            let places = v.reads(float2.self)
            return float4(places[v.vertex] + float2(float(v.instance), 0), 0, 1)
        }
        let pixel = Shader.fragment("pixel") { f in let all = f.reads(float4.self); return all[0 as uint] * 0.5 + 0.25 }
        let writes = Shader.kernel("draws") { p in
            let list = p.next(DrawList.self), look = p.next(DrawPipeline.self), given = p.reads(of: SIMD4<UInt64>.self), numbers = p.reads(uint.self), draw = list[p.index]
            If(p.index == 1) { draw.leave() } else: {
                draw.use(look); draw.give(given.from(0), to: .corners); draw.give(given.from(1), to: .pixels)
                If(p.index == 0) { draw.corners(3) } else: { draw.corners(3, by: numbers, instances: 2, firstCorner: 1, firstInstance: 1) }
            }
        }
        let d = MTLRenderPipelineDescriptor()
        d.vertexFunction = try m.function(corner); d.fragmentFunction = try m.function(pixel); d.colorAttachments[0].pixelFormat = .rgba32Float; d.supportIndirectCommandBuffers = true
        let look = try m.device.makeRenderPipelineState(descriptor: d), l = MTLIndirectCommandBufferDescriptor()
        l.commandTypes = [.draw, .drawIndexed]; l.inheritBuffers = false; l.inheritPipelineState = false; l.maxVertexBufferBindCount = 1; l.maxFragmentBufferBindCount = 1
        let list = m.device.makeIndirectCommandBuffer(descriptor: l, maxCommandCount: 3, options: [])!
        func buffer(_ x: [Float]) -> any MTLBuffer { x.withUnsafeBytes { unsafe m.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count)! } }
        // One quarter of the picture on the left above, and half of two on the right below.
        let places = buffer([-1, 0, 0, 0, -1, 1, -1, -1, 0, -1, -1, 0]), colour = buffer([1, 0.5, 0, 1])
        func address(_ b: any MTLBuffer, _ n: UInt32) -> [UInt32] { [UInt32(truncatingIfNeeded: b.gpuAddress), UInt32(b.gpuAddress >> 32), n, 0, 0, 0, 0, 0] }
        let (bytes, mine, _, _) = m.arguments(writes.program, [.handle(list.gpuResourceID, []), .handle(look.gpuResourceID, []), .buffer(address(places, 6) + address(colour, 1)), .buffer([2, 3, 4])])
        let picture = m.texture(.rgba32Float, 8, 8, [.renderTarget, .shaderRead]), pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = picture; pass.colorAttachments[0].loadAction = .clear; pass.colorAttachments[0].storeAction = .store; pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        let commands = m.queue.makeCommandBuffer()!, first = commands.makeComputeCommandEncoder()!
        first.setComputePipelineState(try m.device.makeComputePipelineState(function: m.function(writes)))
        unsafe first.setBytes(bytes, length: bytes.count, index: 0); for b in mine { first.useResource(b, usage: .read) }; first.useResource(list, usage: .write)
        first.dispatchThreads(MTLSize(width: 3, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 3, height: 1, depth: 1)); first.endEncoding()
        let second = commands.makeRenderCommandEncoder(descriptor: pass)!
        for b in mine + [places, colour] { second.useResource(b, usage: .read, stages: [.vertex, .fragment]) }
        second.executeCommandsInBuffer(list, range: 0..<3); second.endEncoding(); commands.commit(); commands.waitUntilCompleted()
        try #require(commands.error == nil)
        let all = m.pixels(picture, size: 16).withUnsafeBytes { unsafe Array($0.bindMemory(to: SIMD4<Float>.self)) }
        func at(_ x: Int, _ y: Int) -> SIMD4<Float> { all[y * 8 + x] }
        let want = SIMD4<Float>(0.75, 0.5, 0.25, 0.75)
        #expect(at(0, 2) == want); #expect(at(3, 0) == .zero); #expect(at(4, 7) == want); #expect(at(0, 7) == .zero); #expect(at(7, 4) == .zero)
        #expect(all.count { $0 == want } == 12); #expect(all.allSatisfy { $0 == want || $0 == .zero })
    }

    /// Lines for the host, with numbers of every kind.
    @Test func notes() throws {
        let s = Shader.kernel("speaks") { p in
            let x = p.reads(float.self), i = p.index
            If(i == 2) { note("100 % of \(x[i]) at \(i), \(half2(1, 2)), \(int(i) - 5), \(ulong(1) << 40), \(ushort3(1, 2, 3)), \(i == 2) and \(7)") }
        }
        #expect(s.program.texts == ["100 %% of %f at %u, %v2hlf, %d, %lu, %v3hlu, %u and 7"])
        let d = MTLLogStateDescriptor(), lines = Mutex<[String]>([])
        d.bufferSize = 4096; d.level = .debug
        let log = try m.device.makeLogState(descriptor: d), q = MTLCommandQueueDescriptor()
        log.addLogHandler { _, by, _, text in lines.withLock { $0.append((by ?? "") + ": " + text) } }
        q.logState = log
        var quiet = m
        quiet.queue = m.device.makeCommandQueue(descriptor: q)!
        _ = try quiet.run(s, threads: 4, [floats([1, 2, 3.5, 4])])
        #expect(lines.withLock { $0 } == ["speaks: 100 % of 3.500000 at 2, 1.000000,2.000000, -3, 1099511627776, 1,2,3, 1 and 7"])
    }

    /// A texture of which only one part is in memory.
    @Test func parts() throws {
        let t = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Float, width: 512, height: 512, mipmapped: false), h = MTLHeapDescriptor()
        t.usage = [.shaderRead, .shaderWrite]; t.storageMode = .private
        h.type = .sparse; h.storageMode = .private; h.size = m.device.sparseTileSizeInBytes * 16
        let heap = m.device.makeHeap(descriptor: h)!, texture = heap.makeTexture(descriptor: t)!, tile = m.device.sparseTileSize(with: .type2D, pixelFormat: .r32Float, sampleCount: 1)
        let c = m.queue.makeCommandBuffer()!, e = c.makeResourceStateCommandEncoder()!
        // It is optional on the Mac, and not on the phone.
        let update: ((any MTLTexture, MTLSparseTextureMappingMode, MTLRegion, Int, Int) -> Void)? = e.updateTextureMapping
        update?(texture, .map, MTLRegionMake2D(1, 0, 1, 1), 0, 0); e.endEncoding(); c.commit(); c.waitUntilCompleted()
        let threes = [Float](repeating: 3, count: tile.width * tile.height).withUnsafeBytes { unsafe m.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count)! }
        let c2 = m.queue.makeCommandBuffer()!, b = c2.makeBlitCommandEncoder()!
        b.copy(from: threes, sourceOffset: 0, sourceBytesPerRow: tile.width * 4, sourceBytesPerImage: threes.length, sourceSize: tile, to: texture, destinationSlice: 0, destinationLevel: 0, destinationOrigin: MTLOrigin(x: tile.width, y: 0, z: 0))
        b.endEncoding(); c2.commit(); c2.waitUntilCompleted()
        let s = Shader.kernel("looks") { p in
            let t = p.texture(of: Float.self), at = p.reads(float2.self), (v, isThere) = t.sampleIfThere(at[p.index]), out = p.writes(float2.self)
            out[p.own] = float2(v.x, If(isThere) { 1 } else: { 0 })
        }
        let w = Float(tile.width) / 512
        let out = try m.run(s, threads: 3, [.texture(texture), floats([w * 0.5, 0.01, w * 1.5, 0.01, w * 2.5, 0.01]), floats([0, 0, 0, 0, 0, 0])])[1].floats
        #expect(out == [0, 0, 3, 1, 0, 0])
    }
}
