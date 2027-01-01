import Metal
import ShaderIR
import ShaderShapes
import Shaders
import Testing

private struct Corner: Varyings { var at = float2(); mutating func visit(_ v: inout VaryingVisitor) { v.smooth(&at) } }
private struct Tint: Varyings { var color = half4(), number = uint(); mutating func visit(_ v: inout VaryingVisitor) { v.flat(&color); v.flat(&number) } }
private struct Order: BitwiseCopyable { var left: Float, size: SIMD2<Float>, tint: SIMD4<Float16> }

@Suite struct MeshTests {
    /// An object shader asks for two groups, each of which makes a square of two triangles with colours of their own.
    @Test func squares() throws {
        let m = Machine.shared
        let object = Shader.object("ask", group: 2) { o in
            let orders = o.payload(of: Order.self, count: 2), i = o.indexInGroup
            orders[i].left = float(i) - 1; orders[i].size = float2(1, 2); orders[i].tint = half4(0, 0, select(i == 0, 0, 1), 0)
            If(i == 0) { o.setMeshGroups(uint3(2, 1, 1)) }
        }
        let mesh = Shader.mesh("square", group: 6, corners: 4, triangles: 2, of: Corner.self, Tint.self) { g, out in
            let order = g.payload(of: Order.self, count: 2)[g.group.x], i = g.indexInGroup
            If(i < 4) {
                let at = float2(float(i & 1), float(i >> 1))
                out.setCorner(i, at: float4(at * order.size + float2(order.left, -1), 0, 1), Corner(at: at))
            }
            If(i < 6) { out.setIndex(i, select(i < 3, i, 6 - i)) }
            If(i < 2) { out.setTriangle(i, Tint(color: order.tint + half4(half(i), 0, 0, 1), number: i)) }
            If(i == 0) { out.setTriangleCount(2) }
        }
        let pixel = Shader.fragment("tinted", of: Corner.self, Tint.self) { f, c, t in t.color + half4(0, half(c.at.x), 0, 0) * half(t.number + 1) / 2 }
        let d = MTLMeshRenderPipelineDescriptor()
        d.objectFunction = try m.function(object); d.meshFunction = try m.function(mesh); d.fragmentFunction = try m.function(pixel); d.colorAttachments[0].pixelFormat = .rgba8Unorm
        d.maxTotalThreadsPerObjectThreadgroup = 2; d.maxTotalThreadsPerMeshThreadgroup = 6; d.payloadMemoryLength = object.program.payloadBytes
        let (pipeline, _) = try m.device.makeRenderPipelineState(descriptor: d, options: []), target = m.texture(.rgba8Unorm, 8, 8, [.renderTarget, .shaderRead]), pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = target; pass.colorAttachments[0].loadAction = .clear; pass.colorAttachments[0].storeAction = .store
        let commands = m.queue.makeCommandBuffer()!, encoder = commands.makeRenderCommandEncoder(descriptor: pass)!
        encoder.setRenderPipelineState(pipeline)
        encoder.drawMeshThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerObjectThreadgroup: MTLSize(width: 2, height: 1, depth: 1), threadsPerMeshThreadgroup: MTLSize(width: 6, height: 1, depth: 1))
        encoder.endEncoding(); commands.commit(); commands.waitUntilCompleted()
        try #require(commands.error == nil)
        let p = m.pixels(target, size: 4)
        func at(_ x: Int, _ y: Int) -> [UInt8] { Array(p[(y * 8 + x) * 4..<(y * 8 + x) * 4 + 4]) }
        // Below the diagonal it is the first triangle, above it the second one, which is red. The right square is blue.
        #expect(at(0, 7) == [0, 16, 0, 255] && at(3, 0) == [255, 223, 0, 255] && at(4, 7) == [0, 16, 255, 255] && at(7, 0) == [255, 223, 255, 255])
    }

    /// Two patches beside each other and one that isn't there. Their common side bends, and they are cut differently, but each pixel belongs to one of them and only to one.
    @Test(arguments: [(3, 17, 5), (40, 9, 64), (1, 1, 2)] as [(Float, Float, Float)]) func patches(_ left: Float, _ right: Float, _ common: Float) throws {
        let p = Patches("bends", of: Corner.self) { o, i in
            let all: Reads<SIMD4<Float>> = [[4, 7, common, 2], [common, 30, 3, 1], [0, 0, 0, 0]], inside: Reads<Float> = [left, right, 0]
            return Fineness(sides: all[i], inside: inside[i])
        } point: { m, i, at in
            let x = (at.x + float(i)) * 0.5, bend = sin(at.y * 9) * 0.02 * sinpi(x)
            return (float4((x + bend) * 2 - 1, at.y * 2 - 1, 0, 1), Corner(at: at))
        }
        let m = Machine.shared, pixel = Shader.fragment("one", of: Corner.self) { f, c in float4(1, 0, 0, 0) }
        let d = MTLMeshRenderPipelineDescriptor(), a = d.colorAttachments[0]!
        d.objectFunction = try m.function(p.object); d.meshFunction = try m.function(p.mesh); d.fragmentFunction = try m.function(pixel); d.payloadMemoryLength = p.object.program.payloadBytes
        a.pixelFormat = .rgba32Float; a.isBlendingEnabled = true; a.sourceRGBBlendFactor = .one; a.destinationRGBBlendFactor = .one
        let (pipeline, _) = try m.device.makeRenderPipelineState(descriptor: d, options: []), target = m.texture(.rgba32Float, 64, 64, [.renderTarget, .shaderRead]), pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = target; pass.colorAttachments[0].loadAction = .clear; pass.colorAttachments[0].storeAction = .store; pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        let commands = m.queue.makeCommandBuffer()!, encoder = commands.makeRenderCommandEncoder(descriptor: pass)!
        encoder.setRenderPipelineState(pipeline)
        encoder.drawMeshThreads(MTLSize(width: 3, height: 1, depth: 1), threadsPerObjectThreadgroup: MTLSize(width: 1, height: 1, depth: 1), threadsPerMeshThreadgroup: MTLSize(width: 81, height: 1, depth: 1))
        encoder.endEncoding(); commands.commit(); commands.waitUntilCompleted()
        try #require(commands.error == nil)
        let times = m.pixels(target, size: 16).withUnsafeBytes { unsafe $0.bindMemory(to: SIMD4<Float>.self).map(\.x) }
        #expect(times.allSatisfy { $0 == 1 }, "\(times.count { $0 == 0 }) pixels are empty and \(times.count { $0 > 1 }) are drawn twice")
    }

    /// Colours for two textures at once, and a depth that the shader decides.
    @Test func severalTargets() throws {
        let m = Machine.shared, d = MTLRenderPipelineDescriptor()
        let corner = Shader.vertex("corner") { v in float4(float2(float(v.vertex & 1), float(v.vertex >> 1)) * 2 - 1, 0.5, 1) }
        let both = Shader.fragment("both") { f in Targets(half2(1, 0.5), uint(7), depth: f.position.x / 8) }
        d.vertexFunction = try m.function(corner); d.fragmentFunction = try m.function(both)
        d.colorAttachments[0].pixelFormat = .rgba8Unorm; d.colorAttachments[1].pixelFormat = .r32Uint; d.depthAttachmentPixelFormat = .depth32Float
        let pipeline = try m.device.makeRenderPipelineState(descriptor: d), pass = MTLRenderPassDescriptor()
        let a = m.texture(.rgba8Unorm, 8, 2, .renderTarget), b = m.texture(.r32Uint, 8, 2, .renderTarget), depth = m.texture(.depth32Float, 8, 2, .renderTarget)
        for (i, t) in [a, b].enumerated() { pass.colorAttachments[i].texture = t; pass.colorAttachments[i].loadAction = .clear; pass.colorAttachments[i].storeAction = .store }
        pass.depthAttachment.texture = depth; pass.depthAttachment.loadAction = .clear; pass.depthAttachment.clearDepth = 0.5
        let s = MTLDepthStencilDescriptor()
        s.depthCompareFunction = .less
        let commands = m.queue.makeCommandBuffer()!, encoder = commands.makeRenderCommandEncoder(descriptor: pass)!
        encoder.setRenderPipelineState(pipeline); encoder.setDepthStencilState(m.device.makeDepthStencilState(descriptor: s))
        encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
        encoder.endEncoding(); commands.commit(); commands.waitUntilCompleted()
        try #require(commands.error == nil)
        let (x, y) = (m.pixels(a, size: 4), m.pixels(b, size: 4))
        for i in 0..<8 { #expect(Array(x[i * 4..<i * 4 + 4]) == (i < 4 ? [255, 128, 0, 255] : [0, 0, 0, 255]) && y[i * 4] == (i < 4 ? 7 : 0)) }
    }

    @Test func layersCubesAndVolumes() throws {
        let m = Machine.shared
        func make(_ type: MTLTextureType, depth: Int = 1, layers: Int = 1, _ usage: MTLTextureUsage = .shaderRead) -> any MTLTexture {
            let d = MTLTextureDescriptor()
            d.textureType = type; d.pixelFormat = .r32Float; d.width = 2; d.height = 2; d.depth = depth; d.arrayLength = layers; d.usage = usage; d.storageMode = .shared
            return m.device.makeTexture(descriptor: d)!
        }
        func fill(_ t: any MTLTexture, slices: Int, _ start: Float) {
            for s in 0..<slices { let v = (0..<4).map { start + Float(s * 4 + $0) }; unsafe t.replace(region: MTLRegionMake2D(0, 0, 2, 2), mipmapLevel: 0, slice: s, withBytes: v, bytesPerRow: 8, bytesPerImage: 16) }
        }
        let layers = make(.type2DArray, layers: 3), cube = make(.typeCube), volume = make(.type3D, depth: 2), paper = make(.type2DArray, layers: 2, [.shaderWrite, .shaderRead]), room = make(.type3D, depth: 2, [.shaderWrite, .shaderRead])
        fill(layers, slices: 3, 0); fill(cube, slices: 6, 100)
        for z in 0..<2 { let v = (0..<4).map { Float(200 + z * 4 + $0) }; unsafe volume.replace(region: MTLRegionMake3D(0, 0, z, 2, 2, 1), mipmapLevel: 0, slice: 0, withBytes: v, bytesPerRow: 8, bytesPerImage: 16) }
        let s = Shader.kernel("shapes") { p in
            let l = p.next(Layers<Texture<Float>>.self), c = p.next(TextureCube<Float>.self), v = p.next(TextureVolume<Float>.self), q = p.next(Layers<Canvas<Float>>.self), r = p.next(CanvasVolume<Float>.self), out = p.shares(float.self)
            let near = Sampler(.nearest)
            out[0] = l[2].read(uint2(1, 0)).x
            out[1] = l[1].sample(float2(0.9, 0.9), near).x
            out[2] = c.sample(float3(0, 0, 1), near).x - c.read(uint2(1, 1), side: 4).x
            out[3] = v.read(uint3(0, 1, 1)).x
            out[4] = v.sample(float3(0.9, 0.1, 0.1), near).x
            out[5] = float(l.count * 100 + v.size.z * 10 + c.size.x)
            q[1].write(float4(5), at: uint2(1, 1)); r.write(float4(6), at: uint3(0, 0, 1))
        }
        let out = try m.run(s, threads: 1, [.texture(layers), .texture(cube), .texture(volume), .texture(paper), .texture(room), floats([Float](repeating: 0, count: 6))])[0].floats
        #expect(Array(out.prefix(6)) == [9, 7, 0, 206, 201, 322])
        var back = [Float](repeating: 0, count: 4)
        unsafe paper.getBytes(&back, bytesPerRow: 8, bytesPerImage: 16, from: MTLRegionMake2D(0, 0, 2, 2), mipmapLevel: 0, slice: 1)
        #expect(back[3] == 5)
        unsafe room.getBytes(&back, bytesPerRow: 8, bytesPerImage: 16, from: MTLRegionMake3D(0, 0, 1, 2, 2, 1), mipmapLevel: 0, slice: 0)
        #expect(back[0] == 6)
    }
}
