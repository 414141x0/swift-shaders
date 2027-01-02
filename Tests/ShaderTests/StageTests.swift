import AIR
import Metal
import ShaderIR
import Shaders
import Testing

/// Some draws into the same textures, each with shaders of its own.
private struct Pass {
    struct Draw { var vertex: Shader, fragment: Shader?, type = MTLPrimitiveType.triangleStrip, count = 4, instances = 1, first = 0, firstInstance = 0, blends = false, depth: (any MTLDepthStencilState)? = nil, stencil: UInt32 = 0 }
    let m = Machine.shared, d = MTLRenderPassDescriptor(), formats: [MTLPixelFormat], samples: Int, size: Int
    let colors: [any MTLTexture], depth: (any MTLTexture)?
    /// The pictures at the end. Those with several samples in each pixel are kept as they are.
    init(_ formats: [MTLPixelFormat] = [.rgba32Float], size: Int = 8, samples: Int = 1, layers: Int = 1, depth hasDepth: Bool = false, tile: Int = 0) {
        self.formats = formats; self.samples = samples; self.size = size
        func make(_ f: MTLPixelFormat) -> any MTLTexture {
            let t = MTLTextureDescriptor()
            t.textureType = samples > 1 ? .type2DMultisample : layers > 1 ? .type2DArray : .type2D
            t.pixelFormat = f; t.width = size; t.height = size; t.sampleCount = samples; t.arrayLength = layers; t.usage = [.renderTarget, .shaderRead]; t.storageMode = samples > 1 || f == .depth32Float_stencil8 ? .private : .shared
            return Machine.shared.device.makeTexture(descriptor: t)!
        }
        colors = formats.map(make)
        let far = hasDepth ? make(.depth32Float_stencil8) : nil
        depth = far
        for (i, t) in colors.enumerated() { d.colorAttachments[i].texture = t; d.colorAttachments[i].loadAction = .clear; d.colorAttachments[i].storeAction = .store; d.colorAttachments[i].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0) }
        if let depth = far { d.depthAttachment.texture = depth; d.depthAttachment.loadAction = .clear; d.depthAttachment.clearDepth = 0.5; d.stencilAttachment.texture = depth; d.stencilAttachment.loadAction = .clear }
        if layers > 1 { d.renderTargetArrayLength = layers }
        if tile > 0 { d.tileWidth = 16; d.tileHeight = 16; d.imageblockSampleLength = tile }
    }
    func run(_ body: (any MTLRenderCommandEncoder) throws -> Void) throws {
        let commands = m.queue.makeCommandBuffer()!, encoder = commands.makeRenderCommandEncoder(descriptor: d)!
        do { try body(encoder) } catch { encoder.endEncoding(); throw error }
        encoder.endEncoding(); commands.commit(); commands.waitUntilCompleted()
        try #require(commands.error == nil)
    }
    func draw(_ draw: Draw, on e: any MTLRenderCommandEncoder) throws {
        let p = MTLRenderPipelineDescriptor()
        p.vertexFunction = try m.function(draw.vertex); p.fragmentFunction = try draw.fragment.map { try m.function($0) }; p.rasterSampleCount = samples
        if d.renderTargetArrayLength > 1 { p.inputPrimitiveTopology = draw.type == .point ? .point : draw.type == .line ? .line : .triangle }
        for (i, f) in formats.enumerated() { p.colorAttachments[i].pixelFormat = f }
        if draw.blends {
            p.colorAttachments[0].isBlendingEnabled = true
            p.colorAttachments[0].sourceRGBBlendFactor = .source1Color; p.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSource1Color
        }
        if depth != nil { p.depthAttachmentPixelFormat = .depth32Float_stencil8; p.stencilAttachmentPixelFormat = .depth32Float_stencil8 }
        e.setRenderPipelineState(try m.device.makeRenderPipelineState(descriptor: p))
        if let depth = draw.depth { e.setDepthStencilState(depth); e.setStencilReferenceValue(draw.stencil) }
        e.drawPrimitives(type: draw.type, vertexStart: draw.first, vertexCount: draw.count, instanceCount: draw.instances, baseInstance: draw.firstInstance)
    }
    func floats(_ t: any MTLTexture, layer: Int = 0) -> [SIMD4<Float>] {
        var all = [SIMD4<Float>](repeating: .zero, count: t.width * t.height)
        unsafe t.getBytes(&all, bytesPerRow: t.width * 16, bytesPerImage: t.width * t.height * 16, from: MTLRegionMake2D(0, 0, t.width, t.height), mipmapLevel: 0, slice: layer)
        return all
    }
}
private struct Place: Varyings { var at = float2(); mutating func visit(_ v: inout VaryingVisitor) { v.smooth(&at) } }
private struct Open: Varyings {
    var at = Between<float2>(), number = OfCorners<float>(), inside = float2(), each = float2()
    mutating func visit(_ v: inout VaryingVisitor) { v.open(&at); v.corners(&number); v.straight(&inside, at: .centroid); v.smooth(&each, at: .sample) }
}
private struct Cut: Varyings { var left = float(), low = float(); mutating func visit(_ v: inout VaryingVisitor) { v.clip(&left); v.clip(&low) } }
private struct Spread: Varyings {
    var layer = uint(), viewport = uint(), name = uint()
    mutating func visit(_ v: inout VaryingVisitor) { v.layer(&layer); v.viewport(&viewport); v.flat(&name) }
}
private struct Dot: Varyings { var size = float(), name = uint(); mutating func visit(_ v: inout VaryingVisitor) { v.pointSize(&size); v.flat(&name) } }
private struct Surface: Parts {
    var color = half4(), normal = half2(), depth = float()
    mutating func visit(_ v: inout PartVisitor) { v(&color); v(&normal); v(&depth) }
}
private struct Bead: Varyings { var size = float(); mutating func visit(_ v: inout VaryingVisitor) { v.pointSize(&size) } }
private struct Kept: Varyings { var hidden = bool(false), name = uint(), layer = uint(); mutating func visit(_ v: inout VaryingVisitor) { v.hidden(&hidden); v.number(&name); v.layer(&layer) } }

@Suite struct StageTests {
    private static func corner(_ v: VertexInputs) -> float2 { float2(float(v.vertex & 1), float(v.vertex >> 1)) }
    private static let everywhere = Shader.vertex("everywhere") { v in let at = corner(v); return (float4(at * 2 - 1, 0.25, 1), Place(at: at)) }

    @Test func blendsByASecondColour() throws {
        let p = Pass(), under = Shader.fragment("under") { _ in half4(1, 0.5, 0.25, 1) }, over = Shader.fragment("over") { _ in Targets(half4(0, 1, 1, 1)).blending(by: half4(0.25, 0.5, 1, 1)) }
        try p.run { e in try p.draw(.init(vertex: Self.everywhere, fragment: under), on: e); try p.draw(.init(vertex: Self.everywhere, fragment: over, blends: true), on: e) }
        #expect(p.floats(p.colors[0]).allSatisfy { $0.x == 0.75 && $0.y == 0.75 && $0.z == 1 })
    }
    @Test func depthAndStencil() throws {
        let p = Pass(depth: true), s = MTLDepthStencilDescriptor(), t = MTLDepthStencilDescriptor()
        s.depthCompareFunction = .less; s.isDepthWriteEnabled = true
        s.frontFaceStencil.depthStencilPassOperation = .replace; s.backFaceStencil = s.frontFaceStencil
        t.frontFaceStencil.stencilCompareFunction = .equal; t.backFaceStencil = t.frontFaceStencil
        // The left half is nearer than 0.5. Of the rest nothing is kept, not even the stencil.
        let writes = Shader.fragment("writes") { f in Targets().depth(f.position.z + f.position.x / 16, .farther).stencil(uint(f.position.y) % 3) }
        let shows = Shader.fragment("shows") { _ in float4(1) }
        try p.run { e in
            try p.draw(.init(vertex: Self.everywhere, fragment: writes, depth: p.m.device.makeDepthStencilState(descriptor: s)), on: e)
            try p.draw(.init(vertex: Self.everywhere, fragment: shows, depth: p.m.device.makeDepthStencilState(descriptor: t), stencil: 2), on: e)
        }
        for (i, x) in p.floats(p.colors[0]).enumerated() { #expect(x.x == (i / 8 % 3 == 2 && i % 8 < 4 ? 1 : 0), "\(i % 8), \(i / 8)") }
    }
    /// Several samples in each pixel: which ones are painted, a shader that runs for each of them, and a kernel that reads them.
    @Test func samples() throws {
        let p = Pass(samples: 4)
        let some = Shader.fragment("some") { f in Targets(float4(5, 0, 0, 1)).covering(select(f.position.x < 4, 0b0101, 0b1111)) }
        let each = Shader.fragment("each") { f in float4(0, float(f.sampleIndex) + 1, float(f.coverage), 1) }
        try p.run { e in try p.draw(.init(vertex: Self.everywhere, fragment: some), on: e) }
        let look = Shader.kernel("look") { k in
            let t = k.next(TextureSamples<Float>.self), out = k.writes(float4.self, each: 5), at = uint2(k.index % 8, k.index / 8)
            for i in 0..<4 { out[k.own, uint(i)] = t[at, sample: uint(i)] }
            out[k.own, 4] = float4(float2(t.size), float(t.samples), 0)
        }
        let a = try p.m.run(look, threads: 64, [.texture(p.colors[0]), floats([Float](repeating: -1, count: 64 * 20))])[0].floats
        for i in 0..<64 { #expect((0..<4).map { a[i * 20 + $0 * 4] } == (i % 8 < 4 ? [5, 0, 5, 0] : [5, 5, 5, 5])) }
        #expect(Array(a[16..<19]) == [8, 8, 4])
        try p.run { e in try p.draw(.init(vertex: Self.everywhere, fragment: each), on: e) }
        let b = try p.m.run(look, threads: 64, [.texture(p.colors[0]), floats([Float](repeating: -1, count: 64 * 20))])[0].floats
        for i in 0..<64 { #expect((0..<4).map { b[i * 20 + $0 * 4 + 1] } == [1, 2, 3, 4]); #expect((0..<4).map { b[i * 20 + $0 * 4 + 2] } == [1, 2, 4, 8] || i == 0 || (0..<4).allSatisfy { b[i * 20 + $0 * 4 + 2] > 0 }) }
    }
    /// What the corners say, asked for at other places than the middle.
    @Test func insideAPixel() throws {
        let corners = Shader.vertex("corners") { v in let at = Self.corner(v); return (float4(at * 2 - 1, 0, 1), Open(at: Between(at * 8), number: OfCorners(float(v.vertex) + 1), inside: at * 8, each: at * 8)) }
        for samples in [1, 4] {
            let p = Pass([.rgba32Float, .rgba32Float, .rgba32Float], samples: samples)
            let pixel = Shader.fragment("pixel", of: Open.self) { f, v in
                let middle = v.at.center, beside = v.at.beside([0.25, -0.25]) - middle, three = float3(v.number[0], v.number[1], v.number[2])
                let at = float2(f.position.x, 8 - f.position.y), a = float4(middle - at, beside), inside = v.at.centroid - v.inside
                let b = float4(dot(f.nearness, three), dot(three, float3(100, 10, 1)), inside), c = float4(v.at.sample(f.sampleIndex) - v.each, v.each - at)
                return Targets(a, b, c)
            }
            try p.run { e in try p.draw(.init(vertex: corners, fragment: pixel, type: .triangleStrip), on: e) }
            let look = Shader.kernel("look") { k in let t = k.next(TextureSamples<Float>.self), out = k.writes(float4.self); out[k.own] = t[uint2(k.index % 8, k.index / 8), sample: 1] }
            func all(_ i: Int) throws -> [SIMD4<Float>] {
                if samples == 1 { return p.floats(p.colors[i]) }
                let f = try p.m.run(look, threads: 64, [.texture(p.colors[i]), floats([Float](repeating: -1, count: 256))])[0].floats
                return (0..<64).map { SIMD4(f[$0 * 4], f[$0 * 4 + 1], f[$0 * 4 + 2], f[$0 * 4 + 3]) }
            }
            func near(_ a: SIMD4<Float>, _ b: SIMD4<Float>) -> Bool { let d = a - b; return (d * d).sum() < 1e-5 }
            let (a, b, c) = (try all(0), try all(1), try all(2))
            for i in 0..<64 {
                let x = Float(i % 8) + 0.5, y = 7.5 - Float(i / 8), want = 1 + x / 8 + y / 4
                #expect(near(a[i], [0, 0, 0.25, 0.25]), "\(samples), \(i): \(a[i])")
                #expect(near(c[i], [0, 0, c[i].z, c[i].w]) && (samples == 1) == (c[i].z == 0 && c[i].w == 0), "\(samples), \(i): \(c[i])")
                // From 1 at the left corner below to 2 at the right and 3 above, and 4 at the last one. GPUs before the Apple 10 family can't tell what the corners have.
                guard p.m.device.supportsFamily(.init(rawValue: 1010) ?? .apple9), want > 0 else { #expect(near(b[i], [b[i].x, b[i].y, 0, 0])); continue }
                #expect(near(b[i], [want, b[i].y, 0, 0]), "\(samples), \(i): \(b[i])")
                #expect([123, 231, 312, 243, 324, 432].contains(b[i].y), "\(b[i])")
            }
        }
    }
    @Test func cutOff() throws {
        let p = Pass(), s = Shader.vertex("cut") { v in let at = Self.corner(v); return (float4(at * 2 - 1, 0, 1), Cut(left: at.x - 0.5, low: 0.5 - at.y)) }
        try p.run { e in try p.draw(.init(vertex: s, fragment: Shader.fragment("white") { _ in float4(1) }), on: e) }
        for (i, x) in p.floats(p.colors[0]).enumerated() { #expect(x.x == (i % 8 >= 4 && i / 8 >= 4 ? 1 : 0)) }
    }
    /// One draw into several layers, each with a viewport of its own, and where the numbers begin.
    @Test func layersAndViewports() throws {
        let p = Pass(layers: 3)
        let s = Shader.vertex("spread") { v in
            let k = v.vertex - v.firstVertex, at = float2(float(k & 1), float(k >> 1)), i = v.instance - v.firstInstance
            return (float4(at * 2 - 1, 0, 1), Spread(layer: i, viewport: i % 2, name: v.firstVertex * 10 + v.firstInstance))
        }
        let pixel = Shader.fragment("names", of: Spread.self) { f, v in float4(float(v.name), float(f.layer), float(f.viewport), 1) }
        try p.run { e in
            e.setViewports([MTLViewport(originX: 0, originY: 0, width: 8, height: 8, znear: 0, zfar: 1), MTLViewport(originX: 0, originY: 0, width: 4, height: 8, znear: 0, zfar: 1)])
            try p.draw(.init(vertex: s, fragment: pixel, instances: 3, first: 5, firstInstance: 7), on: e)
        }
        for l in 0..<3 { for (i, x) in p.floats(p.colors[0], layer: l).enumerated() { #expect(x == (l == 1 && i % 8 >= 4 ? .zero : [57, Float(l), Float(l % 2), 1])) } }
    }
    @Test func points() throws {
        let p = Pass()
        let s = Shader.vertex("dots") { v in (float4(float(v.vertex) - 0.5, 0, 0, 1), Dot(size: 4, name: v.vertex + 1)) }
        let pixel = Shader.fragment("dot", of: Dot.self) { f, d in float4(f.placeInPoint, float(d.name), 1) }
        try p.run { e in try p.draw(.init(vertex: s, fragment: pixel, type: .point, count: 2), on: e) }
        for (i, x) in p.floats(p.colors[0]).enumerated() {
            let c = i % 8, r = i / 8, isIn = (2..<6).contains(r)
            #expect(x == (isIn ? [(Float(c % 4) + 0.5) / 4, (Float(r - 2) + 0.5) / 4, c < 4 ? 1 : 2, 1] : .zero), "\(c), \(r): \(x)")
        }
    }

    /// Surfaces are kept on the tile, a kernel lights them there, and a later shader finds both. Nothing of it is ever in memory.
    @Test func tiles() throws {
        let keeps = Shader.fragment("keeps", of: Place.self) { f, v in Targets(float4(0.5, 0, 0, 1)).keeping(Surface(color: half4(half(v.at.x), 0.5, 0.25, 1), normal: half2(1, 2), depth: f.position.y)) }
        let lights = Shader.kernel("lights", group: 256) { t in
            let all = TileMemory<Surface>(), colors = TileColor<float4>(), at = t.pixel
            var s = all[at]
            colors[at] = colors[at] + float4(float(s.color.x), float(s.normal.y), s.depth, float(t.pixelInPicture.x))
            s.normal = half2(half(at.x) + 7, s.normal.y * 3)
            all[at] = s
        }
        let finds = Shader.fragment("finds") { f in let s = f.kept(Surface.self); return f.painted(float4.self) + float4(float2(s.normal), float(s.color.z), 100) }
        #expect(keeps.program.tile == lights.program.tile && keeps.program.tile == finds.program.tile)
        let tile = try #require(lights.program.tile)
        // What is painted, 16 bytes, is on the tile as well.
        let p = Pass(size: 32, tile: tile.byteCount + 16), d = MTLTileRenderPipelineDescriptor()
        d.tileFunction = try p.m.function(lights); d.colorAttachments[0].pixelFormat = .rgba32Float; d.threadgroupSizeMatchesTileSize = true
        let kernel = unsafe try p.m.device.makeRenderPipelineState(tileDescriptor: d, options: [], reflection: nil)
        #expect(kernel.imageblockSampleLength == tile.byteCount + 16)
        try p.run { e in
            try p.draw(.init(vertex: Self.everywhere, fragment: keeps), on: e)
            e.setRenderPipelineState(kernel); e.dispatchThreadsPerTile(MTLSize(width: 16, height: 16, depth: 1))
            try p.draw(.init(vertex: Self.everywhere, fragment: finds), on: e)
        }
        for (i, c) in p.floats(p.colors[0]).enumerated() {
            let x = Float(i % 32), y = Float(i / 32), want = SIMD4<Float>(0.5 + (x + 0.5) / 32 + Float(i % 16) + 7, 2 + 6, y + 0.5 + 0.25, 1 + x + 100)
            #expect(abs((c - want).sum()) < 0.01, "\(x), \(y): \(c), not \(want)")
        }
    }

    /// Memory of a tile that a kernel fills and that the pixels read, and the samples that are left of a pixel.
    @Test func roomsOfTiles() throws {
        let finds = Shader.kernel("finds", group: 256) { t in
            let all = t.tileRoom(uint.self, count: 4), colors = TileColor<float4>(), i = t.indexInGroup
            If(i == 0) { all.atomic(1).store(0); all[2 as uint] = t.group.x + 10 * t.group.y }
            barrier()
            If(colors[t.pixel].x > 0.5) { all.atomic(1).add(1) }
        }
        let paints = Shader.fragment("paints", of: Place.self) { _, v in float4(step(v.at.x + v.at.y, 1), 0, 0, 1) }
        let reads = Shader.fragment("reads") { f in let all = f.tileRoom(uint.self, count: 4); return float4(float(all[1 as uint]), float(all[2 as uint]), 0, 1) }
        #expect(finds.program.tileRooms == [0: 16] && reads.program.tileRooms == [0: 16])
        let p = Pass(size: 32, tile: 16), d = MTLTileRenderPipelineDescriptor()
        p.d.threadgroupMemoryLength = 16
        d.tileFunction = try p.m.function(finds); d.colorAttachments[0].pixelFormat = .rgba32Float; d.threadgroupSizeMatchesTileSize = true
        let kernel = unsafe try p.m.device.makeRenderPipelineState(tileDescriptor: d, options: [], reflection: nil)
        try p.run { e in
            e.setThreadgroupMemoryLength(16, offset: 0, index: 0)
            try p.draw(.init(vertex: Self.everywhere, fragment: paints), on: e)
            e.setRenderPipelineState(kernel); e.dispatchThreadsPerTile(MTLSize(width: 16, height: 16, depth: 1))
            try p.draw(.init(vertex: Self.everywhere, fragment: reads), on: e)
        }
        let all = p.floats(p.colors[0]), counts = [all[0], all[16], all[16 * 32], all[16 * 32 + 16]]
        #expect(counts.map(\.y) == [0, 1, 10, 11])
        // Of the tiles, two are cut in half, one is full and one is empty.
        #expect(counts.map(\.x).sorted() == [0, 120, 120, 256] || counts.map(\.x).sorted() == [0, 136, 136, 256])
    }
    @Test func samplesThatAreLeft() throws {
        let p = Pass(samples: 4, depth: true), near = MTLDepthStencilDescriptor()
        near.depthCompareFunction = .less; near.isDepthWriteEnabled = true
        let state = p.m.device.makeDepthStencilState(descriptor: near)!
        let slope = Shader.vertex("slope") { v in let at = Self.corner(v); return float4(at.x * 2.1 - 1, at.y * 2 - 1.1, 0.1, 1) }, all = Shader.vertex("all") { v in let at = Self.corner(v); return float4(at * 2 - 1, 0.2, 1) }
        let black = Shader.fragment("black") { _ in float4(0, 0, 0, 1) }, count = Shader.fragment("count") { f in float4(float(f.coverageLeft), 1, 0, 1) }
        #expect(count.program.testsFirst)
        try p.run { e in
            try p.draw(.init(vertex: slope, fragment: black, type: .triangle, count: 3, depth: state), on: e)
            try p.draw(.init(vertex: all, fragment: count, depth: state), on: e)
        }
        // A sample that has the colour of the second draw says which samples it was for.
        let reads = Shader.kernel("samples") { k in
            let t = k.next(TextureSamples<Float>.self), out = k.writes(float2.self), at = uint2(k.index % 8, k.index / 8)
            @Local var mask = uint(0); @Local var said = float(0)
            for s in 0..<4 { let c = t[at, sample: uint(UInt32(s))]; If(c.y > 0) { mask |= uint(UInt32(1 << s)); said = c.x } }
            out[k.own] = float2(float(mask), said)
        }
        let out = try p.m.run(reads, threads: 64, [.texture(p.colors[0]), floats([Float](repeating: 0, count: 128))])[0].floats
        var partly = 0
        for i in 0..<64 { #expect(out[2 * i] == out[2 * i + 1]); if out[2 * i] > 0 && out[2 * i] < 15 { partly += 1 } }
        #expect(partly > 3)
    }

    /// Lines and points of a mesh shader, of which some are left out.
    /// The A14 mixes up which line or point is in which layer, and also with shaders in Metal's own language. It does well with triangles.
    @Test(arguments: Machine.isNewer ? [MeshKind.lines, .points, .triangles] : [.triangles]) func meshes(_ kind: MeshKind) throws {
        let p = Pass(layers: 2), n = UInt32(kind == .points ? 1 : kind == .lines ? 2 : 3)
        func make<C: Varyings>(_ c: C.Type, _ corner: @escaping @Sendable () -> C) -> Shader {
            .mesh("makes", group: 4, corners: 4 * Int(n), triangles: 4, made: kind, of: c, Kept.self) { g, out in
                let i = g.indexInGroup, y = (float(i) * 2 + 1) / 8 * 2 - 1
                for k in 0..<n {
                    let x: float = k == 0 ? -1 : k == 1 ? 1 : -1, h: float = k == 2 ? 2 : 0
                    out.setCorner(i * uint(n) + uint(k), at: float4(x, y + h / 8, 0, 1), corner()); out.setIndex(i * uint(n) + uint(k), i * uint(n) + uint(k))
                }
                out.setTriangle(i, Kept(hidden: i == 2, name: i + 10, layer: i % 2))
                If(i == 0) { out.setTriangleCount(4) }
            }
        }
        let mesh = kind == .points ? make(Bead.self) { Bead(size: 2) } : make(Nothing.self) { Nothing() }, pixel = Shader.fragment("numbers") { f in float4(float(f.triangle), float(f.layer), 0, 1) }
        let d = MTLMeshRenderPipelineDescriptor()
        d.meshFunction = try p.m.function(mesh); d.fragmentFunction = try p.m.function(pixel); d.colorAttachments[0].pixelFormat = .rgba32Float
        let (pipeline, _) = try p.m.device.makeRenderPipelineState(descriptor: d, options: [])
        try p.run { e in e.setRenderPipelineState(pipeline); e.drawMeshThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerObjectThreadgroup: MTLSize(width: 1, height: 1, depth: 1), threadsPerMeshThreadgroup: MTLSize(width: 4, height: 1, depth: 1)) }
        let found = (0..<2).map { l in Set(p.floats(p.colors[0], layer: l).filter { $0.w == 1 }.map { [$0.x, $0.y] }) }
        #expect(found == [[[10, 0]], [[11, 1], [13, 1]]])
    }

    private struct Question: Parts { var x = float(), of = Reads<Float>(), more = int2(); mutating func visit(_ v: inout PartVisitor) { v(&x); v(&of); v(&more) } }
    /// The GPU chooses among functions that the kernel doesn't know.
    @Test func chosenFunctions() throws {
        let m = Machine.shared
        let double = Shader.function("double", of: Question.self) { q in q.x * 2 + float(q.more.y) }, look = Shader.function("look", of: Question.self) { q in q.of[uint(q.x)] * 10 }
        let sum = Shader.function("sum", of: Question.self) { q in @Local var s: float = 0; For(0..<q.of.count) { s += q.of[$0] }; return s }
        let s = Shader.kernel("asks") { p in
            let all = p.next(Functions<Question, float>.self), x = p.reads(of: Float.self), out = p.writes(float.self), i = p.index
            out[p.own] = all[i % 5](Question(x: float(i), of: x, more: int2(1, -3))) + float(all.count) * 1000
        }
        let functions = try [double, look, sum].map { try m.function($0.shader) }, d = MTLComputePipelineDescriptor(), linked = MTLLinkedFunctions(), t = MTLVisibleFunctionTableDescriptor()
        linked.functions = functions; d.computeFunction = try m.function(s); d.linkedFunctions = linked; t.functionCount = 3
        let (pipeline, _) = try m.device.makeComputePipelineState(descriptor: d, options: []), table = pipeline.makeVisibleFunctionTable(descriptor: t)!
        for (i, f) in functions.enumerated() { table.setFunction(pipeline.functionHandle(function: f), index: i) }
        let out = try m.run(s, on: pipeline, threads: MTLSize(width: 10, height: 1, depth: 1), [.handle(table.gpuResourceID, [table]), floats([1, 2, 3, 4, 5]), floats([Float](repeating: 0, count: 10))])[1].floats
        // If there is no such function, it is the last one.
        #expect(out == [-3, 20, 15, 15, 15, 7, 50, 15, 15, 15].map { $0 + 3000 })
    }
    /// The same number of a shader can be a texture that the host wrote into its own struct.
    @Test func handlesInStructs() throws {
        struct Material: BitwiseCopyable { var scale: Float, paint: Stored<Texture<Float>>, sampler: Stored<Sampler> }
        let m = Machine.shared, a = m.texture(.r32Float, 1, 1, .shaderRead), b = m.texture(.r32Float, 1, 1, .shaderRead), d = MTLSamplerDescriptor()
        for (t, x) in [(a, Float(3)), (b, 4)] { unsafe t.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: [x], bytesPerRow: 4) }
        d.supportArgumentBuffers = true
        let sampler = m.device.makeSamplerState(descriptor: d)!, s = Shader.kernel("materials") { p in
            let all = p.reads(of: Material.self), out = p.writes(float.self), one = all[p.index]
            out[p.own] = one.paint.sample(float2(0.5), one.sampler).x * one.scale
        }
        var words: [UInt32] = []
        for (t, x) in [(a, Float(10)), (b, 100)] { for w in [UInt64(x.bitPattern), t.gpuResourceID._impl, sampler.gpuResourceID._impl] { words += [UInt32(truncatingIfNeeded: w), UInt32(w >> 32)] } }
        let pipeline = try m.device.makeComputePipelineState(function: m.function(s)), (bytes, buffers, _, _) = m.arguments(s.program, [.buffer(words), floats([0, 0])])
        let commands = m.queue.makeCommandBuffer()!, e = commands.makeComputeCommandEncoder()!
        e.setComputePipelineState(pipeline); unsafe e.setBytes(bytes, length: bytes.count, index: 0); e.useResources(buffers + [a, b], usage: [.read, .write])
        e.dispatchThreads(MTLSize(width: 2, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 2, height: 1, depth: 1)); e.endEncoding(); commands.commit(); commands.waitUntilCompleted()
        #expect(unsafe buffers[1].contents().load(as: SIMD2<Float>.self) == [30, 400])
    }
}
