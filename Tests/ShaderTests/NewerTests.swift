import AIR
import Metal
import ShaderIR
import Shaders
import Testing

private struct Kept: Parts {
    var colour = half4(), depth = float()
    mutating func visit(_ v: inout PartVisitor) { v(&colour); v(&depth) }
}

/// What came to Metal's language late, and what is seldom asked for.
@Suite struct NewerTests {
    let m = Machine.shared
    private func compare(_ s: Shader, _ source: String, grid: MTLSize, _ given: [Argument]) throws -> (ours: [[UInt32]], theirs: [[UInt32]]) {
        let options = MTLCompileOptions()
        options.languageVersion = .version4_1
        let theirs = try #require(m.device.makeLibrary(source: "#include <metal_stdlib>\nusing namespace metal;\n" + source, options: options).makeFunction(name: s.program.name))
        return (try m.run(s, threads: grid, given), try m.run(s, threads: grid, instead: theirs, given))
    }
    private func picture(_ type: MTLTextureType = .type2D, _ format: MTLPixelFormat = .rgba32Float) -> any MTLTexture {
        let d = MTLTextureDescriptor(), lanes = format == .rgba32Float ? 4 : 1
        d.textureType = type; d.pixelFormat = format; d.width = 8; d.height = type == .type1D ? 1 : 8; d.arrayLength = type == .type2DArray ? 2 : 1; d.usage = .shaderRead; d.storageMode = .shared
        let t = m.device.makeTexture(descriptor: d)!
        for layer in 0..<(type == .typeCube ? 6 : d.arrayLength) {
            let all = (0..<8 * d.height * lanes).map { Float(($0 * 37 + layer * 50) % 997) / 997 }
            all.withUnsafeBytes { unsafe t.replace(region: MTLRegionMake2D(0, 0, 8, d.height), mipmapLevel: 0, slice: layer, withBytes: $0.baseAddress!, bytesPerRow: type == .type1D ? 0 : 32 * lanes, bytesPerImage: 32 * d.height * lanes) }
        }
        return t
    }

    /// Two pixels at once, pixels beside others, and what is beyond the edge.
    @Test func pairsAndEdges() throws {
        let s = Shader.kernel("pairs") { p in
            let t = p.texture(of: Float.self), l = p.next(Layers<Texture<Float>>.self), c = p.next(TextureCube<Float>.self), d = p.next(TextureDepth.self), line = p.next(TextureLine<Float>.self), out = p.shares(float4.self)
            let at = p.position.xy, near = min(at, 6), (a, b) = t.pair(at), (e, f) = t.pair(at, .down), (g, h) = l[1].pair(at), (i, j) = c.pair(CubePixel(near, side: 3), .down), (k, n) = d.pair(at), (u, v) = line.pair(at.x), (x, y) = t.clamped.beside(-3, 2).pair(at)
            let all: [float4] = [a, b, e, f, g, h, i, j, float4(k, n, 0, 0), u, v, x, y, t.clamped.beside(5, -4)[at], t.beside(1, 1)[at], t.readIfThere(at).value, l[0].clamped.beside(4, 4).read(at), t.clamped[at + 5], d.clamped[at + 3] + float4()]
            for (k, x) in all.enumerated() { out[(at.y * 8 + at.x) * uint(all.count) + uint(k)] = x }
        }
        let (ours, theirs) = try compare(s, """
            struct A { texture2d<float> t; texture2d_array<float> l; texturecube<float> c; depth2d<float> d; texture1d<float> line; device float4* out; uint n; };
            #define PAIR(W, H, CALL) { auto p = CALL; all[k++] = float4(p.template value<0, 0>()); all[k++] = float4(p.template value<W - 1, H - 1>()); }
            kernel void pairs(constant A& a [[buffer(0)]], uint2 at [[thread_position_in_grid]]) {
                constexpr sampler s(coord::pixel, address::clamp_to_edge, filter::nearest);
                int2 i = int2(at); float4 all[20]; uint k = 0; auto t = a.t; auto l = a.l; auto c = a.c; auto d = a.d; auto line = a.line;
                PAIR(2, 1, (t.block_read<2, 1>(i))) PAIR(1, 2, (t.block_read<1, 2>(i))) PAIR(2, 1, (l.block_read<2, 1>(i, 1))) PAIR(1, 2, (c.block_read<1, 2>(min(i, 6), 3)))
                { auto p = d.block_read<2, 1>(i); all[k++] = float4(p.template value<0, 0>(), p.template value<1, 0>(), 0, 0); }
                PAIR(2, 1, (line.block_read<2, 1>(i.x))) PAIR(2, 1, (t.block_read<2, 1>(s, i, int2(-3, 2))))
                all[k++] = t.read(s, i, int2(5, -4)); all[k++] = t.read(at + 1); all[k++] = t.read(at); all[k++] = l.read(s, i, 0, int2(4, 4)); all[k++] = t.read(s, i + 5); all[k++] = d.read(s, i + 3);
                for (uint j = 0; j < 19; j++) a.out[(at.y * 8 + at.x) * 19 + j] = all[j];
            }
            """, grid: MTLSize(width: 8, height: 8, depth: 1), [.texture(picture()), .texture(picture(.type2DArray)), .texture(picture(.typeCube)), .texture(picture(.type2D, .depth32Float)), .texture(picture(.type1D)), floats([Float](repeating: -1, count: 64 * 19 * 4))])
        for i in ours[0].indices where ours[0][i] != theirs[0][i] { Issue.record("word \(i % 76) of pixel \(i / 76): \(Float(bitPattern: ours[0][i])), not \(Float(bitPattern: theirs[0][i]))"); break }
        for k in 0..<19 { #expect(Set((0..<64).map { ours[0][($0 * 19 + k) * 4] }).count > 1, "\(k)") }
    }

    /// Numbers that a `half` can't keep go to the nearest one, or to the one nearer to zero.
    @Test(.onNewerGPUs) func rounding() throws {
        func make() -> any MTLTexture { m.texture(.r16Float, 64, 1, [.shaderRead, .shaderWrite]) }
        let pictures = [make(), make()], numbers = (0..<64).map { (Float($0) - 31.3) * 1.000_37 }
        let s = Shader.kernel("rounds") { p in
            let x = p.reads(float.self), a = p.next(Canvas<Float>.self), b = p.next(Canvas<Float>.self), i = p.index
            a.rounding(.nearest)[uint2(i, 0)] = float4(x[i]); b.rounding(.towardZero)[uint2(i, 0)] = float4(x[i])
        }
        _ = try m.run(s, threads: 64, [floats(numbers)] + pictures.map { .texture($0) })
        let found = pictures.map { t in let b = m.pixels(t, size: 2); return (0..<64).map { Float16(bitPattern: UInt16(b[2 * $0]) | UInt16(b[2 * $0 + 1]) << 8) } }
        #expect(found[0] == numbers.map { Float16($0) })
        #expect(found[1] == numbers.map { x in let h = Float16(x); return Float(h).magnitude > x.magnitude ? (x < 0 ? h.nextUp : h.nextDown) : h })
        #expect(found[0] != found[1])
    }

    /// Numbers with an exponent in 8 and in 4 bits are those of Apple's compiler, whichever way they are rounded.
    @Test func smallFloats() throws {
        let special: [Float] = [0, -0.0, 0.25, 0.5, 0.75, 1, 1.25, 1.75, 2.5, 3.5, 5, 6, 7, 1e9, -1e9, 448, 449, 57344, 65000, 1e-5, 2e-3, .infinity, -.infinity, 0.0009765625]
        let scales: [Float] = [0.005, 0.6, 70]
        let numbers: [Float] = special + (0..<1000).map { (i: Int) -> Float in let x = Float(i * 7919 % 2003 - 1000); return x * scales[i % 3] }
        let s = Shader.kernel("small") { p in
            let given = p.reads(float4.self), out = p.writes(uint.self, each: 10), more = p.writes(float4.self, each: 5), x = given[p.index * 2], y = given[p.index * 2 + 1]
            let bits: [uint] = [pack(x, .e4m3x4), pack(x, .e5m2x4), pack(x, .e5m2x4, isLimited: true), pack(x, y, .e2m1x8), pack(half4(x), half4(y), .e2m1x8),
                                pack(x, .e4m3x4, .towardZero), pack(x, .e5m2x4, .up), pack(x, .e4m3x4, .down), pack(x, y, .e2m1x8, .nearestAway), pack(half4(x), .e4m3x4)]
            for (k, b) in bits.enumerated() { out[p.own, uint(k)] = b }
            let (a, b) = unpack(bits[3], .e2m1x8, as: float4.self)
            for (k, v) in [unpack(bits[0], .e4m3x4), unpack(bits[1], .e5m2x4), a, b, float4(unpack(bits[9], .e4m3x4, as: half4.self))].enumerated() { more[p.own, uint(k)] = v }
        }
        let (ours, theirs) = try compare(s, """
            struct A { const device float4* x; uint n; device uint* y; uint m; device float4* z; uint l; };
            typedef metal_fp8_e4m3_format E4; typedef metal_fp8_e5m2_format E5; typedef metal_fp4_e2m1_format E2; typedef packed_numeric_type<E4, 4> P4; typedef packed_numeric_type<E5, 4> P5; typedef packed_numeric_type<E2, 8> P2;
            #define BITS(X) as_type<uint>(uchar4(X.as_storage_type()))
            template <class T> vec<T, 8> eight(vec<T, 4> a, vec<T, 4> b) { vec<T, 8> v; for (int k = 0; k < 4; k++) { v[k] = a[k]; v[k + 4] = b[k]; } return v; }
            kernel void small(constant A& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
                float4 x = a.x[i * 2], y = a.x[i * 2 + 1]; device uint* o = a.y + i * 10; device float4* z = a.z + i * 5; auto v = eight(x, y); auto h = eight(half4(x), half4(y));
                o[0] = BITS(pack<E4>(x)); o[1] = BITS(pack<E5>(x)); o[2] = BITS((pack<E5, rounding_mode::to_nearest_even, saturation_mode::saturate>(x))); o[3] = BITS(pack<E2>(v)); o[4] = BITS(pack<E2>(h));
                o[5] = BITS((pack<E4, rounding_mode::toward_zero>(x))); o[6] = BITS((pack<E5, rounding_mode::toward_pos_inf>(x))); o[7] = BITS((pack<E4, rounding_mode::toward_neg_inf>(x)));
                o[8] = BITS((pack<E2, rounding_mode::to_nearest_away>(v))); o[9] = BITS(pack<E4>(half4(x)));
                auto two = unpack<float>(pack<E2>(v));
                z[0] = unpack<float>(pack<E4>(x)); z[1] = unpack<float>(pack<E5>(x)); z[2] = float4(two[0], two[1], two[2], two[3]); z[3] = float4(two[4], two[5], two[6], two[7]); z[4] = float4(unpack<half>(pack<E4>(half4(x))));
            }
            """, grid: MTLSize(width: numbers.count / 8, height: 1, depth: 1), [floats(numbers), .buffer([UInt32](repeating: 0, count: numbers.count / 8 * 10)), .buffer([UInt32](repeating: 0, count: numbers.count / 8 * 20))])
        #expect(ours[1] == theirs[1]); #expect(ours[2] == theirs[2])
        let back = ours[2].floats
        var tiny: Set<Float> = []
        for i in 0..<numbers.count / 8 { for k in 8..<16 { tiny.insert(back[i * 20 + k].magnitude) } }
        #expect(tiny == [0, 0.5, 1, 1.5, 2, 3, 4, 6])
    }

    /// Where things are in a picture that was drawn with fewer pixels at its edge is what the host says.
    @Test func ratesOfDrawing() throws {
        let layer = MTLRasterizationRateLayerDescriptor(sampleCount: MTLSize(width: 5, height: 3, depth: 0))
        for (i, x) in [0.3, 0.6, 1, 0.5, 0.2].enumerated() { layer.horizontal[i] = Float(x) }
        for (i, y) in [0.4, 1, 0.25].enumerated() { layer.vertical[i] = Float(y) }
        let map = try #require(m.device.makeRasterizationRateMap(descriptor: MTLRasterizationRateMapDescriptor(screenSize: MTLSize(width: 640, height: 480, depth: 0), layer: layer)))
        let size = map.parameterDataSizeAndAlign.size, data = try #require(m.device.makeBuffer(length: size, options: .storageModeShared))
        map.copyParameterData(buffer: data, offset: 0)
        let words = unsafe Array(UnsafeRawBufferPointer(start: data.contents(), count: size).bindMemory(to: UInt32.self))
        var places: [Float] = []
        for i in 0..<100 { places.append(Float(i * 37 % 640) + 0.5); places.append(Float(i * 53 % 480) + 0.25) }
        let s = Shader.kernel("rates") { p in
            let map = p.next(RateMap.self), x = p.reads(float2.self)[p.index], out = p.writes(float2.self, each: 3), drawn = map.asDrawn(x)
            out[p.own, 0] = drawn; out[p.own, 1] = map.inPicture(drawn); out[p.own, 2] = float2(map.asDrawn(uint2(x)))
        }
        let found = try m.run(s, threads: 100, [.buffer(words), floats(places), floats([Float](repeating: 0, count: 600))])[2].floats
        for i in 0..<100 {
            let want = map.physicalCoordinates(screenCoordinates: MTLCoordinate2D(x: places[2 * i], y: places[2 * i + 1]), layer: 0)
            #expect(abs(found[6 * i] - want.x) < 0.01 && abs(found[6 * i + 1] - want.y) < 0.01)
            #expect(abs(found[6 * i + 2] - places[2 * i]) < 0.02 && abs(found[6 * i + 3] - places[2 * i + 1]) < 0.02)
            #expect(abs(found[6 * i + 4] - want.x) < 1.5)
        }
    }

    /// ∞ stays what it is unless the shader says that there is none, and sums keep their order only where they have to.
    @Test func mathModes() throws {
        let s = Shader.kernel("modes") { p in
            let x = p.reads(float.self), y = p.writes(float.self, each: 5), (a, b) = (x[0], x[1])
            y[p.own, 0] = b / a; y[p.own, 1] = select(b / a > 1e30, 1, 2); y[p.own, 2] = (b / a) * 0; y[p.own, 3] = assumingFinite { (b + 1) * (b + 2) }; y[p.own, 4] = precisely { (b + x[2]) - x[2] }
        }
        let y = try m.run(s, threads: 1, [floats([0, 3, 1e8]), floats([0, 0, 0, 0, 0])])[1].floats
        #expect(y[0] == .infinity && y[1] == 1 && y[2].isNaN && y[3] == 20 && y[4] == 0)
        #expect(Set(s.program.instructions.map(\.math)) == [.relaxed, .finite, .precise])
        let other = Shader.kernel("modes") { p in let x = p.reads(float.self), y = p.writes(float.self); y[p.own] = x[0] + 1 }, strict = Shader.kernel("modes") { p in let x = p.reads(float.self), y = p.writes(float.self); y[p.own] = assumingFinite { x[0] + 1 } }
        #expect(!other.program.isSame(as: strict.program) && other.program.key != strict.program.key)
    }

    /// What all pixels of a tile keep goes into a texture at once.
    @Test func copiesOfTiles() throws {
        let keeps = Shader.fragment("keep") { f in Targets(float4(1)).keeping(Kept(colour: half4(half(f.position.x), half(f.position.y), 3, 4), depth: f.position.x * f.position.y)) }
        let takes = Shader.kernel("take", group: 256) { t in
            let colours = t.canvas(), depths = t.canvas(of: Float.self), pixels = TileMemory<Kept>()
            If(t.indexInGroup == 0) { colours.take(pixels, at: t.corner) { $0.colour }; depths.rounding(.nearest).take(pixels, at: t.corner) { $0.depth } }
        }
        let corner = Shader.vertex("all") { v in let x = float(v.vertex & 1), y = float(v.vertex >> 1); return float4(x * 4 - 1, y * 4 - 1, 0, 1) }
        let painted = m.texture(.rgba32Float, 32, 32, [.renderTarget]), colours = m.texture(.rgba16Float, 32, 32, [.shaderRead, .shaderWrite]), depths = m.texture(.r32Float, 32, 32, [.shaderRead, .shaderWrite])
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = painted; pass.colorAttachments[0].loadAction = .clear; pass.colorAttachments[0].storeAction = .store
        pass.tileWidth = 16; pass.tileHeight = 16; pass.imageblockSampleLength = try #require(takes.program.tile).byteCount + 16
        let d = MTLRenderPipelineDescriptor(), tile = MTLTileRenderPipelineDescriptor()
        d.vertexFunction = try m.function(corner); d.fragmentFunction = try m.function(keeps); d.colorAttachments[0].pixelFormat = .rgba32Float
        tile.tileFunction = try m.function(takes); tile.colorAttachments[0].pixelFormat = .rgba32Float; tile.threadgroupSizeMatchesTileSize = true
        let commands = m.queue.makeCommandBuffer()!, e = commands.makeRenderCommandEncoder(descriptor: pass)!
        e.setRenderPipelineState(try m.device.makeRenderPipelineState(descriptor: d)); e.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        e.setRenderPipelineState(unsafe try m.device.makeRenderPipelineState(tileDescriptor: tile, options: [], reflection: nil))
        let (bytes, _, textures, _) = m.arguments(takes.program, [.texture(colours), .texture(depths)])
        for t in textures { e.useResource(t, usage: [.read, .write], stages: .tile) }
        unsafe e.setTileBytes(bytes, length: bytes.count, index: 0)
        e.dispatchThreadsPerTile(MTLSize(width: 16, height: 16, depth: 1)); e.endEncoding(); commands.commit(); commands.waitUntilCompleted()
        try #require(commands.error == nil)
        let found = m.pixels(depths, size: 4).withUnsafeBytes { unsafe Array($0.bindMemory(to: Float.self)) }, some = m.pixels(colours, size: 8).withUnsafeBytes { unsafe Array($0.bindMemory(to: Float16.self)) }
        for i in 0..<1024 { let x = Float(i % 32) + 0.5, y = Float(i / 32) + 0.5; #expect(found[i] == x * y && some[4 * i] == Float16(x) && some[4 * i + 1] == Float16(y) && some[4 * i + 3] == 4) }
    }
}
