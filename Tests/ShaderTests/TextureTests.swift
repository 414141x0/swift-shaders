import AIR
import Metal
import ShaderIR
import Shaders
import Testing

@Suite("Textures") struct TextureTests {
    /// Pixels that other groups see while they run are read and written by other functions, and are the same.
    @Test func coherentPixels() throws {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Uint, width: 4, height: 2, mipmapped: false)
        d.usage = [.shaderRead, .shaderWrite]; d.storageMode = .shared
        let t = try #require(Machine.shared.device.makeTexture(descriptor: d))
        let s = Shader.kernel("shared") { p in
            let t = p.next(MutableTexture<UInt32>.self).coherent, i = p.index
            t[uint2(i, 0)] = uint4(i, 1, 2, 3)
            t.settle()
            t[uint2(i, 1)] = t[uint2(i, 0)] * 2
        }
        _ = try Machine.shared.run(s, threads: 4, [.texture(t)])
        let found = unsafe [UInt32](unsafeUninitializedCapacity: 32) { b, n in unsafe t.getBytes(b.baseAddress!, bytesPerRow: 64, from: MTLRegionMake2D(0, 0, 4, 2), mipmapLevel: 0); n = 32 }
        #expect(found == [0, 1, 2, 3, 1, 1, 2, 3, 2, 1, 2, 3, 3, 1, 2, 3, 0, 2, 4, 6, 2, 2, 4, 6, 4, 2, 4, 6, 6, 2, 4, 6])
    }
    let m = Machine.shared
    /// A texture whose numbers are all different, with three levels.
    private func texture(_ type: MTLTextureType, _ format: MTLPixelFormat = .rgba32Float) -> any MTLTexture {
        let d = MTLTextureDescriptor(), lanes = format == .rgba32Float ? 4 : 1, isLine = type == .type1D || type == .type1DArray, sides = type == .typeCube || type == .typeCubeArray ? 6 : 1
        d.textureType = type; d.pixelFormat = format; d.width = 4; d.height = isLine ? 1 : 4; d.depth = type == .type3D ? 4 : 1; d.arrayLength = type == .type2DArray || type == .type1DArray ? 3 : type == .typeCubeArray ? 2 : 1
        d.mipmapLevelCount = isLine ? 1 : 3; d.usage = .shaderRead; d.storageMode = .shared
        let t = m.device.makeTexture(descriptor: d)!
        for level in 0..<d.mipmapLevelCount {
            let n = 4 >> level, high = isLine ? 1 : n
            for layer in 0..<sides * d.arrayLength {
                let all = (0..<(n * high * (type == .type3D ? n : 1) * lanes)).map { i in Float((i * 37 + level * 11 + layer * 5) % 101) / 101 }, size = MTLSize(width: n, height: high, depth: type == .type3D ? n : 1)
                all.withUnsafeBytes { unsafe t.replace(region: MTLRegion(origin: MTLOrigin(), size: size), mipmapLevel: level, slice: layer, withBytes: $0.baseAddress!, bytesPerRow: isLine ? 0 : n * lanes * 4, bytesPerImage: isLine ? 0 : n * n * lanes * 4) }
            }
        }
        return t
    }
    /// All ways to look at all kinds of textures give what Apple's compiler makes of the same.
    @Test func looks() throws {
        let s = Shader.kernel("looks") { p in
            let t = p.texture(of: Float.self), l = p.next(Layers<Texture<Float>>.self), c = p.next(TextureCube<Float>.self), v = p.next(TextureVolume<Float>.self), d = p.next(TextureDepth.self), out = p.shares(float4.self)
            let at = float2(0.1, 0.17) + float2(p.position.xy) / 9, way = float3(at, 0.3) - 0.5, dx = float2(0.4, 0), dy = float2(0.1, 0.5), dx3 = float3(dx, 0), dy3 = float3(dy, 0.1)
            let s = Sampler(.linear, levels: .linear), less = Sampler(.linear, comparing: .less)
            let all: [float4] = [
                t.sample(at, s, level: 0.7), t.sample(at, s, dx: dx, dy: dy), t.gather(at, s), t.gather(at, s, lane: 2), t.read(uint2(1, 2)),
                l[2].sample(at, s, level: 0.7), l[1].sample(at, s, dx: dx, dy: dy), l[1].gather(at, s, lane: 3), l[2].read(uint2(1, 2)),
                c.sample(way, s, level: 0.7), c.sample(way, s, dx: dx3, dy: dy3), c.read(uint2(1, 2), side: 4),
                v.sample(float3(at, 0.3), s, level: 0.7), v.sample(float3(at, 0.3), s, dx: dx3, dy: dy3), v.read(uint3(1, 2, 3)),
                float4(d.sample(at, s, level: 0.7), d.compare(at, with: 0.5, less), 0, 0), d.gather(at, s), d.gather(at, comparing: 0.5, less),
            ]
            let i = (p.index + p.position.y * 8) * uint(all.count)
            for (k, x) in all.enumerated() { out[i + uint(k)] = x }
        }
        let reference = """
            #include <metal_stdlib>
            using namespace metal;
            struct A { texture2d<float> t; texture2d_array<float> l; texturecube<float> c; texture3d<float> v; depth2d<float> d; device float4* out; uint n; };
            kernel void looks(constant A& a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
                constexpr sampler s(filter::linear, mip_filter::linear), less(filter::linear, compare_func::less);
                float2 at = float2(0.1, 0.17) + float2(p) / 9, dx = float2(0.4, 0), dy = float2(0.1, 0.5); float3 way = float3(at, 0.3) - 0.5, dx3 = float3(dx, 0), dy3 = float3(dy, 0.1);
                float4 all[] = {
                    a.t.sample(s, at, level(0.7)), a.t.sample(s, at, gradient2d(dx, dy)), a.t.gather(s, at), a.t.gather(s, at, int2(0), component::z), a.t.read(uint2(1, 2)),
                    a.l.sample(s, at, 2, level(0.7)), a.l.sample(s, at, 1, gradient2d(dx, dy)), a.l.gather(s, at, 1, int2(0), component::w), a.l.read(uint2(1, 2), 2),
                    a.c.sample(s, way, level(0.7)), a.c.sample(s, way, gradientcube(dx3, dy3)), a.c.read(uint2(1, 2), 4),
                    a.v.sample(s, float3(at, 0.3), level(0.7)), a.v.sample(s, float3(at, 0.3), gradient3d(dx3, dy3)), a.v.read(uint3(1, 2, 3)),
                    float4(a.d.sample(s, at, level(0.7)), a.d.sample_compare(less, at, 0.5), 0, 0), a.d.gather(s, at), a.d.gather_compare(less, at, 0.5) };
                for (uint k = 0; k < 18; k++) a.out[(p.x + p.y * 8) * 18 + k] = all[k];
            }
            """
        let given: [Argument] = [.texture(texture(.type2D)), .texture(texture(.type2DArray)), .texture(texture(.typeCube)), .texture(texture(.type3D)), .texture(texture(.type2D, .depth32Float)),
                                 floats([Float](repeating: -1, count: 64 * 18 * 4))]
        let grid = MTLSize(width: 8, height: 8, depth: 1), options = MTLCompileOptions()
        // Steps on cubes were something else before version 4.
        options.languageVersion = .version4_0
        let theirs = try m.device.makeLibrary(source: reference, options: options).makeFunction(name: "looks")
        let a = try m.run(s, threads: grid, given)[0].floats, b = try m.run(s, threads: grid, instead: theirs, given)[0].floats
        #expect(zip(a, b).allSatisfy { Swift.abs($0 - $1) < 1e-5 })
        // They see something, and not the same everywhere.
        for k in 0..<18 { #expect(Set((0..<64).map { a[($0 * 18 + k) * 4] }).count > ([4, 8, 11, 14].contains(k) ? 0 : 1)) }
    }
    /// The same for the kinds that are put together of others, and for what is said about how to look.
    @Test func layersAndLines() throws {
        let s = Shader.kernel("kinds") { p in
            let l = p.next(TextureLine<Float>.self), ll = p.next(Layers<TextureLine<Float>>.self), cl = p.next(Layers<TextureCube<Float>>.self), dl = p.next(Layers<TextureDepth>.self), dc = p.next(TextureDepthCube.self), dcl = p.next(Layers<TextureDepthCube>.self)
            let t = p.texture(of: Float.self), v = p.next(TextureVolume<Float>.self), out = p.shares(float4.self)
            let at = float2(0.1, 0.17) + float2(p.position.xy) / 9, way = float3(at, 0.3) - 0.5, step = float3(0.4, 0.1, 0), layer = p.position.x
            let s = Sampler(.linear, levels: .linear), less = Sampler(.linear, comparing: .less)
            var all: [float4] = []
            all += [l.sample(at.x, s), l.sample(at.x, s, level: 0), l.read(2), ll[layer].sample(at.x, s), ll[2].read(3), ll[9].sample(at.x, s) + ll[9].read(1)]
            all += [cl[1].sample(way, s, level: 1.3), cl[layer].sample(way, s, dx: step, dy: step), cl[1].gather(way, s, lane: 1), cl[0].read(uint2(1, 2), side: 3, level: 0)]
            all += [float4(dl[2].sample(at, s, level: 0.5), dl[1].compare(at, with: 0.4, less), dl[1].read(uint2(1, 2)), dl[1].sample(at, s, dx: step.xy, dy: step.xy)), dl[1].gather(at, s), dl[1].gather(at, comparing: 0.5, less)]
            all += [float4(dc.sample(way, s, level: 0.5), dc.compare(way, with: 0.4, less), dc.read(uint2(1, 2), side: 2, level: 1), dc.sample(way, s, dx: step, dy: step)), dc.gather(way, s), dc.gather(way, comparing: 0.5, less)]
            all += [float4(dcl[1].sample(way, s, level: 0.5), dcl[1].compare(way, with: 0.4, less), dcl[1].read(uint2(1, 2), side: 2, level: 1), 0), dcl[1].gather(way, s), dcl[1].gather(way, comparing: 0.5, less)]
            // Beside the place, and never below a level.
            all += [t.beside(1, -2).sample(at, s, level: 0), t.beside(2, 1).gather(at, s, lane: 3), t.from(level: 1.5).sample(at, s, level: 0), t.from(level: 1).sample(at, s, dx: float2(), dy: float2()), v.beside(1, 0, -1).sample(way, s, level: 0)]
            // Every sampler.
            let kinds: [Sampler] = [Sampler(.linear, .repeat), Sampler(.nearest, .mirror), Sampler(.linear, .zero), Sampler(.linear, .zero).beyond(.white), Sampler(.linear).edges(.repeat, .mirror), Sampler(.linear, levels: .linear).levels(0.5...1),
                                    Sampler(.linear).taking(.least), Sampler(.linear).taking(.most), Sampler(.nearest).smaller(.linear), Sampler(.linear, levels: .nearest).sharp(4), Sampler(.linear, levels: .linear).shifted(by: 1)]
            for k in kinds { all.append(t.sample(at * 3 - 1, k, dx: float2(0.8, 0), dy: float2(0, 0.2))) }
            all.append(float4(float(l.size), float(ll.count), float(cl.count), float(dcl.count))); all.append(float4(float(t.levels), float(v.size(level: 1).z), float(dl[0].size(level: 2).y), float(t.isMissing)))
            let i = (p.index + p.position.y * 8) * uint(all.count)
            for (k, x) in all.enumerated() { out[i + uint(k)] = x }
        }
        let reference = """
            struct A { texture1d<float> l; texture1d_array<float> ll; texturecube_array<float> cl; depth2d_array<float> dl; depthcube<float> dc; depthcube_array<float> dcl; texture2d<float> t; texture3d<float> v; device float4* out; uint n; };
            kernel void kinds(constant A& a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
                constexpr sampler s(filter::linear, mip_filter::linear), less(filter::linear, compare_func::less);
                float2 at = float2(0.1, 0.17) + float2(p) / 9; float3 way = float3(at, 0.3) - 0.5, st = float3(0.4, 0.1, 0); uint r = p.x;
                float4 all[] = { a.l.sample(s, at.x), a.l.sample(s, at.x), a.l.read(2u), a.ll.sample(s, at.x, r), a.ll.read(3u, 2u), a.ll.sample(s, at.x, 2),
                    a.cl.sample(s, way, 1, level(1.3)), a.cl.sample(s, way, r, gradientcube(st, st)), a.cl.gather(s, way, 1, component::y), a.cl.read(uint2(1, 2), 3, 0, 0),
                    float4(a.dl.sample(s, at, 2, level(0.5)), a.dl.sample_compare(less, at, 1, 0.4), a.dl.read(uint2(1, 2), 1), a.dl.sample(s, at, 1, gradient2d(st.xy, st.xy))), a.dl.gather(s, at, 1), a.dl.gather_compare(less, at, 1, 0.5),
                    float4(a.dc.sample(s, way, level(0.5)), a.dc.sample_compare(less, way, 0.4), a.dc.read(uint2(1, 2), 2, 1), a.dc.sample(s, way, gradientcube(st, st))), a.dc.gather(s, way), a.dc.gather_compare(less, way, 0.5),
                    float4(a.dcl.sample(s, way, 1, level(0.5)), a.dcl.sample_compare(less, way, 1, 0.4), a.dcl.read(uint2(1, 2), 2, 1, 1), 0), a.dcl.gather(s, way, 1), a.dcl.gather_compare(less, way, 1, 0.5),
                    a.t.sample(s, at, level(0), int2(1, -2)), a.t.gather(s, at, int2(2, 1), component::w), a.t.sample(s, at, level(1.5)), a.t.sample(s, at, level(1)), a.v.sample(s, way, level(0), int3(1, 0, -1)),
                #define S(...) a.t.sample(sampler(__VA_ARGS__), at * 3 - 1, gradient2d(float2(0.8, 0), float2(0, 0.2)))
                    S(filter::linear, address::repeat), S(filter::nearest, address::mirrored_repeat), S(filter::linear, address::clamp_to_zero), S(filter::linear, address::clamp_to_border, border_color::opaque_white), S(filter::linear, s_address::repeat, t_address::mirrored_repeat), S(filter::linear, mip_filter::linear, lod_clamp(0.5, 1)),
                    S(filter::linear, reduction::minimum), S(filter::linear, reduction::maximum), S(mag_filter::nearest, min_filter::linear), S(filter::linear, mip_filter::nearest, max_anisotropy(4)), S(filter::linear, mip_filter::linear, bias(1)),
                    float4(a.l.get_width(), a.ll.get_array_size(), a.cl.get_array_size(), a.dcl.get_array_size()), float4(a.t.get_num_mip_levels(), a.v.get_depth(1), a.dl.get_height(2), 0) };
                for (uint k = 0; k < 37; k++) a.out[(p.x + p.y * 8) * 37 + k] = all[k];
            }
            """
        let given: [Argument] = [.texture(texture(.type1D)), .texture(texture(.type1DArray)), .texture(texture(.typeCubeArray)), .texture(texture(.type2DArray, .depth32Float)), .texture(texture(.typeCube, .depth32Float)), .texture(texture(.typeCubeArray, .depth32Float)),
                                 .texture(texture(.type2D)), .texture(texture(.type3D)), floats([Float](repeating: -1, count: 64 * 37 * 4))]
        let (a, b) = try LibraryTests.compare("kinds", s, reference, grid: MTLSize(width: 8, height: 8, depth: 1), given)
        for k in 0..<37 {
            let bad = (0..<64).first { t in (0..<4).contains { Swift.abs(a[0].floats[(t * 37 + k) * 4 + $0] - b[0].floats[(t * 37 + k) * 4 + $0]) > 1e-5 } }
            if let t = bad { Issue.record("\(k), at \(t): \(a[0].floats[(t * 37 + k) * 4..<(t * 37 + k) * 4 + 4]), not \(b[0].floats[(t * 37 + k) * 4..<(t * 37 + k) * 4 + 4])") }
        }
        // The samplers don't all do the same. Only what an M4 doesn't know, the least and the most, is as if it weren't said.
        let samplers = (24..<35).map { k in (0..<64).map { t in a[0][(t * 37 + k) * 4] } }
        if Machine.isNewer { for i in 0..<11 { for j in 0..<i where samplers[i] == samplers[j] && ![6, 7].contains(j) && i != 7 { Issue.record("\(i) and \(j) do the same") } } }
    }
    /// Numbers in textures that many threads change at once.
    @Test(.onNewerGPUs) func atomics() throws {
        func make(_ format: MTLPixelFormat, _ type: MTLTextureType = .type2D, layers: Int = 1) -> any MTLTexture {
            let d = MTLTextureDescriptor(); d.textureType = type; d.pixelFormat = format; d.width = 4; d.height = 4; d.arrayLength = layers; d.usage = [.shaderRead, .shaderWrite, .shaderAtomic]; d.storageMode = .shared
            let t = m.device.makeTexture(descriptor: d)!
            for l in 0..<layers { unsafe t.replace(region: MTLRegionMake2D(0, 0, 4, 4), mipmapLevel: 0, slice: l, withBytes: [UInt64](repeating: 0, count: 16), bytesPerRow: format == .rg32Uint ? 32 : 16, bytesPerImage: format == .rg32Uint ? 128 : 64) }
            return t
        }
        let s = Shader.kernel("counts") { p in
            let t = p.next(MutableTexture<UInt32>.self), l = p.next(Layers<MutableTexture<Int32>>.self), w = p.next(MutableTexture<UInt64>.self), out = p.shares(uint.self), i = p.index
            t.atomic(uint2(1, 2)).add(1)
            t.atomic(uint2(0, 0)).max(i); t.atomic(uint2(1, 0)).or(uint(1) << (i % 32)); t.atomic(uint2(2, 0)).subtract(2); t.atomic(uint2(3, 0)).xor(i)
            l[1].atomic(uint2(3, 3)).min(-int(i))
            w.atomic(uint2(2, 2)).keepMost(ulong(i) << 32 | ulong(i * 3))
            @Local var was = t.atomic(uint2(0, 1)).load()
            While(true) { let old = was; was = t.atomic(uint2(0, 1)).exchange(old + 2, ifItIs: old); If(was == old) { Break() } }
            out[i] = t.atomic(uint2(3, 3)).exchange(i + 1)
        }
        let t = make(.r32Uint), l = make(.r32Sint, .type2DArray, layers: 2), w = make(.rg32Uint)
        _ = try m.run(s, threads: 64, [.texture(t), .texture(l), .texture(w), .buffer([UInt32](repeating: 0, count: 64))])
        var x = [UInt32](repeating: 0, count: 16), y = [UInt64](repeating: 0, count: 16), z = [Int32](repeating: 0, count: 16)
        unsafe t.getBytes(&x, bytesPerRow: 16, from: MTLRegionMake2D(0, 0, 4, 4), mipmapLevel: 0); unsafe w.getBytes(&y, bytesPerRow: 32, from: MTLRegionMake2D(0, 0, 4, 4), mipmapLevel: 0)
        unsafe l.getBytes(&z, bytesPerRow: 16, bytesPerImage: 64, from: MTLRegionMake2D(0, 0, 4, 4), mipmapLevel: 0, slice: 1)
        #expect([x[9], x[0], x[1], x[2], x[3], x[4]] == [64, 63, .max, 0 &- 128, 0, 128])
        #expect(x[15] >= 1 && x[15] <= 64)
        let most: UInt64 = 63 << 32 | 189
        #expect(z[15] == -63); #expect(y[10] == most)
    }
    /// Pixels take the level that fits, and a bias moves it.
    @Test func bias() throws {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: 8, height: 8, mipmapped: true)
        d.storageMode = .shared
        let t = m.device.makeTexture(descriptor: d)!
        for level in 0..<4 { let n = 8 >> level; unsafe t.replace(region: MTLRegionMake2D(0, 0, n, n), mipmapLevel: level, withBytes: [UInt8](repeating: UInt8(50 * (level + 1)), count: n * n * 4), bytesPerRow: n * 4) }
        let all = Shader.vertex("all") { v in float4(float2(float(v.vertex & 1), float(v.vertex >> 1)) * 2 - 1, 0, 1) }
        for bias in 0..<4 {
            let s = Shader.fragment("look") { p in p.texture(of: Float.self).sample(p.position.xy / 8, Sampler(.nearest, levels: .nearest), bias: float(bias)) }
            #expect(try m.draw(all, s, [.texture(t)])[0] == UInt8(50 * (bias + 1)))
        }
    }
    /// A point is as wide as its corner says, and its pixels know where in it they are.
    @Test func points() throws {
        struct Dot: Varyings { var size = float(0), color = float4(); mutating func visit(_ v: inout VaryingVisitor) { v.pointSize(&size); v.flat(&color) } }
        let s = Shader.vertex("dots") { v in (float4(0, 0, 0, 1), Dot(size: 4, color: float4(1, 0, 0, 1))) }
        let pixels = try m.draw(s, Shader.fragment("dot", of: Dot.self) { p, c in float4(c.color.r, p.placeInPoint, 1) }, as: .point, count: 1)
        let covered = (0..<64).filter { pixels[$0 * 4] == 255 }
        #expect(covered == (2..<6).flatMap { y in (2..<6).map { y * 8 + $0 } })
        let corner = (2 * 8 + 5) * 4, place = Array(pixels[corner + 1..<corner + 3])
        #expect(place == [223, 32])
    }
}
