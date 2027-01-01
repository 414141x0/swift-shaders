import AIR
import Metal
import ShaderIR
import Shaders
import Testing

@Suite("Textures") struct TextureTests {
    let m = Machine.shared
    /// A texture whose numbers are all different, with three levels.
    private func texture(_ type: MTLTextureType, _ format: MTLPixelFormat = .rgba32Float) -> any MTLTexture {
        let d = MTLTextureDescriptor(), lanes = format == .rgba32Float ? 4 : 1
        d.textureType = type; d.pixelFormat = format; d.width = 4; d.height = 4; d.depth = type == .type3D ? 4 : 1; d.arrayLength = type == .type2DArray ? 3 : 1
        d.mipmapLevelCount = 3; d.usage = .shaderRead; d.storageMode = .shared
        let t = m.device.makeTexture(descriptor: d)!
        for level in 0..<3 {
            let n = 4 >> level
            for layer in 0..<(type == .typeCube ? 6 : d.arrayLength) {
                let all = (0..<(n * n * (type == .type3D ? n : 1) * lanes)).map { i in Float((i * 37 + level * 11 + layer * 5) % 101) / 101 }, size = MTLSize(width: n, height: n, depth: type == .type3D ? n : 1)
                all.withUnsafeBytes { unsafe t.replace(region: MTLRegion(origin: MTLOrigin(), size: size), mipmapLevel: level, slice: layer, withBytes: $0.baseAddress!, bytesPerRow: n * lanes * 4, bytesPerImage: n * n * lanes * 4) }
            }
        }
        return t
    }
    /// All ways to look at all kinds of textures give what Apple's compiler makes of the same.
    @Test func looks() throws {
        let s = Shader.kernel("looks") { p in
            let t = p.texture(of: Float.self), l = p.textureLayers(of: Float.self), c = p.textureCube(of: Float.self), v = p.textureVolume(of: Float.self), d = p.textureDepth(), out = p.shares(float4.self)
            let at = float2(0.1, 0.17) + float2(p.position.xy) / 9, way = float3(at, 0.3) - 0.5, dx = float2(0.4, 0), dy = float2(0.1, 0.5), dx3 = float3(dx, 0), dy3 = float3(dy, 0.1)
            let s = Sampler(.linear, levels: .linear), less = Sampler(.linear, comparing: .less)
            let all: [float4] = [
                t.sample(at, s, level: 0.7), t.sample(at, s, dx: dx, dy: dy), t.gather(at, s), t.gather(at, s, lane: 2), t.read(uint2(1, 2)),
                l.sample(at, layer: 2, s, level: 0.7), l.sample(at, layer: 1, s, dx: dx, dy: dy), l.gather(at, layer: 1, s, lane: 3), l.read(uint2(1, 2), layer: 2),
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
