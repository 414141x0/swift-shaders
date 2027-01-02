import AIR
import Metal
import ShaderIR
import Shaders
import Testing

private struct Corner: Varyings {
    var place = float2(), color = half4(), number = uint()
    mutating func visit(_ v: inout VaryingVisitor) { v.smooth(&place); v.straight(&color); v.flat(&number) }
}

extension Machine {
    /// Draws into a texture of 8 × 8 pixels.
    func draw(_ vertex: Shader, _ fragment: Shader, instances: Int = 1, as type: MTLPrimitiveType = .triangleStrip, count: Int = 4, bindsTextures: Bool = false, _ given: [Argument] = []) throws -> [UInt8] {
        let d = MTLRenderPipelineDescriptor()
        d.vertexFunction = try function(vertex); d.fragmentFunction = try function(fragment, bindsTextures: bindsTextures); d.colorAttachments[0].pixelFormat = .rgba8Unorm
        let pipeline = try device.makeRenderPipelineState(descriptor: d), target = texture(.rgba8Unorm, 8, 8, [.renderTarget, .shaderRead])
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = target; pass.colorAttachments[0].loadAction = .clear; pass.colorAttachments[0].storeAction = .store
        pass.colorAttachments[0].clearColor = MTLClearColor(red: 0.2, green: 0, blue: 0, alpha: 1)
        let commands = queue.makeCommandBuffer()!, encoder = commands.makeRenderCommandEncoder(descriptor: pass)!
        encoder.setRenderPipelineState(pipeline)
        let (bytes, buffers, textures, _) = arguments(fragment.program, given)
        if !bytes.isEmpty { unsafe encoder.setFragmentBytes(bytes, length: bytes.count, index: 0) }
        for b in buffers { encoder.useResource(b, usage: .read, stages: .fragment) }
        for (i, t) in textures.enumerated() { if bindsTextures { encoder.setFragmentTexture(t, index: i) } else { encoder.useResource(t, usage: .read, stages: .fragment) } }
        encoder.drawPrimitives(type: type, vertexStart: 0, vertexCount: count, instanceCount: instances)
        encoder.endEncoding(); commands.commit(); commands.waitUntilCompleted()
        try #require(commands.error == nil)
        return pixels(target, size: 4)
    }
}

@Suite struct DrawTests {
    private static let everywhere = Shader.vertex("everywhere") { v in
        let at = float2(float(v.vertex & 1), float(v.vertex >> 1))
        return (float4(at * 2 - 1, 0, 1), Corner(place: at, color: half4(half(at.x), 0, 0, 1), number: v.vertex + v.instance * 10))
    }
    @Test func cornersTellPixels() throws {
        let s = Shader.fragment("pixel", of: Corner.self) { f, c in
            half4(half(c.place.x), half(c.place.y), c.color.r, half(c.number) / 255)
        }
        let p = try Machine.shared.draw(Self.everywhere, s)
        for y in 0..<8 { for x in 0..<8 {
            let i = (y * 8 + x) * 4, want = Int((Float(x) + 0.5) / 8 * 255 + 0.5)
            #expect(abs(Int(p[i]) - want) <= 1 && abs(Int(p[i + 1]) - Int((7.5 - Float(y)) / 8 * 255 + 0.5)) <= 1 && abs(Int(p[i + 2]) - want) <= 1 && p[i + 3] < 2)
        } }
    }
    /// What is painted, what is left out, and how values change from pixel to pixel.
    @Test func paintedAndDiscarded() throws {
        let s = Shader.fragment("over", of: Corner.self) { f, c in
            let at = f.position.xy, under = f.painted()
            If(uint(at.x) % 2 == 1) { f.discard() }
            return under + half4(half(dfdx(at.x) + dfdy(at.y * 2)) / 10, half(fwidth(c.place.x)), 0.1, 0)
        }
        let p = try Machine.shared.draw(Self.everywhere, s, instances: 2)
        for x in 0..<8 {
            let want = x % 2 == 1 ? [51, 0, 0, 255] : [204, 64, 51, 255]
            for k in 0..<4 { #expect(abs(Int(p[x * 4 + k]) - want[k]) <= 1, "\(x) \(k)") }
        }
    }
    /// The GPU chooses among textures, and takes the level that fits. It works with their numbers, and bound one by one as in simulators.
    @Test(arguments: [false, true]) func textures(areBound: Bool) throws {
        let m = Machine.shared, red = m.texture(.rgba8Unorm, 1, 1, .shaderRead, [255, 0, 0, 255]), green = m.texture(.rgba8Unorm, 1, 1, .shaderRead, [0, 255, 0, 255]), blue = m.texture(.rgba8Unorm, 1, 1, .shaderRead, [0, 0, 255, 255])
        let s = Shader.fragment("choose", of: Corner.self) { f, c in
            let one = f.texture(), all = f.textures(count: 2), k = f.value(float.self)
            return all[uint(f.position.x) / 4].sample(c.place) * half(k) + one.sample(c.place) * half4(0, 0, 1, 0)
        }
        let p = try m.draw(Self.everywhere, s, bindsTextures: areBound, [.texture(blue), .texture(red), .texture(green), value(0.5)])
        #expect(Array(p[0..<4]) == [128, 0, 255, 128] && Array(p[28..<32]) == [0, 128, 255, 128])
    }
    @Test func severalInOneLibrary() throws {
        let all = (1...3).map { n in Shader.kernel("k\(n)") { p in p.writes(uint.self)[p.own] = p.index * uint(n) } } + [Self.everywhere]
        let bytes = AIR.library(all.map(\.program)), library = try Machine.shared.device.makeLibrary(data: bytes.withUnsafeBytes { unsafe DispatchData(bytes: $0) })
        #expect(library.functionNames.sorted() == ["everywhere", "k1", "k2", "k3"])
        #expect(try Machine.shared.run(all[2], threads: 4, [.buffer([0, 0, 0, 0])])[0].prefix(4) == [0, 3, 6, 9])
    }
    @Test func matricesOfLanes() throws {
        // Made of registers, and looked at there, without a way through memory.
        func check<T: HostFraction>(_ type: T.Type, _ out: [Float]) {
            for y in 0..<8 { for x in 0..<8 { #expect(out[y * 8 + x] == Float(y * 8 + x) && out[64 + y * 8 + x] == Float(2 * (y * 8 + x)), "\(T.self) \(y) \(x)") } }
        }
        func shader<T: HostFraction>(_ type: T.Type) -> Shader {
            Shader.kernel("lanes") { p in
                let out = p.shares(float.self), (y, x) = SIMDGroupMatrix<T>.place(ofLane: p.indexInGroup), first = y * 8 + x
                let m = SIMDGroupMatrix<T>(lanes: Vector<SIMD2<T>>(uint2(first, first + 1))), twice = SIMDGroupMatrix<T>(diagonal: 2) * m, room = groupRoom(Value<T>.self, count: 64)
                room.setMatrix(m, at: 0, row: 8)
                barrier()
                For((p.indexInGroup..<64).by(32)) { out[$0] = float(room[$0]) }
                let two = twice.lanes
                out[64 + first] = float(two.x); out[65 + first] = float(two.y)
            }
        }
        let zeros = floats([Float](repeating: 0, count: 128))
        check(Float.self, try Machine.shared.run(shader(Float.self), threads: 32, group: 32, [zeros])[0].floats)
        check(Float16.self, try Machine.shared.run(shader(Float16.self), threads: 32, group: 32, [zeros])[0].floats)
        check(BFloat16.self, try Machine.shared.run(shader(BFloat16.self), threads: 32, group: 32, [zeros])[0].floats)
    }
    @Test func matrices() throws {
        let s = Shader.kernel("product") { p in
            let a = p.reads(float.self), b = p.reads(float.self), c = p.shares(float.self)
            @Local var sum = float8x8()
            For(0..<2) { k in sum.add(a.matrix(at: k * 8, row: 16), times: b.matrix(at: k * 128, row: 16)) }
            c.setMatrix(sum, at: 0, row: 8)
            c.setMatrix(float8x8(diagonal: 3) * sum, at: 64, row: 8)
        }
        let a = (0..<256).map { Float($0 % 13) - 3 }, b = (0..<256).map { Float($0 % 7) }
        let out = try Machine.shared.run(s, threads: 32, group: 32, [floats(a), floats(b), floats([Float](repeating: 0, count: 128))])[2].floats
        for y in 0..<8 { for x in 0..<8 {
            let want = (0..<16).reduce(Float(0)) { $0 + a[y * 16 + $1] * b[$1 * 16 + x] }
            #expect(out[y * 8 + x] == want && out[64 + y * 8 + x] == 3 * want)
        } }
        let turn = Shader.kernel("turn") { p in
            let m = float2x2(float2(0, 1), float2(-1, 0)), y = p.writes(float2.self)
            y[p.own] = m * m * m * float2(3, 4)
        }
        #expect(try Machine.shared.run(turn, threads: 1, [floats([0, 0])])[0].floats.prefix(2) == [4, -3])
    }
}
