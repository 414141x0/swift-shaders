import Metal
import Shaders
import Testing

private struct Thing: BitwiseCopyable { var place: SIMD2<Float>, kind: UInt16, color: SIMD4<Float16>, weight: Float; var inner: Inner; struct Inner: BitwiseCopyable { var a: UInt8 = 7, b: SIMD3<Float> } }

@Suite struct MemoryTests {
    /// What is beyond the end is the last one, and nothing else is touched.
    @Test func nothingLeadsOut() throws {
        let s = Shader.kernel("out") { p in
            let x = p.reads(float.self), y = p.shares(float.self), far = p.value(uint.self)
            y[p.index * 1000] = x[p.index + far]
            y[0] = x[uint(3)] + x.from(2)[uint(1)] + float(x.count) + float(x.from(3).count) + x.from(4)[uint(9)]
        }
        let out = try Machine.shared.run(s, threads: 1, [floats([1, 2, 3, 4, 5]), floats([0, 0, 0, 0]), number(.max)])
        #expect(out[1].floats[0] == 4 + 4 + 5 + 2 + 5)
        let wide = try Machine.shared.run(s, threads: 64, [floats([1, 2, 3, 4, 5]), floats([0, 0, 0, 0]), number(1000)])
        #expect(wide[1].floats[3] == 5)
        #expect(wide[1].floats[1] == 0)
        let empty = try Machine.shared.run(s, threads: 1, [floats([]), floats([]), number(1000)])
        #expect(empty[0].allSatisfy { $0 == 0 })
    }
    /// What other groups see at once goes through other functions, and does the same.
    @Test func coherentMemory() throws {
        let s = Shader.kernel("coherent") { p in
            let a = p.shares(uint.self).coherent, b = p.shares(float4.self).coherent, room = groupRoom(uint.self, count: 4).coherent
            a[p.index] = a[p.index] + 5
            fence(.device, .sequential, .device)
            b[p.index] = b[p.index] * float(a[p.index])
            room[0 as uint] = 3
            a[p.index] += room[0 as uint]
        }
        #expect(s.program.instructions.count { ($0.op == .load || $0.op == .store) && $0.x == 1 } == 7)
        let out = try Machine.shared.run(s, threads: 2, [.buffer([1, 2]), floats([1, 2, 3, 4, 5, 6, 7, 8])])
        #expect(out[0][0..<2] == [9, 10])
        #expect(out[1].floats == [6, 12, 18, 24, 35, 42, 49, 56])
    }
    /// Where one can tell that an index isn't too large, nobody checks it.
    @Test func whatIsKnownIsNotChecked() throws {
        func checks(_ body: @escaping @Sendable (KernelInputs, Shares<Float>) -> Void) -> Int {
            let s = Shader.kernel("known", group: 32) { body($0, groupRoom(float.self, count: 128)) }
            return s.program.instructions.count { $0.op == .call && $0.function == .min }
        }
        #expect(checks { p, r in r[p.indexInGroup * 4 + p.index % 4] = 1; r[p.index & 127] = 2; r[min(p.index, 9) + uint(uchar(p.index)) / 4] = 3; For(0..<128) { r[$0] = 4 } } == 1)
        #expect(checks { p, r in r[p.indexInGroup * 4 + p.index % 5] = 1; r[p.index] = 2; r[uint(0) - 1] = 3; For(0..<129) { r[$0] = 4 } } == 3)
        // And it is right.
        let s = Shader.kernel("inside", group: 32) { p in
            let to = p.writes(uint.self), r = groupRoom(uint.self, count: 64)
            r[p.indexInGroup * 2] = p.index; r[p.indexInGroup * 2 + 1] = p.index * 10
            barrier()
            @Local var sum = uint(0)
            For(0..<64) { sum += r[$0] }
            to[p.own] = sum
        }
        let out = try Machine.shared.run(s, threads: 64, group: 32, [.buffer([UInt32](repeating: 0, count: 64))])[0]
        for i in 0..<64 { let first = i / 32 * 32, sum = (first..<first + 32).reduce(0, +); #expect(out[i] == UInt32(11 * sum)) }
    }
    /// Every thread has its own place, also where they are in rows and planes.
    @Test func ownInSpace() throws {
        let s = Shader.kernel("space") { p in let to = p.writes(uint.self); to[p.own] = p.position.x + p.position.y * 10 + p.position.z * 100 }
        let out = try Machine.shared.run(s, threads: MTLSize(width: 5, height: 3, depth: 2), group: MTLSize(width: 2, height: 2, depth: 1), [.buffer([UInt32](repeating: 999, count: 30))])[0]
        for i in 0..<30 { let x = i % 5, y = i / 5 % 3, z = i / 15; #expect(out[i] == UInt32(x + 10 * y + 100 * z)) }
    }
    /// On request, it says what went wrong first: which buffer, which index, and how much there is.
    @Test func mistakesAreTold() throws {
        let m = Machine.shared, report = m.device.makeBuffer(length: 32)!
        func look(_ far: UInt32) throws -> [UInt32] {
            let s = Shader.kernel("told") { p in let x = p.reads(float.self), y = p.reads(float.self), out = p.writes(float.self), far = p.value(uint.self); out[p.own] = x[p.index] + y[far] }.telling
            let out = try m.run(s, threads: MTLSize(width: 3, height: 1, depth: 1), report: report, [floats([1, 2, 3]), floats([10, 20]), floats([0, 0, 0]), number(far)])
            #expect(out[2].floats.prefix(3) == (far == 0 ? [11, 12, 13] : [21, 22, 23]))
            return unsafe Array(UnsafeRawBufferPointer(start: report.contents(), count: 16).bindMemory(to: UInt32.self))
        }
        #expect(try look(0) == [0, 0, 0, 0])
        #expect(try look(7) == [1, 2, 7, 2])
    }
    @Test func structs() throws {
        let s = Shader.kernel("structs") { p in
            let things = p.reads(of: Thing.self), out = p.writes(of: Thing.self), t = things[p.index]
            let o = out[p.own]
            o.place = t.place * 2; o.kind = t.kind + 1; o.color = half4(t.color.rgb, 1); o.weight = t.inner.b.z + float(t.inner.a)
        }
        let things = (0..<5).map { Thing(place: [Float($0), 1], kind: UInt16($0), color: [0.5, 0.25, 0, 0], weight: 0, inner: .init(b: [1, 2, Float($0)])) }
        let words = things.withUnsafeBytes { unsafe Array($0.bindMemory(to: UInt32.self)) }
        let out = try Machine.shared.run(s, threads: 5, [.buffer(words), .buffer([UInt32](repeating: 0, count: words.count))])[1]
        let back = out.withUnsafeBytes { unsafe Array($0.bindMemory(to: Thing.self).prefix(5)) }
        for (i, t) in back.enumerated() { #expect(t.place == [Float(i) * 2, 2] && t.kind == UInt16(i) + 1 && t.color == [0.5, 0.25, 0, 1] && t.weight == Float(i) + 7) }
    }
    @Test func atomicsAndGroups() throws {
        let s = Shader.kernel("count") { p in
            let x = p.reads(uint.self), bins = p.shares(uint.self), sums = p.shares(uint.self), here = groupRoom(uint.self, count: 64)
            bins.atomic(x[p.index] % 8).add(1)
            bins.atomic(8).max(x[p.index]); bins.atomic(9).min(x[p.index]); bins.atomic(10).or(x[p.index] & 0xF0)
            @Local var was: uint = 0
            // An addition by hand.
            While(true) { let old = was; was = bins.atomic(11).exchange(old + 2, ifItIs: old); If(was == old) { Break() } }
            here[p.indexInGroup] = x[p.index]
            barrier()
            let other = here[p.indexInGroup ^ 1], all = SIMDGroup.sum(uint(1))
            sums[p.index] = other + select(all == p.simdWidth, uint(0), 1000)
            barrier(.device)
            If(p.indexInGroup == 0) { sums[1024 + p.group.x] = SIMDGroup.first(x[p.index]) + SIMDGroup.sumBefore(uint(1)) }
        }
        let x = (0..<1024).map { UInt32($0 * 37 % 1000) }
        let out = try Machine.shared.run(s, threads: 1024, group: 64, [.buffer(x), .buffer([UInt32](repeating: 0, count: 9) + [.max, 0, 0]), .buffer([UInt32](repeating: 0, count: 1024 + 16))])
        for b in 0..<8 { #expect(out[1][b] == UInt32(x.count { Int($0) % 8 == b })) }
        #expect(out[1][8] == x.max() && out[1][9] == x.min() && out[1][10] == x.reduce(0) { $0 | $1 & 0xF0 } && out[1][11] == 2048)
        for i in x.indices { #expect(out[2][i] == x[i ^ 1]) }
        for g in 0..<16 { #expect(out[2][1024 + g] == x[g * 64]) }
    }
    @Test func rooms() throws {
        let s = Shader.kernel("rooms") { p in
            let y = p.writes(float.self, each: 4), r = room(float2.self, count: 8)
            For(0..<8) { i in r[i] = float2(float(i), float(i * i)) }
            For(0..<4) { i in y[p.own, i] = r[(i + p.index) * 2].y + r[uint(100)].x }
        }
        let out = try Machine.shared.run(s, threads: 2, [floats([Float](repeating: 0, count: 8))])[0].floats
        #expect(Array(out.prefix(8)) == [7, 11, 23, 43, 11, 23, 43, 56])
    }
    /// How much of what is around a place is further away.
    @Test func depths() throws {
        let m = Machine.shared, d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .depth32Float, width: 2, height: 1, mipmapped: false)
        d.storageMode = .shared
        let t = try #require(m.device.makeTexture(descriptor: d))
        unsafe t.replace(region: MTLRegionMake2D(0, 0, 2, 1), mipmapLevel: 0, withBytes: [Float(0.25), 0.75], bytesPerRow: 8)
        let s = Shader.kernel("depths") { p in
            let t = p.next(TextureDepth.self), to = p.writes(float.self, each: 4)
            func look(_ x: float, _ depth: float, _ c: Sampler.Comparison) -> float { t.compare(float2(x, 0.5), with: depth, Sampler(.linear, comparing: c)) }
            to[p.own, 0] = look(0.5, 0.5, .less); to[p.own, 1] = look(0, 0.5, .less); to[p.own, 2] = look(0, 0.5, .greater); to[p.own, 3] = look(0.5, 0.75, .lessOrEqual)
        }
        #expect(try m.run(s, threads: 1, [.texture(t), floats([9, 9, 9, 9])])[0].floats == [0.5, 0, 1, 0.5])
    }
    @Test func textures() throws {
        let m = Machine.shared
        let s = Shader.kernel("textures") { p in
            let t = p.texture(of: Float16.self), many = p.textures(of: Float.self, count: 2), c = p.canvas(of: Float.self), at = p.position.xy
            let place = (float2(at) + 0.5) / float2(c.size)
            c[p.own] = float4(float2(t.read(at).xy), float(t.sample(place, Sampler(.nearest)).z), many[at.x & 1].sample(float2(1, 1), Sampler(.linear, inPixels: true)).x)
        }
        let a = m.texture(.rgba8Unorm, 4, 4, .shaderRead, (0..<64).map { UInt8($0 * 4) }), b = m.texture(.r8Unorm, 2, 2, .shaderRead, [0, 255, 255, 255]), d = m.texture(.r8Unorm, 2, 2, .shaderRead, [0, 0, 0, 255])
        let out = m.texture(.rgba8Unorm, 4, 4, [.shaderRead, .shaderWrite])
        try m.run(s, threads: MTLSize(width: 4, height: 4, depth: 1), [.texture(a), .texture(b), .texture(d), .texture(out)])
        let p = m.pixels(out, size: 4)
        for i in 0..<16 { #expect(p[i * 4] == UInt8(i * 16) && p[i * 4 + 1] == UInt8(i * 16 + 4) && p[i * 4 + 2] == UInt8(i * 16 + 8) && abs(Int(p[i * 4 + 3]) - (i & 1 == 0 ? 191 : 64)) <= 1) }
    }
}
