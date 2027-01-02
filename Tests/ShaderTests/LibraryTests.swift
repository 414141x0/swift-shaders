import AIR
import Metal
import ShaderShapes
import Shaders
import Testing

/// The same in Swift and in Metal's own language. What comes out has to be the same too.
@Suite struct LibraryTests {
    /// Numbers by chance, and some that are special.
    static func numbers(_ count: Int, _ special: [UInt32] = [], _ make: (UInt32) -> UInt32) -> [UInt32] {
        var x: UInt32 = 2_463_534_242
        return (0..<count).map { i in x ^= x << 13; x ^= x >> 17; x ^= x << 5; return i < special.count ? special[i] : make(x) }
    }
    static func compare(_ name: String, _ s: Shader, _ source: String, threads: Int = 1, grid: MTLSize? = nil, group: Int? = nil, _ given: [Argument]) throws -> (ours: [[UInt32]], theirs: [[UInt32]]) {
        let m = Machine.shared, options = MTLCompileOptions()
        options.languageVersion = .version4_0
        let theirs = try #require(m.device.makeLibrary(source: "#include <metal_stdlib>\nusing namespace metal;\n" + source, options: options).makeFunction(name: name))
        let grid = grid ?? MTLSize(width: threads, height: 1, depth: 1), size = group.map { MTLSize(width: $0, height: 1, depth: 1) }
        return (try m.run(s, threads: grid, group: size, given), try m.run(s, threads: grid, group: size, instead: theirs, given))
    }
    /// What is compared, one after the other: what it is called in Metal, and the same in Swift.
    struct Rows<V> { var all: [(String, @Sendable (V, V, V) -> V)] = []; mutating func callAsFunction(_ metal: String, _ swift: @escaping @Sendable (V, V, V) -> V) { all.append((metal, swift)) } }
    /// Gives each row three vectors, and compares what they make of them. `lanes` is how many words a vector has.
    private func rows<V: StoredValue & NumberValue>(_ name: String, _ type: V.Type, _ metal: String, _ numbers: [UInt32], words: Int, isSame: (UInt32, UInt32) -> Bool, _ fill: (inout Rows<V>) -> Void) throws where V.Host: HostValue, V.Host.Shader == V {
        let n = numbers.count / words / 3, rows = { var r = Rows<V>(); fill(&r); return r.all }()
        let s = Shader.kernel(name) { p in
            let given = p.reads(V.self), out = p.writes(V.self, each: rows.count), i = p.index * 3, (x, y, z) = (given[i], given[i + 1], given[i + 2])
            for (k, r) in rows.enumerated() { out[p.own, uint(k)] = r.1(x, y, z) }
        }
        let source = """
            struct A { const device \(metal)* given; uint n; device \(metal)* out; uint m; };
            kernel void \(name)(constant A& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
                \(metal) x = a.given[i * 3], y = a.given[i * 3 + 1], z = a.given[i * 3 + 2];
            \(rows.enumerated().map { "    a.out[i * \(rows.count) + \($0)] = \($1.0);" }.joined(separator: "\n"))
            }
            """
        let (ours, theirs) = try Self.compare(name, s, source, threads: n, [.buffer(numbers), .buffer([UInt32](repeating: 0xABAB, count: n * rows.count * words))])
        for (k, r) in rows.enumerated() {
            let bad = (0..<n).first { t in (0..<words).contains { w in let at = (t * rows.count + k) * words + w; return !isSame(ours[1][at], theirs[1][at]) } }
            if let t = bad {
                let at = (t * rows.count + k) * words, from = Array(numbers[t * 3 * words..<(t * 3 + 3) * words])
                Issue.record("\(r.0) of \(from.map { Float(bitPattern: $0) }) \(from): \(ours[1][at..<at + words].map { Float(bitPattern: $0) }), not \(theirs[1][at..<at + words].map { Float(bitPattern: $0) })")
            }
        }
    }
    private static func near(_ a: UInt32, _ b: UInt32) -> Bool {
        let x = Float(bitPattern: a), y = Float(bitPattern: b)
        return a == b || (x.isNaN && y.isNaN) || Swift.abs(x - y) <= Swift.max(Swift.abs(y), 1e-6) * 2e-6
    }

    @Test func fractions() throws {
        let numbers = Self.numbers(600) { (Float($0 % 20001) / 2500 - 4).bitPattern }
        try rows("fractions", float4.self, "float4", numbers, words: 4, isSame: Self.near) { t in
            t("sin(x)") { x, _, _ in sin(x) }
            t("tan(x)") { x, _, _ in tan(x) }
            t("atan2(x, y)") { x, y, _ in atan2(x, y) }
            t("asin(x / 4)") { x, _, _ in asin(x / 4) }
            t("sinh(x)") { x, _, _ in sinh(x) }
            t("exp2(x)") { x, _, _ in exp2(x) }
            t("exp10(x)") { x, _, _ in exp10(x) }
            t("log10(abs(x))") { x, _, _ in log10(abs(x)) }
            t("pow(abs(x), y)") { x, y, _ in pow(abs(x), y) }
            t("asinh(x)") { x, _, _ in asinh(x) }
            t("acosh(1 + abs(x))") { x, _, _ in acosh(1 + abs(x)) }
            t("atanh(x / 5)") { x, _, _ in atanh(x / 5) }
            t("sinpi(x)") { x, _, _ in sinpi(x) }
            t("cospi(x)") { x, _, _ in cospi(x) }
            t("tanpi(x)") { x, _, _ in tanpi(x) }
            t("powr(abs(x), y)") { x, y, _ in powr(abs(x), y) }
            t("fdim(x, y)") { x, y, _ in fdim(x, y) }
            t("fmod(x, y)") { x, y, _ in fmod(x, y) }
            t("copysign(x, y)") { x, y, _ in copysign(x, y) }
            t("nextafter(x, y)") { x, y, _ in nextafter(x, y) }
            t("fma(x, y, z)") { x, y, z in fma(x, y, z) }
            t("median3(x, y, z)") { x, y, z in median(x, y, z) }
            t("min3(x, y, z)") { x, y, z in min(x, y, z) }
            t("max3(x, y, z)") { x, y, z in max(x, y, z) }
            t("round(x)") { x, _, _ in round(x) }
            t("rint(x)") { x, _, _ in rint(x) }
            t("sign(x)") { x, _, _ in sign(x) }
            t("fract(x)") { x, _, _ in fract(x) }
            t("float4(signbit(x))") { x, _, _ in float4(signbit(x)) }
            t("smoothstep(x, y, z)") { x, y, z in smoothstep(x, y, z) }
            t("step(x, y)") { x, y, _ in step(x, y) }
            t("normalize(x)") { x, _, _ in normalize(x) }
            t("reflect(x, y)") { x, y, _ in reflect(x, y) }
            t("faceforward(x, y, z)") { x, y, z in faceforward(x, y, z) }
            t("refract(normalize(x), normalize(y), 0.7)") { x, y, _ in refract(normalize(x), normalize(y), eta: 0.7) }
            t("refract(normalize(x), normalize(y), 1.4)") { x, y, _ in refract(normalize(x), normalize(y), eta: 1.4) }
            t("float4(length_squared(x), distance_squared(x, y), 0, 0)") { x, y, _ in float4(lengthSquared(x), distanceSquared(x, y), 0, 0) }
            t("ldexp(x, int4(y))") { x, y, _ in ldexp(x, int4(y)) }
            t("float4(ilogb(x))") { x, _, _ in float4(ilogb(x)) }
        }
        // Those that give two things.
        try rows("pairs", float2.self, "float2", numbers, words: 2, isSame: Self.near) { t in
            t("[&]{ float c; float s = sincos(x.x, c); return float2(s, c); }()") { x, _, _ in let r = sincos(x.x); return float2(r.sin, r.cos) }
            t("float2(cos(x.y), 0)") { x, _, _ in float2(sincos(x).cos.y, 0) }
            t("[&]{ int e; float f = frexp(x.x, e); return float2(f, e); }()") { x, _, _ in let r = frexp(x.x); return float2(r.fraction, float(r.exponent)) }
            t("[&]{ int2 e; frexp(x, e); return float2(e); }()") { x, _, _ in float2(frexp(x).exponent) }
            t("[&]{ float2 w; float2 f = modf(x, w); return w + f * 8; }()") { x, _, _ in let r = modf(x); return r.whole + r.fraction * 8 }
        }
    }
    /// ∞ and what isn't a number, where the GPU may not change the order of anything.
    @Test func whatIsNoNumber() throws {
        let special = [Float.infinity, -.infinity, .nan, 0, -0.0, 1, -2, .greatestFiniteMagnitude].map(\.bitPattern), numbers = special.flatMap { a in special.flatMap { b in [a, b, a] } }
        try rows("special", float.self, "float", numbers, words: 1, isSame: ==) { t in
            t("float(isnan(x))") { x, _, _ in float(isNaN(x)) }
            t("float(isinf(x))") { x, _, _ in float(isInfinite(x)) }
            t("float(isfinite(x))") { x, _, _ in float(isFinite(x)) }
            t("float(signbit(x))") { x, _, _ in float(signbit(x)) }
            t("float(select(x, 3.0f, isnan(x)))") { x, _, _ in select(isNaN(x), 3, x) }
            t("copysign(3.0f, x)") { x, _, _ in copysign(3, x) }
        }
        let out = try Machine.shared.run(Shader.kernel("kept") { p in let x = p.reads(float.self), y = p.writes(float.self); y[p.own] = precisely { (x[0] + x[1]) - x[0] } }, threads: 1, [floats([1e8, 3]), floats([0])])[1].floats[0]
        #expect(out == 0)
    }
    @Test func wholeNumbers() throws {
        let numbers = Self.numbers(720, [0, 1, .max, 0x8000_0000, 0x7FFF_FFFF, 2, 0xFFFF, 0x1_0000]) { $0 }
        try rows("naturals", uint2.self, "uint2", numbers, words: 2, isSame: ==) { t in
            t("popcount(x)") { x, _, _ in popcount(x) }
            t("clz(x)") { x, _, _ in leadingZeros(x) }
            t("ctz(x)") { x, _, _ in trailingZeros(x) }
            t("reverse_bits(x)") { x, _, _ in reverseBits(x) }
            t("rotate(x, y)") { x, y, _ in rotate(x, y) }
            t("mulhi(x, y)") { x, y, _ in multiplyHigh(x, y) }
            t("madhi(x, y, z)") { x, y, z in multiplyHigh(x, y, adding: z) }
            t("absdiff(x, y)") { x, y, _ in absDifference(x, y) }
            t("addsat(x, y)") { x, y, _ in addSaturated(x, y) }
            t("subsat(x, y)") { x, y, _ in subtractSaturated(x, y) }
            t("madsat(x, y & 7, z)") { x, y, z in multiplySaturated(x, y & 7, adding: z) }
            t("hadd(x, y)") { x, y, _ in halfSum(x, y) }
            t("rhadd(x, y)") { x, y, _ in halfSum(x, y, up: true) }
            t("mul24(x & 0xFFFFFF, y & 0xFFFFFF)") { x, y, _ in multiply24(x & 0xFF_FFFF, y & 0xFF_FFFF) }
            t("mad24(x & 0xFFFFFF, y & 0xFFFFFF, z)") { x, y, z in multiply24(x & 0xFF_FFFF, y & 0xFF_FFFF, adding: z) }
            t("median3(x, y, z)") { x, y, z in median(x, y, z) }
            t("extract_bits(x, y.x & 15, z.x & 15)") { x, y, z in bits(x, from: y.x & 15, count: z.x & 15) }
            t("insert_bits(x, y, 5, 11)") { x, y, _ in setBits(x, to: y, from: 5, count: 11) }
            t("insert_bits(x, y, 0, 32)") { x, y, _ in setBits(x, to: y, from: 0, count: 32) }
        }
        try rows("integers", int2.self, "int2", numbers, words: 2, isSame: ==) { t in
            t("abs(x)") { x, _, _ in abs(x) }
            t("mulhi(x, y)") { x, y, _ in multiplyHigh(x, y) }
            t("int2(absdiff(x, y))") { x, y, _ in absDifference(x, y) }
            t("addsat(x, y)") { x, y, _ in addSaturated(x, y) }
            t("subsat(x, y)") { x, y, _ in subtractSaturated(x, y) }
            t("hadd(x, y)") { x, y, _ in halfSum(x, y) }
            t("min3(x, y, z)") { x, y, z in min(x, y, z) }
            t("extract_bits(x, 3, 9)") { x, _, _ in bits(x, from: 3, count: 9) }
            t("clamp(x, min(y, z), max(y, z))") { x, y, z in clamp(x, min(y, z), max(y, z)) }
            t("x >> (y & 31)") { x, y, _ in x >> (y & 31) }
            t("x / (z | 1)") { x, _, z in x / (z | 1) }
        }
        // Eight bytes each.
        try rows("eight", ulong.self, "ulong", numbers, words: 2, isSame: ==) { t in
            t("x * y + z") { x, y, z in x * y + z }
            t("x / (y | 1)") { x, y, _ in x / (y | 1) }
            t("x % (y | 1)") { x, y, _ in x % (y | 1) }
            t("x >> (y & 63)") { x, y, _ in x >> (y & 63) }
            t("x << (y & 63)") { x, y, _ in x << (y & 63) }
            t("mulhi(x, y)") { x, y, _ in multiplyHigh(x, y) }
            t("popcount(x)") { x, _, _ in popcount(x) }
            t("clz(x)") { x, _, _ in leadingZeros(x) }
            t("reverse_bits(x)") { x, _, _ in reverseBits(x) }
            t("rotate(x, y)") { x, y, _ in rotate(x, y) }
            t("max(x, y)") { x, y, _ in max(x, y) }
            t("ulong(x < y) | ulong(x == z) << 1") { x, y, z in ulong(x < y) | ulong(x == z) << 1 }
            t("x ^ 0x123456789ABCDEFul") { x, _, _ in x ^ 0x123_4567_89AB_CDEF }
            t("ulong(uint(x)) * uint(y)") { x, y, _ in ulong(uint(x)) * ulong(uint(y)) }
            t("ulong(long(x) >> 7)") { x, _, _ in ulong(long(x) >> 7) }
            t("ulong(long(int(x)))") { x, _, _ in ulong(long(int(x))) }
            t("select(x, y, x > y)") { x, y, _ in select(x > y, y, x) }
            t("ulong(as_type<uint2>(x).yx.x)") { x, _, _ in ulong(uint(x >> 32)) }
            t("as_type<ulong>(float2(float(x), float(long(y))))") { x, y, _ in ulong(uint(bitsOf: float(x))) | ulong(uint(bitsOf: float(long(y)))) << 32 }
        }
    }
    /// The M4 counts too many of them if the same number is compared, and is only asked about 32 bits.
    @Test func onesOfFewBits() throws {
        let numbers = Self.numbers(256) { $0 }
        func counts<S: HostInteger & FixedWidthInteger>(_ type: S.Type) throws {
            let s = Shader.kernel("ones") { p in
                let from = p.reads(uint.self), to = p.writes(uint.self, each: 2), a = Value<S>(from[p.index]), b = Value<S>(from[p.index ^ 1])
                to[p.own, 0] = uint(popcount(a)); to[p.own, 1] = uint(select(a < b, b, a))
            }
            let out = try Machine.shared.run(s, threads: numbers.count, [.buffer(numbers), .buffer([UInt32](repeating: 0, count: 2 * numbers.count))])[1]
            #expect(numbers.indices.allSatisfy { out[2 * $0] == UInt32(S(truncatingIfNeeded: numbers[$0]).nonzeroBitCount) }, "\(S.self)")
        }
        try counts(Int8.self); try counts(UInt8.self); try counts(Int16.self); try counts(UInt16.self); try counts(Int32.self); try counts(UInt64.self)
    }
    @Test func packing() throws {
        let numbers = Self.numbers(600) { (Float($0 % 20001) / 8000 - 1.25).bitPattern }
        try rows("packs", float4.self, "float4", numbers, words: 4, isSame: ==) { t in
            t("as_type<float4>(uint4(pack_float_to_unorm4x8(x), pack_float_to_snorm4x8(x), pack_float_to_srgb_unorm4x8(x), pack_float_to_unorm10a2(x)))") { x, _, _ in float4(bitsOf: uint4(pack(x, .unorm4x8), pack(x, .snorm4x8), pack(x, .srgb4x8), pack(x, .unorm10a2))) }
            t("as_type<float4>(uint4(pack_float_to_snorm10a2(x), pack_float_to_unorm2x16(x.xy), pack_float_to_snorm2x16(x.xy), pack_float_to_unorm565(x.xyz)))") { x, _, _ in float4(bitsOf: uint4(pack(x, .snorm10a2), pack(x.xy, .unorm2x16), pack(x.xy, .snorm2x16), uint(pack(x.xyz, .unorm565)))) }
            t("as_type<float4>(uint4(pack_half_to_unorm4x8(half4(x)), pack_half_to_srgb_unorm4x8(half4(x)), 0, 0))") { x, _, _ in float4(bitsOf: uint4(pack(half4(x), .unorm4x8), pack(half4(x), .srgb4x8), 0, 0)) }
        }
        try rows("unpacks", float4.self, "float4", Self.numbers(600) { $0 }, words: 4, isSame: Self.near) { t in
            t("unpack_unorm4x8_to_float(as_type<uint4>(x).x)") { x, _, _ in unpack(uint4(bitsOf: x).x, .unorm4x8) }
            t("unpack_snorm4x8_to_float(as_type<uint4>(x).x)") { x, _, _ in unpack(uint4(bitsOf: x).x, .snorm4x8) }
            t("unpack_unorm4x8_srgb_to_float(as_type<uint4>(x).x)") { x, _, _ in unpack(uint4(bitsOf: x).x, .srgb4x8) }
            t("unpack_unorm10a2_to_float(as_type<uint4>(x).x)") { x, _, _ in unpack(uint4(bitsOf: x).x, .unorm10a2) }
            t("unpack_snorm10a2_to_float(as_type<uint4>(x).x)") { x, _, _ in unpack(uint4(bitsOf: x).x, .snorm10a2) }
            t("float4(unpack_unorm565_to_float(ushort(as_type<uint4>(x).x)), 0)") { x, _, _ in float4(unpack(ushort(uint4(bitsOf: x).x), .unorm565), 0) }
            t("float4(unpack_unorm2x16_to_float(as_type<uint4>(x).x), unpack_snorm2x16_to_float(as_type<uint4>(x).y))") { x, _, _ in float4(unpack(uint4(bitsOf: x).x, .unorm2x16), unpack(uint4(bitsOf: x).y, .snorm2x16)) }
            t("float4(unpack_unorm4x8_srgb_to_half(as_type<uint4>(x).x))") { x, _, _ in float4(unpack(uint4(bitsOf: x).x, .srgb4x8, as: half4.self)) }
        }
    }
    /// Numbers that are kept as `bfloat`, and worked out as `float`.
    @Test func shortNumbers() throws {
        try rows("brain", float4.self, "float4", Self.numbers(600) { (Float($0 % 20001) / 2500 - 4).bitPattern }, words: 4, isSame: ==) { t in
            t("float4(bfloat4(x))") { x, _, _ in float4(bfloat4(x)) }
            t("float4(bfloat4(x) * bfloat4(y) + bfloat4(z))") { x, y, z in float4(bfloat4(x) * bfloat4(y) + bfloat4(z)) }
            t("float4(bfloat4(sin(float4(bfloat4(x)))))") { x, _, _ in float4(sin(bfloat4(x))) }
            t("float4(half4(bfloat4(x)))") { x, _, _ in float4(half4(bfloat4(x))) }
            t("float4(bfloat4(half4(x)))") { x, _, _ in float4(bfloat4(half4(x))) }
            t("float4(int4(bfloat4(x)))") { x, _, _ in float4(int4(bfloat4(x))) }
            t("float4(bfloat4(int4(x)))") { x, _, _ in float4(bfloat4(int4(x))) }
            t("float4(bfloat4(max(float4(bfloat4(x)), float4(bfloat4(y)))))") { x, y, _ in float4(max(bfloat4(x), bfloat4(y))) }
        }
        #expect(BFloat16(Float(1)).bitPattern == 0x3F80 && Float(BFloat16(Float.pi)) == 3.140625 && BFloat16(Float.nan).bitPattern & 0x7FFF > 0x7F80)
    }
    /// What the threads of a SIMD group, and the four of a square, do together.
    @Test func together() throws {
        let numbers = Self.numbers(128) { $0 % 1000 }, fractions = numbers.map { Float($0) / 100 }
        let s = Shader.kernel("together", group: 64) { p in
            let n = p.reads(uint.self), f = p.reads(float.self), out = p.writes(uint.self, each: 48), i = p.index, x = n[i], y = f[i], odd = x % 2 == 1
            func both<B: ThreadBand>(_ b: B.Type, _ at: Int) {
                let w: [uint] = [b.sum(x), b.product(x), b.min(x), b.max(x), b.and(x), b.or(x), b.xor(x), b.sumBefore(x), b.sumUpTo(x), b.productBefore(x), b.productUpTo(x), b.first(x), b.value(of: x, onLane: ushort(p.simdLane & 3 ^ 1)), b.value(of: x, onLane: 2),
                                 b.value(of: x, ahead: 1, wraps: true), b.value(of: x, behind: 1, wraps: true), b.value(of: x, ahead: 1, then: x + 5), b.value(of: x, behind: 1, after: x + 6), b.value(of: x, acrossBits: 3), uint(b.any(odd)) | uint(b.all(odd)) << 1 | uint(b.isFirst) << 2 | uint(b.isHelper) << 3,
                                 uint(b.lanes(where: odd)), uint(b.lanes), uint(bitsOf: b.sum(y)), uint(bitsOf: b.max(y))]
                for (k, x) in w.enumerated() { out[p.own, uint(at + k)] = x }
            }
            both(SIMDGroup.self, 0); both(QuadGroup.self, 24)
        }
        func lines(_ b: String, _ at: Int, _ mask: String) -> String {
            ["\(b)_sum(x)", "\(b)_product(x)", "\(b)_min(x)", "\(b)_max(x)", "\(b)_and(x)", "\(b)_or(x)", "\(b)_xor(x)", "\(b)_prefix_exclusive_sum(x)", "\(b)_prefix_inclusive_sum(x)", "\(b)_prefix_exclusive_product(x)", "\(b)_prefix_inclusive_product(x)",
             "\(b)_broadcast_first(x)", "\(b)_shuffle(x, ushort(l & 3 ^ 1))", "\(b)_broadcast(x, 2)", "\(b)_shuffle_rotate_down(x, 1)", "\(b)_shuffle_rotate_up(x, 1)", "\(b)_shuffle_and_fill_down(x, x + 5, 1)", "\(b)_shuffle_and_fill_up(x, x + 6, 1)", "\(b)_shuffle_xor(x, 3)",
             "uint(\(b)_any(odd)) | uint(\(b)_all(odd)) << 1 | uint(\(b)_is_first()) << 2", "uint((\(mask))\(b)_ballot(odd))", "uint((\(mask))\(b)_active_threads_mask())", "as_type<uint>(\(b)_sum(y))", "as_type<uint>(\(b)_max(y))"]
                .enumerated().map { "a.out[i * 48 + \(at + $0)] = \($1);" }.joined(separator: "\n")
        }
        let source = """
            struct A { const device uint* n; uint c; const device float* f; uint c2; device uint* out; uint c3; };
            kernel void together(constant A& a [[buffer(0)]], uint i [[thread_position_in_grid]], uint l [[thread_index_in_simdgroup]]) { uint x = a.n[i]; float y = a.f[i]; bool odd = x % 2 == 1;
            \(lines("simd", 0, "simd_vote::vote_t"))
            \(lines("quad", 24, "quad_vote::vote_t")) }
            """
        let (ours, theirs) = try Self.compare("together", s, source, threads: 128, group: 64, [.buffer(numbers), floats(fractions), .buffer([UInt32](repeating: 7, count: 128 * 48))])
        for k in 0..<48 { #expect((0..<128).allSatisfy { ours[2][$0 * 48 + k] == theirs[2][$0 * 48 + k] }, "\(k): \(ours[2][k]), not \(theirs[2][k])") }
    }
    @Test func curves() throws {
        try rows("curves", float4.self, "float4", Self.numbers(600) { (Float($0 % 20001) / 20000).bitPattern }, words: 4, isSame: { a, b in let x = Float(bitPattern: a), y = Float(bitPattern: b); return Swift.abs(x - y) < 3e-5 }) { t in
            t("bezier(x.x, x, y, z)") { x, y, z in Curve.bezier(x, y, z).at(x.x) }
            t("bezier(x.x, x, y, z, x.wzyx)") { x, y, z in Curve.bezier(x, y, z, x[3, 2, 1, 0]).at(x.x) }
            t("bezier_derivative(x.x, x, y, z, x.wzyx)") { x, y, z in Curve.bezier(x, y, z, x[3, 2, 1, 0]).slope.at(x.x) }
            t("bezier_second_derivative(x.x, x, y, z, x.wzyx)") { x, y, z in Curve.bezier(x, y, z, x[3, 2, 1, 0]).slope.slope.at(x.x) }
            t("bspline(x.x, x, y, z)") { x, y, z in Curve.spline(x, y, z).at(x.x) }
            t("bspline(x.x, x, y, z, x.wzyx)") { x, y, z in Curve.spline(x, y, z, x[3, 2, 1, 0]).at(x.x) }
            t("bspline_derivative(x.x, x, y, z, x.wzyx)") { x, y, z in Curve.spline(x, y, z, x[3, 2, 1, 0]).slope.at(x.x) }
            t("catmull_rom(x.x, x, y, z, x.wzyx)") { x, y, z in Curve.through(x, y, z, x[3, 2, 1, 0]).at(x.x) }
            t("hermite(x.x, x, y, z, x.wzyx)") { x, y, z in Curve.going(from: x, at: z, to: y, at: x[3, 2, 1, 0]).at(x.x) }
            t("hermite_derivative(x.x, x, y, z, x.wzyx)") { x, y, z in Curve.going(from: x, at: z, to: y, at: x[3, 2, 1, 0]).slope.at(x.x) }
        }
    }
    /// Small matrices of every size, and those that the host has in its structs.
    @Test func matrices() throws {
        try rows("matrices", float4.self, "float4", Self.numbers(600) { (Float($0 % 20001) / 2500 - 4).bitPattern }, words: 4, isSame: { a, b in let x = Float(bitPattern: a), y = Float(bitPattern: b); return Swift.abs(x - y) <= Swift.max(Swift.abs(y), 1) * 2e-4 }) { t in
            t("float4x4(x, y, z, x + y) * z") { x, y, z in float4x4(x, y, z, x + y) * z }
            t("z * float4x4(x, y, z, x + y)") { x, y, z in z * float4x4(x, y, z, x + y) }
            t("float4(float4x3(x.xyz, y.xyz, z.xyz, x.yzw) * y, 1)") { x, y, z in float4(float4x3(x.xyz, y.xyz, z.xyz, x[1, 2, 3]) * y, 1) }
            t("x.xyz * float4x3(x.xyz, y.xyz, z.xyz, x.yzw)") { x, y, z in x.xyz * float4x3(x.xyz, y.xyz, z.xyz, x[1, 2, 3]) }
            t("(float2x4(x, y) * float3x2(x.xy, y.xy, z.xy))[2]") { x, y, z in (float2x4(x, y) * float3x2(x.xy, y.xy, z.xy))[2] }
            t("(transpose(float3x4(x, y, z)) * float2x4(y, x))[1].xyzz") { x, y, z in let v = (float3x4(x, y, z).transposed * float2x4(y, x))[1]; return float4(v, v.z) }
            t("float4(determinant(float2x2(x.xy, y.xy)), determinant(float3x3(x.xyz, y.xyz, z.xyz)), determinant(float4x4(x, y, z, x.wzyx)), 0)") { x, y, z in
                float4(determinant(float2x2(x.xy, y.xy)), determinant(float3x3(x.xyz, y.xyz, z.xyz)), determinant(float4x4(x, y, z, x[3, 2, 1, 0])), 0)
            }
            t("(2.0f * float4x4(x, y, z, x) - float4x4(3) + -1.0f * float4x4(y, y, y, z))[3]") { x, y, z in let a = 2 * float4x4(x, y, z, x), b = a - float4x4(diagonal: 3); return (b + -float4x4(y, y, y, z))[3] }
        }
        struct Thing: BitwiseCopyable { var name: UInt32, turn: InlineArray<4, SIMD4<Float>>, weights: InlineArray<3, Float>, parts: InlineArray<2, Part> }
        struct Part: BitwiseCopyable { var a: UInt16, b: Float }
        let s = Shader.kernel("stored") { p in
            let all = p.reads(of: Thing.self), out = p.writes(float4.self), one = all[1 as uint], m = float4x4(one.turn)
            out[p.own] = m * [1, 10, 100, 1000] + float4(one.weights[p.index + 1], float(one.weights.count), one.parts[uint(1)].b, one.weights[9])
        }
        var words = [Float](repeating: 0, count: 2 * 112 / 4)
        for i in 0..<16 { words[28 + 4 + i] = Float(i) }
        words[28 + 20] = 0.25; words[28 + 21] = 0.5; words[28 + 22] = 0.75; words[28 + 26] = 0.125
        #expect(MemoryLayout<Thing>.stride == 112)
        let out = try Machine.shared.run(s, threads: 1, [floats(words), floats([0, 0, 0, 0])])[1].floats
        let want: [Float] = [12840.5, 13954, 15062.125, 16173.75]
        #expect(out == want)
    }
    /// Matrices of a SIMD group whose rows are as far apart as the host says, and with rows and columns exchanged.
    @Test func turnedMatrices() throws {
        let s = Shader.kernel("turned", group: 64) { p in
            let a = p.reads(float.self), row = p.value(uint.self), out = p.shares(float.self)
            out.setMatrix(a.matrix(at: 3, row: row), at: 0, row: 8); out.setMatrix(a.matrix(at: 3, row: row, transposed: true), at: 64, row: 8)
            out.setMatrix(a.matrix(at: 3, row: 11), at: 128, row: row, transposed: true)
        }
        let a = (0..<200).map(Float.init), out = try Machine.shared.run(s, threads: 64, [floats(a), number(11), floats([Float](repeating: -1, count: 256))])[1].floats
        for r in 0..<8 { for c in 0..<8 { let x = a[3 + r * 11 + c]; #expect([out[r * 8 + c], out[64 + c * 8 + r], out[128 + c * 11 + r]] == [x, x, x]) } }
    }
    /// Places that are near each other get numbers that are, and come back from there.
    @Test func interleaved() throws {
        let s = Shader.kernel("interleaved") { p in
            let out = p.writes(uint.self, each: 3), x = p.index * 1021 % 65536, y = p.index * 77 % 65536, n = interleave(x, y), back = deinterleave(n)
            out[p.own, 0] = n; out[p.own, 1] = uint(all(back == uint2(x, y))); out[p.own, 2] = interleave(x & 1023, y & 1023, p.index)
        }
        let out = try Machine.shared.run(s, threads: 64, [.buffer([UInt32](repeating: 0, count: 192))])[0]
        for i in 0..<64 as Range<UInt32> {
            func spread(_ x: UInt32, _ step: UInt32) -> UInt32 { (0..<16 as Range<UInt32>).reduce(0) { $0 | (x >> $1 & 1) << ($1 * step) } }
            let (x, y) = (i * 1021 % 65536, i * 77 % 65536)
            #expect(out[Int(i) * 3] == spread(x, 2) | spread(y, 2) << 1 && out[Int(i) * 3 + 1] == 1)
            #expect(out[Int(i) * 3 + 2] == spread(x & 1023, 3) | spread(y & 1023, 3) << 1 | spread(i, 3) << 2)
        }
    }
}
