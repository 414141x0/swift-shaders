import Shaders
import Testing

/// Slopes, compared with how much functions change when their numbers do.
@Suite struct GradientTests {
    typealias Two = @Sendable (float, float) -> float
    private func f(_ name: String, _ body: @escaping Two) -> (String, Two) { (name, body) }
    private static let samples: [Float] = (0..<61).map { Float($0) * 0.1337 - 4.071 }

    /// What is wrong with the slopes of some functions of two numbers.
    private func check(_ all: [(String, Two)]) throws {
        let s = Shader.kernel("slopes") { p in
            let x = p.reads(float.self), y = p.writes(float.self, each: 5 * all.count), a = x[p.index], b = x[x.count - 1 - p.index], h = float(1 / 128.0)
            for (i, f) in all.enumerated() {
                let (value, slopes) = withGradient(at: a, b, f.1), n = uint(5 * i)
                y[p.own, n] = value - f.1(a, b)
                y[p.own, n + 1] = slopes.0; y[p.own, n + 2] = (f.1(a + h, b) - f.1(a - h, b)) * 64
                y[p.own, n + 3] = slopes.1; y[p.own, n + 4] = (f.1(a, b + h) - f.1(a, b - h)) * 64
            }
        }
        let out = try Machine.shared.run(s, threads: Self.samples.count, [floats(Self.samples), floats([Float](repeating: 0, count: Self.samples.count * all.count * 5))])[1].floats
        for (i, f) in all.enumerated() {
            for (j, x) in Self.samples.enumerated() {
                let o = out[(j * all.count + i) * 5..<(j * all.count + i) * 5 + 5].map { $0 }
                let isRight = abs(o[0]) < 1e-5 && abs(o[1] - o[2]) < 4e-3 * max(1, abs(o[2])) && abs(o[3] - o[4]) < 4e-3 * max(1, abs(o[4]))
                if !isRight { Issue.record("\(f.0) at \(x), \(Self.samples[Self.samples.count - 1 - j]): \(o)"); break }
            }
        }
    }

    @Test func arithmetic() throws {
        try check([
            f("+", { $0 + 2 * $1 }), f("-", { $0 - $1 }), f("*", { $0 * $1 * $0 }), f("/", { $0 / ($1 * $1 + 1) }), f("minus", { a, _ in -a * 3 }), f("select", { select($0 * $0 > 2.3, $0 * $1, $1 - $0) }),
            f("fma", { fma($0, $1, $0) }), f("mix", { mix($0, $1, $0 * $1) }), f("nothing", { _, _ in 3 }), f("one of them", { a, _ in a * a }), f("itself", { a, _ in a }), f("steps", { a, b in floor(a * 0 + 1.5) * b }),
            f("bfloat", { a, _ in float(bfloat(a * 0) * 2) + a }),
            f("without", { a, b in let c = withoutGradient(a); return c * b - c * b + a }), f("twice", { let y = $0 * $1; return y * y + y }),
        ])
    }
    @Test func functions() throws {
        try check([
            f("sin", { sin($0) * cos($1) }), f("tan", { tan($0 * 0.25) + tan($1 * 0.2) }), f("arcs", { asin($0 * 0.2) + acos($1 * 0.2) + atan($0) }), f("atan2", { atan2($0, $1 * $1 + 1) }),
            f("sinh", { sinh($0 * 0.5) + cosh($1 * 0.5) }), f("tanh", { tanh($0) * tanh($1) }), f("arches", { asinh($0) + acosh($1 * $1 + 1.5) + atanh($0 * 0.2) }),
            f("turns", { sinpi($0 * 0.25) + cospi($1 * 0.25) + tanpi($0 * 0.05) }), f("exp", { exp($0 * 0.5) + exp2($1 * 0.5) + exp10($0 * 0.1) }), f("log", { log($0 * $0 + 1) + log2($1 * $1 + 1) + log10($0 * $0 + 2) }),
            f("pow", { pow($0 * $0 + 1, $1 * 0.3) + powr($1 * $1 + 1, 1.5) }), f("square", { a, _ in pow(a, 2) }), f("sqrt", { sqrt($0 * $0 + 1) + rsqrt($1 * $1 + 1) }), f("sincos", { let (s, c) = sincos($0); return s * c * $1 }),
            f("ldexp", { a, b in ldexp(a, 3) * 0.125 + b }), f("fmod", { a, _ in fmod(a * 0.1, 7) }), f("softplus", { a, b in log(1 + exp(-abs(a * a + 1))) + b }),
        ])
    }
    /// At corners both sides have a slope of their own; so there is none of them among these numbers.
    @Test func corners() throws {
        try check([
            f("min", { min($0 + 0.011, $1) }), f("max", { max($0 + 0.011, $1) }), f("relu", { max($0 + 0.011, 0) + min($1 - 0.013, 2) }), f("abs", { abs($0 + 0.011) * $1 }), f("clamp", { clamp($0 + 0.011, -1.03, 1.01) * $1 }),
            f("saturate", { saturate($0 * 0.5 + 0.011) + $1 }), f("three", { min($0 + 0.011, $1, 0.52) + max($0 + 0.011, $1, 0.52) * 2 + median($0 + 0.011, $1, 0.52) * 5 }),
        ])
    }
    @Sendable private static func lanes(_ a: float, _ b: float) -> float { let v = float4(a, b, a * b, 1); return v.x * v.z + v.y * v.w }
    @Sendable private static func order(_ a: float, _ b: float) -> float { let v = float4(a, b, a * b, 1), w = float4(v.yx, v.zw) * float4(b, a, 2, 1); return w.x + w.y + w.z }
    @Test func vectors() throws {
        try check([
            f("dot", { let v = float3($0, $1, 2); return dot(v, v) }), f("length", { length(float2($0, $1 + 7)) }), f("lanes", Self.lanes), f("order", Self.order),
            f("repeated", { a, b in let v: float3 = float3(repeating: a) * float3(1, 2, 3); return v.z + b }), f("normalize", { normalize(float3($0, $1, 3)).x }),
            f("cross", { cross(float3($0, $1, 1), float3(1, $0, $1)).z }), f("reflect", { reflect(float2($0, $1), float2(0.6, 0.8)).y }),
        ])
        // The way out of a sphere is the way from its middle.
        let s = Shader.kernel("normals") { p in
            let y = p.writes(float.self), x = float3(float(p.index) - 7.5, 2, -1.5), middle = float3(0.5, 0, 0)
            let normal = withGradient(at: x) { length($0 - middle) - 2 }.gradient
            y[p.own] = distance(normal, normalize(x - middle))
        }
        #expect(try Machine.shared.run(s, threads: 16, [floats([Float](repeating: 1, count: 16))])[0].floats.allSatisfy { $0 < 1e-6 })
    }
    /// Those of small numbers are as precise as those of large ones.
    @Test func halves() throws {
        let s = Shader.kernel("halves") { p in
            let y = p.writes(float.self, each: 3), x = half(float(p.index) * 0.25 + 0.25)
            let (value, slope) = withGradient(at: x) { float($0 * $0) * 1e-9 }
            y[p.own, 0] = value; y[p.own, 1] = float(slope)
            y[p.own, 2] = withGradient(at: float(x)) { float(half($0) * half($0)) * 1e-9 }.gradient * 1e9
        }
        let out = try Machine.shared.run(s, threads: 8, [floats([Float](repeating: 1, count: 24))])[0].floats
        for i in 0..<8 { #expect(abs(out[3 * i + 2] - Float(i + 1) * 0.5) < 1e-5) }
    }
}
