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
                let isRight = abs(o[0]) < 1e-5 * max(1, abs(o[2]), abs(o[4])) && abs(o[1] - o[2]) < 4e-3 * max(1, abs(o[2])) && abs(o[3] - o[4]) < 4e-3 * max(1, abs(o[4]))
                if !isRight { Issue.record("\(f.0) at \(x), \(Self.samples[Self.samples.count - 1 - j]): \(o)"); break }
            }
        }
        // The same by going along with the numbers, each in a direction of its own.
        let along: [Float] = Self.samples.indices.map { Float($0 * 7 % 5) - 1.7 }, n = Self.samples.count, zeros = [Float](repeating: 0, count: n * all.count)
        let (both, _) = Shader.kernel("values") { p in
            let x = p.reads(float.self), y = p.writes(float.self, each: all.count), a = x[p.index], b = x[x.count - 1 - p.index]
            for (i, f) in all.enumerated() { y[p.own, uint(i)] = f.1(a, b) }
        }.following([0])
        let changes = try Machine.shared.run(both, threads: n, [floats(Self.samples), floats(zeros), floats(along), floats(zeros)])[3].floats
        for (i, f) in all.enumerated() {
            for j in 0..<n {
                let o = out[(j * all.count + i) * 5..<(j * all.count + i) * 5 + 5].map { $0 }, expected = o[1] * along[j] + o[3] * along[n - 1 - j]
                if abs(changes[j * all.count + i] - expected) > 1e-4 * max(1, abs(o[1]), abs(o[3])) { Issue.record("\(f.0), followed at \(j): \(changes[j * all.count + i]), and not \(expected)"); break }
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
            f("pow", { pow($0 * $0 + 1, $1 * 0.3) + powr($1 * $1 + 1, 1.5) }), f("square", { a, _ in pow(a, 2) }), f("special", { erf($0 * 0.3) + erfc($1 * 0.2) + inverseErf(tanh($0 * 0.2)) + expm1($1 * 0.1) + log1p($0 * $0) + logAddExp($0, $1) }), f("sqrt", { sqrt($0 * $0 + 1) + rsqrt($1 * $1 + 1) }), f("sincos", { let (s, c) = sincos($0); return s * c * $1 }),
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

    // MARK: Branches and loops

    @Sendable private static func choice(_ a: float, _ b: float) -> float { If(a * b > 0.3) { a * b } else: { sin(a) + b } }
    /// The root of what is below zero isn't a number, and neither would its slope be.
    @Sendable private static func safe(_ a: float, _ b: float) -> float { If(a > 0.01) { sqrt(a) * b } else: { b * 2 } }
    @Sendable private static func inner(_ a: float, _ b: float) -> float {
        @Local var x = a * 2
        If(b > 0.05) { x = x * b; If(a > 0.05) { x += a * a } } else: { x = b }
        return x * x + a
    }
    @Sendable private static func sum(_ a: float, _ b: float) -> float {
        @Local var x: float = 0
        For(0..<5) { i in x = x * 0.5 + a * float(i) * b }
        return x
    }
    @Sendable private static func root(_ a: float, _ b: float) -> float {
        let y = a * a + 1
        @Local var x = y
        @Local var n: uint = 0
        While(n < 12) { x = 0.5 * (x + y / x); n += 1 }
        return x * b
    }
    /// Two values that change each other, in a loop in a loop that is left early.
    @Sendable private static func turns(_ a: float, _ b: float) -> float {
        @Local var v = float2(a, b)
        For(0..<4) { i in
            For(0..<4) { k in
                If(k > i) { Break() }
                If(k == 1) { Continue() }
                v = float2(v.y * 0.7, v.x - v.y * 0.3)
            }
            v.x = v.x + a * 0.1
        }
        return v.x * v.y + dot(v, float2(1, a))
    }
    @Sendable private static func given(_ a: float, _ b: float) -> float {
        Function { give in
            let c = a * b
            If(c > 0.31) { give(c * c) }
            For(0..<3) { i in If(a * float(i) > 1.07) { give(a * float(i) + b) } }
            give(b * b * a)
        }
    }
    @Sendable private static func nearest(_ a: float, _ b: float) -> float {
        let places: Reads<SIMD2<Float>> = [[1, 2], [-2, 0.3], [0.5, -3]]
        @Local var best: float = 1e9
        For(0..<places.count) { i in let d = length(float2(a, b) - places[i]) - 0.5; If(d < best) { best = d } }
        return best
    }
    @Test func branches() throws { try check([f("choice", Self.choice), f("safe", Self.safe), f("inner", Self.inner), f("given", Self.given)]) }
    @Test func loops() throws { try check([f("sum", Self.sum), f("root", Self.root), f("turns", Self.turns), f("nearest", Self.nearest), f("both", { Self.sum($0, $1) * Self.choice($0, $1) + Self.sum($1, 1) })]) }
    /// As often as only the GPU knows, and inside of a loop that isn't over.
    @Test func often() throws {
        let s = Shader.kernel("often") { p in
            let y = p.writes(float.self, each: 3), n = p.index % 9, x = float(p.index) * 0.01 + 0.8
            @Sendable func power(_ x: float) -> float { @Local var y: float = 1; For(0..<n) { _ in y *= x }; return y }
            y[p.own, 0] = withGradient(at: x, power).gradient
            y[p.own, 1] = withGradient(at: x) { withGradient(at: $0, power).gradient }.gradient
            @Local var all: float = 0
            For(0..<n) { i in all += withGradient(at: x) { $0 * power($0) * float(i) }.gradient }
            y[p.own, 2] = all
        }
        let out = try Machine.shared.run(s, threads: 40, [floats([Float](repeating: 1, count: 120))])[0].floats
        func power(_ x: Float, _ n: Int) -> Float { n < 0 ? 0 : (0..<n).reduce(1) { y, _ in y * x } }
        for i in 0..<40 {
            let n = i % 9, x = Float(i) * 0.01 + 0.8, once = Float(n) * power(x, n - 1), twice = Float(n * (n - 1)) * power(x, n - 2)
            let wanted = [once, twice, Float(n + 1) * power(x, n) * Float(n * (n - 1) / 2)]
            for k in 0..<3 where abs(out[3 * i + k] - wanted[k]) > 1e-4 * max(1, abs(wanted[k])) { Issue.record("\(out[(3 * i)..<(3 * i + 3)]) and not \(wanted) for \(n) times \(x)"); return }
        }
    }

    // MARK: Ways of one's own

    @Sendable private static func softplus(_ a: float, _ b: float) -> float {
        let p = 1 / (1 + exp(-a)), y = withGradient(of: log(1 + exp(a)), to: a) { $0 * p }
        return y * b
    }
    @Sendable private static func product(_ a: float, _ b: float) -> float { let y = withGradient(of: a * b, to: a, b) { ($0 * b, $0 * a) }; return y + a }
    @Sendable private static func squares(_ a: float, _ b: float) -> float {
        let v = float2(a, b), y = withGradient(of: v * v, to: v) { 2 * $0 * v }
        return dot(y, float2(1, b))
    }
    @Test func own() throws {
        try check([f("softplus", Self.softplus), f("product", Self.product), f("squares", Self.squares)])
        @Sendable func rounded(_ x: float) -> float { let y = withGradient(of: round(x), to: x) { $0 }; return y * 3 }
        @Sendable func clipped(_ x: float) -> float { let y = withGradient(of: x, to: x) { clamp($0, -1, 1) }; return y * withoutGradient(x) * 100 }
        /// Its slope wouldn't be a number without this.
        @Sendable func large(_ x: float) -> float { withGradient(of: log(1 + exp(x)), to: x) { $0 / (1 + exp(-x)) } }
        @Sendable func small(_ x: float) -> float { let y = withGradient(of: half(x), to: x) { $0 * 4 }; return float(y) * 1e-9 }
        let s = Shader.kernel("own") { p in
            let y = p.writes(float.self, each: 5), x = float(p.index) * 0.3 - 2, far = x * 100
            y[p.own, 0] = withGradient(at: x, rounded).gradient
            y[p.own, 1] = withGradient(at: x, clipped).gradient
            y[p.own, 2] = withGradient(at: far, large).gradient - 1 / (1 + exp(-far))
            y[p.own, 3] = withGradient(at: x) { withGradient(of: float(7), to: $0) { $0 * 2 } }.gradient
            y[p.own, 4] = withGradient(at: x, small).gradient * 1e9
        }
        let out = try Machine.shared.run(s, threads: 16, [floats([Float](repeating: 9, count: 80))])[0].floats
        for i in 0..<16 {
            let x = Float(i) * 0.3 - 2, o = out[(5 * i)..<(5 * i + 5)].map { $0 }, slope = min(max(x * 100, -1), 1)
            if o[0] != 3 || abs(o[1] - slope) > 1e-4 || !(abs(o[2]) < 1e-6) || o[3] != 2 || abs(o[4] - 4) > 1e-5 { Issue.record("\(o) at \(x)"); return }
        }
    }
}
