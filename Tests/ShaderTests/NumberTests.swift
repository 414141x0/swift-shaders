import Foundation
import Shaders
import Testing

private func reversed(_ x: UInt32) -> UInt32 { (0..<32).reduce(0) { $0 | (x >> UInt32($1) & 1) << UInt32(31 - $1) } }
private let samples: [Float] = (0..<64).map { Float($0) * 0.37 - 9.3 } + [0, 1, -1, 0.5, 2, 1e-3, 100, -100]

@Suite struct NumberTests {
    /// One kernel for all functions of one number, and one for those of two: compared with what the CPU says.
    @Test func functionsOfOne() throws {
        let all: [(String, @Sendable (float) -> float, @Sendable (Float) -> Float)] = [
            ("sin", { Shaders.sin($0) }, { Foundation.sin($0) }), ("cos", { Shaders.cos($0) }, { Foundation.cos($0) }), ("tan", { Shaders.tan($0) }, { Foundation.tan($0) }),
            ("asin", { Shaders.asin(fract($0)) }, { Foundation.asin($0 - $0.rounded(.down)) }), ("acos", { Shaders.acos(fract($0)) }, { Foundation.acos($0 - $0.rounded(.down)) }), ("atan", { Shaders.atan($0) }, { Foundation.atan($0) }),
            ("sinh", { Shaders.sinh(clamp($0, -3, 3)) }, { Foundation.sinh(Swift.min(Swift.max($0, -3), 3)) }), ("cosh", { Shaders.cosh(clamp($0, -3, 3)) }, { Foundation.cosh(Swift.min(Swift.max($0, -3), 3)) }), ("tanh", { Shaders.tanh($0) }, { Foundation.tanh($0) }),
            ("exp", { Shaders.exp(min($0, 9)) }, { Foundation.exp(Swift.min($0, 9)) }), ("exp2", { Shaders.exp2(min($0, 9)) }, { Foundation.exp2(Swift.min($0, 9)) }), ("exp10", { exp10(min($0, 4)) }, { Foundation.pow(10, Swift.min($0, 4)) }),
            ("log", { Shaders.log(abs($0) + 0.1) }, { Foundation.log(Swift.abs($0) + 0.1) }), ("log2", { Shaders.log2(abs($0) + 0.1) }, { Foundation.log2(Swift.abs($0) + 0.1) }), ("log10", { Shaders.log10(abs($0) + 0.1) }, { Foundation.log10(Swift.abs($0) + 0.1) }),
            ("sqrt", { Shaders.sqrt(abs($0)) }, { Swift.abs($0).squareRoot() }), ("rsqrt", { rsqrt(abs($0) + 1) }, { 1 / (Swift.abs($0) + 1).squareRoot() }),
            ("floor", { Shaders.floor($0) }, { $0.rounded(.down) }), ("ceil", { Shaders.ceil($0) }, { $0.rounded(.up) }), ("round", { Shaders.round($0) }, { $0.rounded() }), ("rint", { Shaders.rint($0) }, { $0.rounded(.toNearestOrEven) }), ("trunc", { Shaders.trunc($0) }, { $0.rounded(.towardZero) }),
            ("fract", { fract($0) }, { $0 - $0.rounded(.down) }), ("abs", { Shaders.abs($0) }, { Swift.abs($0) }), ("saturate", { saturate($0) }, { Swift.min(Swift.max($0, 0), 1) }), ("sign", { Shaders.sign($0) }, { $0 > 0 ? 1 : $0 < 0 ? -1 : 0 }),
            ("step", { step(0.5, $0) }, { $0 < 0.5 ? 0 : 1 }), ("smoothstep", { smoothstep(-2, 3, $0) }, { let t = Swift.min(Swift.max(($0 + 2) / 5, 0), 1); return t * t * (3 - 2 * t) }),
            ("minus", { -$0 }, { -$0 }), ("half", { float(half($0)) }, { Float(Float16($0)) }), ("int", { float(int($0)) }, { Float(Int32($0)) }), ("uint", { float(uint(abs($0))) }, { Float(UInt32(Swift.abs($0))) }),
            ("bits", { float(bitsOf: uint(bitsOf: $0) ^ 0x8000_0000) }, { -$0 }), ("select", { select($0 > 0, $0, 7) }, { $0 > 0 ? $0 : 7 }), ("bool", { float($0 > 1 && !($0 > 5) || $0 < -6) }, { $0 > 1 && !($0 > 5) || $0 < -6 ? 1 : 0 }),
            ("halfsin", { x in float(precisely { Shaders.sin(half(x)) }) }, { Foundation.sin(Float(Float16($0))) }), ("halfpow", { float(pow(abs(half($0)) + 1, 1.5)) }, { Foundation.pow(Swift.abs($0) + 1, 1.5) }),
        ]
        let s = Shader.kernel("one") { p in
            let x = p.reads(float.self), y = p.writes(float.self, each: all.count)
            for (i, f) in all.enumerated() { y[p.own, uint(i)] = f.1(x[p.index]) }
        }
        let out = try Machine.shared.run(s, threads: samples.count, [floats(samples), floats([Float](repeating: 0, count: samples.count * all.count))])[1].floats
        for (j, x) in samples.enumerated() { for (i, f) in all.enumerated() {
            let want = f.2(x), got = out[j * all.count + i]
            #expect(abs(got - want) <= max(2e-3, abs(want) * (f.0.hasPrefix("half") || f.0 == "tan" ? 3e-3 : 2e-4)), "\(f.0)(\(x)) = \(got), not \(want)")
        } }
    }
    /// Those that are made of steps are right to a few steps of the last digit, also where one that is written as it stands would have none left.
    @Test func specialFunctions() throws {
        let all: [(String, @Sendable (float) -> float, @Sendable (Double) -> Double, ClosedRange<Double>)] = [
            ("expm1", { expm1($0) }, { Foundation.expm1($0) }, -20...80), ("log1p", { log1p($0) }, { Foundation.log1p($0) }, -0.99...1e6), ("erf", { erf($0) }, { Foundation.erf($0) }, -10...10), ("erfc", { erfc($0) }, { Foundation.erfc($0) }, -9...9),
            ("inverseErf", { inverseErf($0) }, { y in
                // Newton's way, from the tail where that is the exact one.
                var x = Foundation.sqrt(-Foundation.log1p(-y * y)) * 0.9 * (y < 0 ? -1 : 1)
                for _ in 0..<60 { let d = (abs(y) > 0.5 ? (y < 0 ? -1 : 1) * (Foundation.erfc(abs(x)) - (1 - abs(y))) : y - Foundation.erf(x)) / (2 / Double.pi.squareRoot() * Foundation.exp(-x * x)); x += d / max(1 - x * d, 0.5) }
                return x
            }, -0.9999999...0.9999999), ("logAddExp", { logAddExp($0, 1) }, { Foundation.log(Foundation.exp($0) + Foundation.exp(1)) }, -80...80),
        ]
        let small = (0..<40).flatMap { i in [-1, 1].map { $0 * Float(Foundation.pow(10, -Double(i) / 8)) } }, numbers = small + (0..<400).map { Float($0) * 0.05 - 10 } + [0, 15.5, 60, 1234, 1e6, -0.98]
        let s = Shader.kernel("special") { p in
            let x = p.reads(float.self), y = p.writes(float.self, each: all.count + 4)
            for (i, f) in all.enumerated() { y[p.own, uint(i)] = f.1(x[p.index]) }
            y[p.own, uint(all.count)] = float(erf(half(x[p.index])))
            y[p.own, uint(all.count + 1)] = erf(float2(1, x[p.index])).y
            y[p.own, uint(all.count + 2)] = inverseErf(select(p.index == 0, 1, select(p.index == 1, -1, 2)))
            y[p.own, uint(all.count + 3)] = logAddExp(-float.infinity, select(p.index == 0, -float.infinity, 3))
        }
        let n = all.count + 4, out = try Machine.shared.run(s, threads: numbers.count, [floats(numbers), floats([Float](repeating: 0, count: numbers.count * n))])[1].floats
        for (i, f) in all.enumerated() {
            var worst = 0.0, at = Float(0)
            for (j, x) in numbers.enumerated() where f.3.contains(Double(x)) {
                let want = f.2(Double(x)), off = abs(Double(out[j * n + i]) - want) / Double(Float(want).ulp)
                if !(off <= worst) { worst = off; at = x }
            }
            #expect(worst <= (f.0 == "logAddExp" ? 8 : 4.5), "\(f.0)(\(at)) is off by \(worst)")
        }
        for (j, x) in numbers.enumerated() where abs(x) < 100 { #expect(abs(out[j * n + all.count] - Foundation.erf(x)) < 2e-3); #expect(out[j * n + all.count + 1] == out[j * n + 2]) }
        #expect(out[all.count + 2] == .infinity && out[n + all.count + 2] == -.infinity && out[2 * n + all.count + 2].isNaN)
        #expect(out[all.count + 3] == -.infinity && out[n + all.count + 3] == 3)
    }
    @Test func functionsOfTwo() throws {
        let all: [(String, @Sendable (float, float) -> float, @Sendable (Float, Float) -> Float)] = [
            ("+", { $0 + $1 }, { $0 + $1 }), ("-", { $0 - $1 }, { $0 - $1 }), ("*", { $0 * $1 }, { $0 * $1 }), ("/", { $0 / ($1 + 20) }, { $0 / ($1 + 20) }), ("min", { min($0, $1) }, { Swift.min($0, $1) }), ("max", { max($0, $1) }, { Swift.max($0, $1) }),
            ("pow", { Shaders.pow(abs($0) + 0.1, clamp($1, -3, 3)) }, { Foundation.pow(Swift.abs($0) + 0.1, Swift.min(Swift.max($1, -3), 3)) }), ("atan2", { Shaders.atan2($0, $1) }, { Foundation.atan2($0, $1) }), ("fmod", { Shaders.fmod($0, $1 + 20) }, { Foundation.fmod($0, $1 + 20) }),
            ("fma", { Shaders.fma($0, $1, 3) }, { $0 * $1 + 3 }), ("mix", { mix($0, $1, 0.3) }, { $0 + ($1 - $0) * 0.3 }), ("==", { float($0 == $1) }, { $0 == $1 ? 1 : 0 }), ("!=", { float($0 != $1) }, { $0 != $1 ? 1 : 0 }), ("<=", { float($0 <= $1) }, { $0 <= $1 ? 1 : 0 }), (">=", { float($0 >= $1) }, { $0 >= $1 ? 1 : 0 }),
        ]
        let s = Shader.kernel("two") { p in
            let x = p.reads(float.self), y = p.writes(float.self, each: all.count), other = x[x.count - 1 - p.index]
            for (i, f) in all.enumerated() { y[p.own, uint(i)] = f.1(x[p.index], other) }
        }
        let out = try Machine.shared.run(s, threads: samples.count, [floats(samples), floats([Float](repeating: 0, count: samples.count * all.count))])[1].floats
        for (j, x) in samples.enumerated() { for (i, f) in all.enumerated() {
            let y = samples[samples.count - 1 - j], want = f.2(x, y), got = out[j * all.count + i]
            #expect(abs(got - want) <= max(1e-3, abs(want) * 3e-4), "\(x) \(f.0) \(y) = \(got), not \(want)")
        } }
    }
    @Test func wholeNumbers() throws {
        let all: [(String, @Sendable (int, int) -> int, @Sendable (Int32, Int32) -> Int32)] = [
            ("+", { $0 + $1 }, { $0 &+ $1 }), ("-", { $0 - $1 }, { $0 &- $1 }), ("*", { $0 * $1 }, { $0 &* $1 }), ("/", { $0 / $1 }, { $0 / ($1 == 0 ? 1 : $1) }), ("%", { $0 % $1 }, { $0 % ($1 == 0 ? 1 : $1) }),
            ("&", { $0 & $1 }, { $0 & $1 }), ("|", { $0 | $1 }, { $0 | $1 }), ("^", { $0 ^ $1 }, { $0 ^ $1 }), ("~", { ~$0 + $1 }, { ~$0 &+ $1 }), ("<<", { $0 << $1 }, { $0 &<< $1 }), (">>", { $0 >> $1 }, { $0 &>> $1 }), (">>>", { int(bitsOf: uint(bitsOf: $0) >> 3) + $1 }, { Int32(bitPattern: UInt32(bitPattern: $0) >> 3) &+ $1 }),
            ("abs", { abs($0) + $1 }, { Swift.abs($0) &+ $1 }), ("min", { min($0, $1) }, { Swift.min($0, $1) }), ("max", { max($0, $1) }, { Swift.max($0, $1) }), ("clamp", { clamp($0, -5, 5) + $1 }, { Swift.min(Swift.max($0, -5), 5) &+ $1 }),
            ("popcount", { popcount($0) + $1 }, { Int32($0.nonzeroBitCount) &+ $1 }), ("clz", { leadingZeros($0) + $1 }, { Int32($0.leadingZeroBitCount) &+ $1 }), ("ctz", { trailingZeros($0) + $1 }, { Int32($0.trailingZeroBitCount) &+ $1 }),
            ("high", { multiplyHigh($0 * 100_000, $1 * 100_000) }, { ($0 &* 100_000).multipliedFullWidth(by: $1 &* 100_000).high }), ("short", { int(short($0)) + $1 }, { Int32(Int16(truncatingIfNeeded: $0)) &+ $1 }), ("uchar", { int(uchar($0)) + $1 }, { Int32(UInt8(truncatingIfNeeded: $0)) &+ $1 }),
            ("rotate", { int(bitsOf: rotate(uint(bitsOf: $0), 5)) + $1 }, { Int32(bitPattern: UInt32(bitPattern: $0) << 5 | UInt32(bitPattern: $0) >> 27) &+ $1 }), ("reverse", { reverseBits($0) + $1 }, { Int32(bitPattern: reversed(UInt32(bitPattern: $0))) &+ $1 }), ("<", { int($0 < $1) }, { $0 < $1 ? 1 : 0 }), ("==", { int($0 == $1) }, { $0 == $1 ? 1 : 0 }),
        ]
        let numbers: [Int32] = [0, 1, -1, 2, 3, 7, -8, 31, 100, -100, 65535, -65536, 1 << 30, 12345, -54321, 32]
        let s = Shader.kernel("whole") { p in
            let x = p.reads(int.self), y = p.writes(int.self, each: all.count), a = x[p.index / 16], b = x[p.index % 16]
            for (i, f) in all.enumerated() { y[p.own, uint(i)] = f.1(a, b) }
        }
        let out = try Machine.shared.run(s, threads: 256, [.buffer(numbers.map { UInt32(bitPattern: $0) }), .buffer([UInt32](repeating: 0, count: 256 * all.count))])[1]
        for (i, a) in numbers.enumerated() { for (j, b) in numbers.enumerated() { for (k, f) in all.enumerated() {
            let got = Int32(bitPattern: out[(i * 16 + j) * all.count + k])
            #expect(got == f.2(a, b), "\(a) \(f.0) \(b)")
        } } }
    }
    @Test func vectors() throws {
        let s = Shader.kernel("vectors") { p in
            let v = p.value(float4.self), u = p.value(float3.self), out = p.writes(float4.self, each: 16)
            var a = v
            a.xyz = v.yz.y * u
            a.w = 9
            var c = v
            c[uint(2)] = 50
            c.xy = c.yx
            var all: [float4] = []
            all.append(v.xyz.b * v); all.append(float4(v.zw, v.xy)); all.append(float4(u, v.x)); all.append(a); all.append(c)
            all.append(float4(dot(v, v), length(u), distance(u, v.xyz), v[uint(3)])); all.append(float4(cross(u, v.xyz), least(v))); all.append(float4(normalize(u), most(v)))
            all.append(select(v > 2.5, v, float4(-1))); all.append(float4(float(any(v > 3.5)), float(Shaders.all(v > 0)), float(Shaders.all(v > 1)), float(any(v > 4))))
            all.append(float4(uint4(v) << uint4(2))); all.append(float4(half4(v) * 0.5)); all.append(float4(reflect(u, [0, 1, 0]), 1)); all.append([1, v.y, 3, v.x])
            all.append(unpackUnorm(packUnorm(v / 4))); all.append(mix(v, float4(1), 0.5) + clamp(v, 2, 3) + max(v, 2) + pow(v, 2) + 2 * v - v / 2)
            for (i, x) in all.enumerated() { out[p.own, uint(i)] = x }
        }
        let v: [Float] = [1, 2, 3, 4], u: [Float] = [3, 4, 12]
        let given: [Argument] = [.value(v.map(\.bitPattern)), .value(u.map(\.bitPattern)), .buffer([UInt32](repeating: 0, count: 64))]
        let out = try Machine.shared.run(s, threads: 1, given)[0].floats
        let third: [Float] = [Float(4 * 3 - 12 * 2), Float(12 * 1 - 3 * 3), Float(3 * 2 - 4 * 1), 1], far = Float(89).squareRoot()
        let want: [[Float]] = [
            [3, 6, 9, 12], [3, 4, 1, 2], [3, 4, 12, 1], [9, 12, 36, 9], [2, 1, 50, 4], [30, 13, far, 4], third, [3.0 / 13, 4.0 / 13, 12.0 / 13, 4],
            [-1, -1, 3, 4], [1, 1, 0, 0], [4, 8, 12, 16], [0.5, 1, 1.5, 2], [3, -4, 12, 1], [1, 2, 3, 1], [0.25098, 0.50196, 0.74902, 1], [7.5, 12.5, 21.5, 31.5],
        ]
        for i in 0..<16 { for k in 0..<4 { #expect(abs(out[i * 4 + k] - want[i][k]) < 1e-3, "\(i), \(k): \(out[i * 4 + k]), not \(want[i][k])") } }
    }
    /// Lanes can be set by name and by number, several at once, and answers of several lanes go together.
    @Test func lanesAndAnswers() throws {
        let s = Shader.kernel("lanes") { p in
            let out = p.writes(float4.self, each: 3)
            @Local var v = float4(1, 2, 3, 4)
            var w = v
            w.x = 10; w[3, 1] = float2(20, 30); w[p.index + 2] = 40
            out[p.own, 0] = w
            let isLarge = v > 2, isOdd = float4(1, 0, 1, 0) == 1
            out[p.own, 1] = select(isLarge & isOdd, v, -v) + select(isLarge | isOdd, float4(repeating: 100), float4(repeating: 0))
            out[p.own, 2] = select(!isLarge, float4(every: 7), v)
        }
        #expect(try Machine.shared.run(s, threads: 1, [floats([Float](repeating: 0, count: 12))])[0].floats == [10, 30, 40, 20, 99, -2, 103, 96, 7, 7, 3, 4])
    }
}
