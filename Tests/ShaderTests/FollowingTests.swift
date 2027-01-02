import Foundation
import Shaders
import Testing

/// How much what a shader writes changes, if what it reads does.
@Suite struct FollowingTests {
    private static let x: [Float] = (0..<64).map { Float($0) * 0.0731 - 2.3 }, along: [Float] = (0..<64).map { Float(($0 * 37) % 19) * 0.11 - 0.9 }

    /// Follows the first array of a shader that writes to the second one, and compares with what comes of going a little in both directions.
    private func check(_ name: String = "followed", x: [Float] = Self.x, count: Int = 64, threads: Int = 64, group: Int = 0, within most: Float = 4e-3, _ body: @escaping @Sendable (KernelInputs, Reads<Float>, Shares<Float>) -> Void) throws {
        let s = Shader.kernel(name, group: group) { p in body(p, p.reads(float.self), p.shares(float.self)) }, (both, arrays) = s.following([0])
        #expect(arrays == [0, 2])
        let along = Array(Self.along.prefix(x.count)), zeros = [Float](repeating: 0, count: count), g = group == 0 ? nil : group
        func run(_ h: Float) throws -> [Float] { try Machine.shared.run(s, threads: threads, group: g, [floats(zip(x, along).map { a, b in a + h * b }), floats(zeros)])[1].floats }
        let out = try Machine.shared.run(both, threads: threads, group: g, [floats(x), floats(zeros), floats(along), floats(zeros)])
        for (a, b) in try zip(out[1].floats, run(0)) where abs(a - b) > 1e-5 * max(1, abs(a)) { Issue.record("the values of \(name) are others: \(a), and not \(b)"); break }
        let (more, less) = try (run(1 / 128), run(-1 / 128)), changes = out[3].floats
        for i in 0..<count {
            let found = (more[i] - less[i]) * 64
            if abs(found - changes[i]) > most * max(1, abs(found)) { Issue.record("\(name) at \(i): \(changes[i]), and not \(found)"); break }
        }
    }

    @Test func memory() throws {
        try check("one") { p, x, y in y[p.index] = sin(x[p.index]) * x[(p.index + 5) % 64] }
        // What another thread of the group has left there.
        try check("room", threads: 64, group: 32) { p, x, y in
            let left = groupRoom(float2.self, count: 32), i = p.indexInGroup
            left[i] = float2(x[p.index] * x[p.index], 3)
            barrier()
            y[p.index] = left[31 - i].x * left[31 - i].y + x[p.index]
        }
        try check("atomic") { p, x, y in y.atomic(p.index % 4).add(x[p.index] * x[p.index]); If(p.index > 7) { y[p.index] = 1 } }
        // Four at once, and the one array or the other.
        try check("half", within: 0.1) { p, x, y in
            let r = room(half.self, count: 4)
            For(0..<4) { r[$0] = half(x[(p.index + $0) % 64]) }
            y[p.index] = float(r[p.index % 4] * r[3])
        }
    }
    @Test func ways() throws {
        try check("if") { p, x, y in
            @Local var z = x[p.index]
            If(p.index % 3 == 0) { z = z * z } else: { If(z > 0.01) { z = exp(z) } }
            y[p.index] = z
        }
        try check("loop") { p, x, y in
            @Local var a = x[p.index]
            @Local var b = float(1)
            For(0..<p.index % 7) { i in
                let t = a
                a = b * 0.5 + float(i) * 0.1
                b = t * b * 0.7
                If(b > 1.7) { Break() }
            }
            y[p.index] = a + b
        }
    }
    @Test func together() throws {
        try check("simd", group: 32) { p, x, y in
            let v = x[p.index], i = p.index
            y[i] = SIMDGroup.sum(v * v) + SIMDGroup.sumBefore(v) * v + SIMDGroup.value(of: v, ahead: 3, wraps: true) * 2 + SIMDGroup.value(of: v, onLane: 5)
        }
        try check("most", group: 32) { p, x, y in let v = x[p.index]; y[p.index] = SIMDGroup.max(v) * SIMDGroup.min(v * v + 1) * v }
        // The middle of both, if two have it.
        try check("as large", x: (0..<64).map { Float($0 % 16) }, within: 2) { p, x, y in y[p.index] = SIMDGroup.max(x[p.index]) }
        try check("matrices", group: 32, within: 1e-2) { p, x, y in
            let lane = p.indexInGroup, v = float2(x[p.index], x[(p.index + 9) % 64])
            var m = float8x8(lanes: v)
            m.add(float8x8(lanes: v * 0.3), times: float8x8(lanes: float2(1, x[lane])))
            let all = (m * float8x8(diagonal: x[3])).lanes
            y[p.index] = all.x - all.y
        }
    }
    /// Only what can change gets another array.
    @Test func arrays() throws {
        let s = Shader.kernel("arrays") { p in
            let a = p.reads(float.self), b = p.reads(float.self), n = p.reads(uint.self), y = p.writes(float.self), z = p.writes(float.self), c = p.writes(uint.self)
            y[p.own] = a[p.index] * b[p.index]; z[p.own] = b[p.index] + 1; c[p.own] = n[p.index] + uint(max(a[p.index], 0))
        }
        // Each is followed by how many values it has.
        #expect(s.following([0]).arrays == [0, 6])
        #expect(s.following([2]).arrays == [2, 6, 8])
        #expect(s.following([8]).arrays == [8])
        #expect(s.following([4]).arrays == [])
        // What was there before is nothing now.
        let out = try Machine.shared.run(s.following([8]).shader, threads: 2, [floats([1, 2]), floats([3, 4]), .buffer([5, 6]), floats([0, 0]), floats([0, 0]), .buffer([0, 0]), floats([9, 9])])
        #expect(out[4].floats.prefix(2) == [4, 5]); #expect(out[6].floats.prefix(2) == [0, 0])
    }
    /// A gradient that is followed says how much it changes itself.
    @Test func slopesOfSlopes() throws {
        @Sendable func f(_ a: float, _ b: float) -> float { sin(a * b) * exp(a * 0.3) + tanh(b) }
        try check("slope", within: 1e-2) { p, x, y in y[p.index] = withGradient(at: x[p.index], x[63 - p.index], f).gradient.1 }
        // A way back of its own is a way like any other.
        try check("own", within: 1e-2) { p, x, y in
            let a = x[p.index]
            y[p.index] = withGradient(at: a) { v in withGradient(of: v * v * v, to: v) { $0 * v * v * 3 } }.gradient
        }
    }

    /// A program made up by chance: four numbers that are mixed, in branches and loops in each other.
    private struct Mixer: Sendable {
        let seed: UInt64
        func callAsFunction(_ start: float4, _ index: uint) -> float {
            var state = seed
            func below(_ n: Int) -> Int { state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407; return Int(state >> 33) % n }
            let v = Local(wrappedValue: start)
            func steps(_ depth: Int, _ rounds: [uint]) {
                for _ in 0...below(3) {
                    let (a, b, c) = (below(4), below(4), below(4))
                    func asked() -> bool { let n = (rounds.last ?? index) + uint(below(3)); return below(3) == 0 ? v.wrappedValue[a] > 0.317 : n % 3 == 0 }
                    switch depth == 3 ? below(3) : below(6) {
                    case 0: v.wrappedValue[a] = sin(v.wrappedValue[b] * v.wrappedValue[c] + v.wrappedValue[a])
                    case 1: let (x, y) = (v.wrappedValue[a], v.wrappedValue[b]); v.wrappedValue[a] = y * 0.7 + x * 0.2; v.wrappedValue[b] = x - y * 0.3
                    case 2: v.wrappedValue = float4(v.wrappedValue.zw, v.wrappedValue.yx) * 0.9 + tanh(v.wrappedValue) * 0.2
                    case 3: let c = asked(); If(c) { steps(depth + 1, rounds) } else: { steps(depth + 1, rounds) }
                    case 4: For(0..<(index + uint(below(4))) % 4) { i in steps(depth + 1, rounds + [i]) }
                    default: if rounds.isEmpty { continue }; let c = asked(), leaves = below(2) == 0; If(c) { if leaves { Break() } else { Continue() } }
                    }
                }
            }
            steps(0, [])
            return dot(v.wrappedValue, float4(1, 2, 3, 4))
        }
    }
    /// Who goes along with a program and who goes back through it have to find the same.
    @Test func byChance() throws {
        let x = (0..<32).map { Float($0 * 29 % 31) * 0.05 - 0.7 }, along = Array(Self.along[..<32]), zeros = [Float](repeating: 0, count: 8)
        let count = ProcessInfo.processInfo.environment["LOOPS"].flatMap { Int($0) } ?? 80
        var moving = 0
        for seed in 0..<count {
            let mixed = Mixer(seed: UInt64(seed) &* 0x9E37_79B9_7F4A_7C15 | 1)
            let slopes = Shader.kernel("slopes") { p in
                let x = p.reads(float4.self), along = p.reads(float4.self), y = p.writes(float.self)
                y[p.own] = dot(withGradient(at: x[p.index]) { mixed($0, p.index) }.gradient, along[p.index])
            }
            let followed = Shader.kernel("mixed") { p in let x = p.reads(float4.self), y = p.writes(float.self); y[p.own] = mixed(x[p.index], p.index) }.following([0]).shader
            let wanted = try Machine.shared.run(slopes, threads: 8, [floats(x), floats(along), floats(zeros)])[2].floats, got = try Machine.shared.run(followed, threads: 8, [floats(x), floats(zeros), floats(along), floats(zeros)])[3].floats
            moving += wanted.filter { abs($0) > 0.01 && $0.isFinite }.count
            for i in 0..<8 where !(abs(wanted[i] - got[i]) <= 1e-3 * max(1, abs(wanted[i]))) { Issue.record("program \(seed), \(i): \(got[i]), and not \(wanted[i])"); break }
        }
        #expect(moving > 7 * count)
    }
}
