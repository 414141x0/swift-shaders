import Metal
import ShaderDialect
import Shaders
import Testing

/// What is written in ordinary Swift does the same on the GPU as on the CPU.
@Suite struct DialectTests {
    @OnGPU private static func steps(_ n: uint) -> uint {
        // How many steps it takes to get to 1.
        var x = n, count = uint(0)
        while x > 1 {
            x = x % 2 == 0 ? x / 2 : 3 * x + 1
            count += 1
            if count == 50 { break }
        }
        return count
    }
    @OnGPU private static func kind(_ x: float) -> float {
        guard x >= 0 else { return -1 }
        if x < 1 { return 0.5 } else if x < 2 { return 1.5 }
        let whole = if x > 5 { floor(x) } else { ceil(x) }
        switch 3 {
        case 3: break
        default: return 0
        }
        return whole
    }
    @OnGPU private static func sums(_ p: KernelInputs, offsets: [UInt32]) {
        let to = p.writes(float.self, each: 3)
        var all = float(0), last: float
        for i in 0..<10 where i != p.index {
            if i == 7 { continue }
            all += float(i)
        }
        for o in offsets.map({ uint($0) }) {
            if o == p.index { continue }
            if o > 20 { break }
            all += float(o) * 100
        }
        repeat { all += 0.25 } while all < 100
        if p.index > 1, p.index < 3 { last = all } else { last = -all }
        func twice(_ x: float) -> float { if x < 0 { return 0 }; return 2 * x }
        to[p.own, 0] = all; to[p.own, 1] = twice(last)
        to[p.own, 2] = [1, 2, 3].map { x in float(x) }.reduce(float(0)) { $0 + $1 }
    }

    @Test func sameAsSwift() throws {
        let s = Shader.kernel("steps") { p in let from = p.reads(uint.self), to = p.writes(uint.self); to[p.own] = Self.steps(from[p.index]) }
        func steps(_ n: UInt32) -> UInt32 { var x = n, count: UInt32 = 0; while x > 1 { x = x % 2 == 0 ? x / 2 : 3 * x + 1; count += 1; if count == 50 { break } }; return count }
        let n = (0..<64).map { UInt32($0) }
        #expect(try Machine.shared.run(s, threads: 64, [.buffer(n), .buffer(n)])[1] == n.map(steps))

        let k = Shader.kernel("kinds") { p in let from = p.reads(float.self), to = p.writes(float.self); to[p.own] = Self.kind(from[p.index]) }
        #expect(try Machine.shared.run(k, threads: 5, [floats([-3, 0.2, 1.2, 3.5, 7.5]), floats([0, 0, 0, 0, 0])])[1].floats.prefix(5) == [-1, 0.5, 1.5, 4, 7])
    }
    @Test func loopsAndBranches() throws {
        let out = try Machine.shared.run(Shader.kernel("sums") { Self.sums($0, offsets: [1, 2, 30, 5]) }, threads: 4, [floats([Float](repeating: 0, count: 12))])[0].floats
        for i in 0..<4 {
            var all: Float = 0
            for k in 0..<10 where k != i && k != 7 { all += Float(k) }
            for o in [1, 2] where o != i { all += Float(o) * 100 }
            repeat { all += 0.25 } while all < 100
            #expect(out[i * 3] == all && out[i * 3 + 1] == (i == 2 ? 2 * all : 0) && out[i * 3 + 2] == 6)
        }
    }
}
