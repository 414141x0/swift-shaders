import ShaderIR
import Shaders
import Testing

/// A small program over four variables, that Swift can do itself and that can be written down for the GPU.
private indirect enum Piece {
    case set(Int, Int, Int, Int)            // v[a] = v[b] (op) v[c], the operation is the last
    case choose(Int, Int, [Piece], [Piece]) // if v[a] < v[b]
    case loop(Int, [Piece])                 // so many times
    case leave(Int, Int), again(Int, Int)   // break and continue, if v[a] is odd and v[b] isn't
    case new(Int, [Piece])                  // a variable of its own, which takes part as v[a] and is added to it in the end
    case give(Int, Int)                     // leaves everything, if v[a] % 7 == 3
}
private struct Chance { var x: UInt64; mutating func callAsFunction(_ n: Int) -> Int { x = x &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407; return Int(x >> 33) % n } }

private func pieces(_ c: inout Chance, _ depth: Int, inLoop: Bool) -> [Piece] {
    (0..<1 + c(4)).map { _ in
        switch c(depth > 0 ? 10 : 4) {
        case 4, 5: .choose(c(4), c(4), pieces(&c, depth - 1, inLoop: inLoop), c(3) == 0 ? [] : pieces(&c, depth - 1, inLoop: inLoop))
        case 6, 7: .loop(1 + c(4), pieces(&c, depth - 1, inLoop: true))
        case 8: .new(c(4), pieces(&c, depth - 1, inLoop: inLoop))
        case 9 where c(4) == 0: .give(c(4), c(4))
        case 3 where inLoop: c(2) == 0 ? .leave(c(4), c(4)) : .again(c(4), c(4))
        default: .set(c(4), c(4), c(4), c(5))
        }
    }
}
private enum Way { case on, leave, again, give }
private func run(_ all: [Piece], _ v: inout [UInt32]) -> Way {
    for p in all {
        switch p {
        case .set(let a, let b, let c, let o): v[a] = o == 0 ? v[b] &+ v[c] : o == 1 ? v[b] &- v[c] : o == 2 ? v[b] &* v[c] : o == 3 ? v[b] ^ v[c] : v[b] / max(v[c], 1) &+ 1
        case .choose(let a, let b, let yes, let no): let w = run(v[a] < v[b] ? yes : no, &v); if w != .on { return w }
        case .loop(let n, let body): for _ in 0..<n { let w = run(body, &v); if w == .leave { break }; if w == .give { return w } }
        case .leave(let a, let b): if v[a] & 1 == 1, v[b] & 1 == 0 { return .leave }
        case .again(let a, let b): if v[a] & 1 == 1, v[b] & 1 == 0 { return .again }
        case .new(let a, let body): let old = v[a]; v[a] = 5; let w = run(body, &v); let now = v[a]; v[a] = old; if w != .on { return w }; v[a] = old &+ now
        case .give(let a, _): if v[a] % 7 == 3 { return .give }
        }
    }
    return .on
}
private func write(_ all: [Piece], _ v: [Local<uint>], _ leave: Leave) {
    for p in all {
        switch p {
        case .set(let a, let b, let c, let o):
            let (x, y) = (v[b].wrappedValue, v[c].wrappedValue)
            v[a].wrappedValue = o == 0 ? x + y : o == 1 ? x - y : o == 2 ? x * y : o == 3 ? x ^ y : x / y + 1
        case .choose(let a, let b, let yes, let no): If(v[a].wrappedValue < v[b].wrappedValue) { write(yes, v, leave) } else: { write(no, v, leave) }
        case .loop(let n, let body): For(0..<uint(n)) { _ in write(body, v, leave) }
        case .leave(let a, let b): If(v[a].wrappedValue & 1 == 1 && v[b].wrappedValue & 1 == 0) { Break() }
        case .again(let a, let b): If(v[a].wrappedValue & 1 == 1 && v[b].wrappedValue & 1 == 0) { Continue() }
        case .new(let a, let body): var inner = v; inner[a] = Local(wrappedValue: 5); write(body, inner, leave); v[a].wrappedValue += inner[a].wrappedValue
        case .give(let a, _): If(v[a].wrappedValue % 7 == 3) { leave() }
        }
    }
}

@Suite struct FlowTests {
    /// Programs made by chance: the GPU has to come to the same as Swift.
    @Test func programsByChance() throws {
        var c = Chance(x: 7)
        let start = (0..<32 as Range<UInt32>).flatMap { (n: UInt32) -> [UInt32] in [n, n * n % 11, 3, 100 - n] }
        for n in 0..<150 {
            let program = pieces(&c, 4, inLoop: false)
            let s = Shader.kernel("chance\(n)") { p in
                let x = p.reads(uint4.self), y = p.writes(uint4.self), v = x[p.index], all = (0..<4).map { Local(wrappedValue: v[$0]) }
                Scope { write(program, all, $0) }
                y[p.own] = uint4(all[0].wrappedValue, all[1].wrappedValue, all[2].wrappedValue, all[3].wrappedValue)
            }
            let out = try Machine.shared.run(s, threads: 32, [.buffer(start), .buffer([UInt32](repeating: 0, count: 128))])[1]
            for t in 0..<32 {
                var v = Array(start[t * 4..<t * 4 + 4])
                _ = run(program, &v)
                try #require(Array(out[t * 4..<t * 4 + 4]) == v, "program \(n), thread \(t): \(program)")
            }
        }
    }
    @Test func functions() throws {
        @Sendable func root(_ x: float) -> float { Function { give in If(x < 0) { give(-1) }; If(x > 100) { give(10) }; give(sqrt(x)) } }
        let s = Shader.kernel("functions") { p in
            let x = p.reads(float.self), y = p.writes(float.self)
            @Local var v = float2(x[p.index], 1)
            While(v.x > 50) { v.x -= 1; v.y *= 1.5 }
            v.y += root(x[p.index])
            y[p.own] = v.x + v.y
        }
        let numbers: [Float] = [-4, 0, 9, 49, 51, 52, 144]
        let out = try Machine.shared.run(s, threads: numbers.count, [floats(numbers), floats([Float](repeating: 0, count: 7))])[1].floats
        for (x, got) in zip(numbers, out) {
            var v = x, w: Float = 1
            while v > 50 { v -= 1; w *= 1.5 }
            let want = v + w + (x < 0 ? -1 : x > 100 ? 10 : x.squareRoot())
            #expect(abs(got - want) < abs(want) * 1e-5 + 1e-5)
        }
    }
    /// Swift's own `if` and `for` decide while the shader is written down.
    @Test func whatIsKnownBefore() {
        func power(_ n: Int) -> Program { Shader.kernel("power") { p in let x = p.reads(float.self), y = p.writes(float.self); var v = x[p.index]; for _ in 1..<n { v *= x[p.index] }; y[p.own] = v }.program }
        #expect(power(3).blockCount == 1)
        #expect(power(9).instructions.count { $0.op == .multiply } == power(1).instructions.count { $0.op == .multiply } + 8)
    }
    /// A function that is given numbers of the host is written down for exactly these.
    @Test func conditionsThatAreKnown() {
        @Sendable func f(_ x: float, _ kind: uint, _ k: float) -> float { Function { give in If(kind == 1) { give(x * k) }; If(k > 2 && x > 1) { give(0) }; give(select(k == 1, x, sqrt(x))) } }
        func program(_ kind: UInt32?, _ k: Float?) -> Program {
            Shader.kernel("f") { p in let x = p.reads(float.self), y = p.writes(float.self), a = p.value(uint.self), b = p.value(float.self); y[p.own] = f(x[p.index], kind.map { uint($0) } ?? a, k.map { float($0) } ?? b) }.program
        }
        #expect(program(2, 1).blockCount < program(nil, nil).blockCount && !program(2, 1).instructions.contains { $0.op == .select })
        let products = [0, 1].map { kind in program(kind, 1).instructions.count { $0.op == .multiply } }
        #expect(products[1] == products[0] + 1)
    }
    /// What was worked out in a branch can't be used behind it, unless a variable has taken it out of there.
    // Only there a test can have a process of its own.
    #if os(macOS)
    @Test func nothingLeavesItsBlock() async {
        await #expect(processExitsWith: .failure) {
            _ = Shader.kernel("wrong") { p in let to = p.writes(float.self); var x = float(p.index); If(x > 3) { x = x * 2 }; to[p.own] = x }
        }
        await #expect(processExitsWith: .success) {
            _ = Shader.kernel("right") { p in
                let to = p.writes(float.self)
                @Local var x = float(p.index); @Local var y = float(0)
                If(x > 3) { x = x * 2 }
                While(true) { y = y + x; If(y > 9) { Break() } }
                // A scope that nobody leaves is always gone through.
                var z = x
                Scope { _ in z = x + y }
                to[p.own] = x + y + z
            }
        }
    }
    #endif

    /// What people read of a shader.
    @Test func text() {
        let s = Shader.kernel("twice") { p in
            let x = p.reads(float.self), y = p.writes(float.self, each: 1)
            If(x[p.index] > 0.5) { y[p.own] = x[p.index] * 2 }
        }
        let text = s.program.text
        for part in ["kernel twice\n", "0: reads float* device at 0, stride 4", "= less bool 0.5, %", "branch %", "block 1\n", "= multiply float %", ", 2.0\n", "store %"] { #expect(text.contains(part), "\(part) isn't in\n\(text)") }
        #expect(text == s.program.text)
    }
}
