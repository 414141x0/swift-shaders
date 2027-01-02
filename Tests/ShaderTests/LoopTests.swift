import Foundation
import Shaders
import Testing

/// Loops and branches in each other, made up by chance, and done by the processor too. Drivers get some of them wrong.
@Suite struct LoopTests {
    /// What a program does with four numbers. Loops know their own.
    private indirect enum Step: Sendable {
        case set(Int, Term, Term, Kind), both(Int, Int, Term), choice(Term, [Step], [Step]), loop(Term, [Step]), leave(Term), again(Term)
        enum Kind: CaseIterable { case add, subtract, multiply, mix }
    }
    private enum Term: Sendable { case known(UInt32), number(Int), round(Int) }
    private struct Chance: RandomNumberGenerator {
        var state: UInt64
        mutating func next() -> UInt64 { state &+= 0x9E37_79B9_7F4A_7C15; var z = state; z = (z ^ z >> 30) &* 0xBF58_476D_1CE4_E5B9; z = (z ^ z >> 27) &* 0x94D0_49BB_1331_11EB; return z ^ z >> 31 }
        mutating func below(_ n: Int) -> Int { Int.random(in: 0..<n, using: &self) }

        mutating func term(_ depth: Int) -> Term { let k = below(5); return k == 0 || k == 1 && depth == 0 ? .known(UInt32(below(6))) : k == 1 ? .round(below(depth)) : .number(below(4)) }
        private mutating func pair(_ depth: Int) -> Step { let a = below(4); return .both(a, (a + 1 + below(3)) & 3, term(depth)) }
        private mutating func some(_ depth: Int) -> [Step] { (0..<below(3)).map { _ in below(2) == 0 ? pair(depth) : .set(below(4), term(depth), term(depth), Step.Kind.allCases.randomElement(using: &self) ?? .add) } }
        /// A loop in a loop, in which numbers feed each other. The driver gets one in two hundred of them wrong if nobody holds on to them.
        mutating func pairs() -> [Step] {
            func rounds(_ depth: Int) -> Term { let k = below(4); return k == 0 ? .number(below(4)) : k == 1 && depth > 0 ? .round(depth - 1) : .known(UInt32(1 + below(5))) }
            let leaves: [Step] = below(4) == 0 ? [.leave(term(2))] : []
            return some(0) + [.loop(rounds(0), some(1) + [.loop(rounds(1), some(2) + leaves + [pair(2)] + some(2))] + some(1))] + some(0)
        }
        mutating func steps(_ depth: Int, _ room: Int) -> [Step] {
            (0...below(3)).map { _ in
                let k = room == 0 ? 0 : below(depth == 0 ? 6 : 8)
                switch k {
                case 3: return .choice(term(depth), steps(depth, room - 1), Bool.random(using: &self) ? steps(depth, room - 1) : [])
                case 4, 5: return .loop(below(3) == 0 ? .number(below(4)) : depth > 0 && below(3) == 0 ? .round(depth - 1) : .known(UInt32(below(6))), steps(depth + 1, room - 1))
                case 6: return .leave(term(depth))
                case 7: return .again(term(depth))
                case 2: let a = below(4); return .both(a, (a + 1 + below(3)) & 3, term(depth))
                default: return .set(below(4), term(depth), term(depth), Step.Kind.allCases.randomElement(using: &self) ?? .add)
                }
            }
        }
    }
    private enum Way { case on, out, again }
    /// A condition is that the lowest bits of a number are zero, and no loop goes round more often than five times.
    private func run(_ all: [Step], _ v: inout [UInt32], _ rounds: [UInt32]) -> Way {
        func value(_ t: Term, _ v: [UInt32]) -> UInt32 { switch t { case .known(let x): x; case .number(let n): v[n]; case .round(let n): rounds[n] } }
        for s in all {
            switch s {
            case .set(let n, let a, let b, let kind):
                let (x, y) = (value(a, v), value(b, v))
                v[n] = switch kind { case .add: x &+ y; case .subtract: x &- y &* 3; case .multiply: x &* y &+ 1; case .mix: x ^ y >> 3 }
            case .both(let a, let b, let c): (v[a], v[b]) = (v[b] &* 7 &+ value(c, v), v[a] &- v[b] &* 3)
            case .choice(let c, let yes, let no): let w = run(value(c, v) & 3 < 2 ? yes : no, &v, rounds); if w != .on { return w }
            case .loop(let count, let body):
                let n = value(count, v) % 6
                var i: UInt32 = 0
                while i < n { if run(body, &v, rounds + [i]) == .out { break }; i += 1 }
            case .leave(let c): if value(c, v) & 3 == 3 { return .out }
            case .again(let c): if value(c, v) & 3 == 2 { return .again }
            }
        }
        return .on
    }
    /// Four numbers, each on its own or all in one vector.
    private struct Numbers {
        var each: [Local<uint>] = [], lanes: Local<uint4>?
        subscript(n: Int) -> uint {
            get { lanes.map { $0.wrappedValue[n] } ?? each[n].wrappedValue }
            nonmutating set { if let lanes { lanes.wrappedValue[n] = newValue } else { each[n].wrappedValue = newValue } }
        }
    }
    @Sendable private static func write(_ all: [Step], _ v: Numbers, _ rounds: [uint]) {
        func value(_ t: Term) -> uint { switch t { case .known(let x): uint(x); case .number(let n): v[n]; case .round(let n): rounds[n] } }
        for s in all {
            switch s {
            case .set(let n, let a, let b, let kind):
                let (x, y) = (value(a), value(b))
                v[n] = switch kind { case .add: x + y; case .subtract: x - y * 3; case .multiply: x * y + 1; case .mix: x ^ y >> 3 }
            case .both(let a, let b, let c): let (x, y, z) = (v[a], v[b], value(c)); v[a] = y * 7 + z; v[b] = x - y * 3
            case .choice(let c, let yes, let no): If(value(c) & 3 < 2) { write(yes, v, rounds) } else: { write(no, v, rounds) }
            case .loop(let count, let body): For(0..<value(count) % 6) { i in write(body, v, rounds + [i]) }
            case .leave(let c): If(value(c) & 3 == 3) { Break() }
            case .again(let c): If(value(c) & 3 == 2) { Continue() }
            }
        }
    }
    /// What the GPU gives for one thread if it isn't what the processor gives.
    private func wrong(_ all: [Step], _ isVector: Bool) throws -> String? {
        let start: [UInt32] = [1, 0, 7, 3]
        let s = Shader.kernel("loops") { p in
            let x = p.reads(uint.self), y = p.writes(uint.self, each: 4), all4 = (0..<4).map { $0 == 2 ? x[2] : uint(start[$0]) + p.index * uint($0) }
            let v = isVector ? Numbers(lanes: Local(wrappedValue: uint4(all4[0], all4[1], all4[2], all4[3]))) : Numbers(each: all4.map { Local(wrappedValue: $0) })
            Self.write(all, v, [])
            for k in 0..<4 { y[p.own, uint(k)] = v[k] }
        }
        let out = try Machine.shared.run(s, threads: 3, [.buffer(start), .buffer([UInt32](repeating: 9, count: 12))])[1]
        for i in 0..<3 {
            var v = (0..<4).map { $0 == 2 ? start[2] : start[$0] + UInt32(i * $0) }
            _ = run(all, &v, [])
            if Array(out[(4 * i)..<(4 * i + 4)]) != v { return "thread \(i): \(out[(4 * i)..<(4 * i + 4)]) and not \(v)" }
        }
        return nil
    }
    /// The same with one step less, in all the ways there are.
    private func smaller(_ all: [Step]) -> [[Step]] {
        all.indices.flatMap { n -> [[Step]] in
            func with(_ s: [Step]) -> [Step] { var a = all; a.replaceSubrange(n...n, with: s); return a }
            switch all[n] {
            case .choice(let c, let yes, let no): return [with([])] + (no.isEmpty ? [] : [with([.choice(c, yes, [])])]) + smaller(yes).map { with([.choice(c, $0, no)]) } + smaller(no).map { with([.choice(c, yes, $0)]) }
            case .loop(let c, let body):
                var fewer: [[Step]] = []
                if case .known(let k) = c, k > 1 { fewer = [with([.loop(.known(k - 1), body)])] }
                return [with([])] + fewer + smaller(body).map { with([.loop(c, $0)]) }
            default: return [with([])]
            }
        }
    }
    /// How many of them: more with `LOOPS=4000`, after the driver or what is written for it has changed. Of 12 000, two are still wrong, and four of the pairs.
    @Test(arguments: [false, true]) func byChance(pairs: Bool) throws {
        for seed in 0..<(ProcessInfo.processInfo.environment["LOOPS"].flatMap { Int($0) } ?? 150) {
            var chance = Chance(state: UInt64(seed) &* 77)
            var all = pairs ? chance.pairs() : chance.steps(0, 3) + [.loop(.known(3), chance.steps(1, 2))]
            let isVector = seed % 3 == 2
            guard var what = try wrong(all, isVector) else { continue }
            // The smallest that is wrong too says most.
            search: while true { for s in smaller(all) { if let w = try wrong(s, isVector) { (all, what) = (s, w); continue search } }; break }
            Issue.record("program \(seed), \(what): \(all)")
        }
    }
}
