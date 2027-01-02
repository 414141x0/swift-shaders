// Shaders/Steps.swift
// How what a step of a program makes changes with what it is made of. That is all there is to gradients: who goes back from the end, and who goes along with the program, asks each step for it.

import ShaderIR

/// One step of the program that is being written down.
struct Step {
    let number: Int, instruction: Instruction
    init(_ n: Int) { number = n; instruction = Shaders.instruction(n) }

    /// What it is made of, as far as slopes go.
    static func sources(_ i: Instruction) -> [Ref] { ([i.a, i.b, i.c] + cosine(i)).map(resolved) }
    /// What the cosine is made of that a sine has left in memory.
    private static func cosine(_ i: Instruction) -> [Ref] {
        let sine = resolved(i.b)
        guard i.op == .load, sine.isInstruction, case let from = Shaders.instruction(sine.index), from.op == .call, from.function == .sincos else { return [] }
        return [from.a]
    }

    /// How much what it makes changes if what it is made of does. Most steps do the same for each lane, and then it doesn't matter which way one goes.
    func change(now: @escaping (Ref) -> Ref = { $0 }, _ slope: (Ref) -> Node?) -> Node? {
        let i = instruction, t = i.type.with(.float)
        func of(_ r: Ref) -> Node? { slope(resolved(r)) }
        func zero(_ r: Ref) -> Node { Node(every: Recording.node(of: resolved(r)).type.with(.float), 0) }
        switch i.op {
        case .splat: return of(i.a).map { Recording.add(.splat, t, $0) }
        case .extract: return of(i.a).map { Recording.add(.extract, t, $0, x: Int(i.x)) }
        case .insert: return Recording.add(.insert, t, of(i.a) ?? Node(every: t, 0), of(i.b) ?? Node(every: t.lane, 0), x: Int(i.x))
        case .shuffle: return Recording.add(.shuffle, t, of(i.a) ?? zero(i.a), i.b == .none ? .none : of(i.b) ?? zero(i.b), x: Int(i.x))
        case .call where i.function == .dot:
            func value(_ r: Ref) -> Node { Recording.node(of: now(resolved(r))).converted(to: .float) }
            let parts = [of(i.a).map { Recording.add(.call, t, $0, value(i.b), function: .dot) }, of(i.b).map { Recording.add(.call, t, value(i.a), $0, function: .dot) }].compactMap { $0 }
            return parts.count == 2 ? parts[0] + parts[1] : parts.first
        case .sample: return Looks(i, now: now).change(of)
        case .reinterpret where i.isOwn: fail("a way of your own in an `If` or a loop: put it around that")
        default:
            var sum: Node?
            let sources = Self.sources(i)
            for (k, r) in sources.enumerated() where !sources[..<k].contains(r) {
                guard let g = slope(r) else { continue }
                for s in shares(of: g, now: now, { $0 == r }) { sum = sum.map { $0 + s.slope } ?? s.slope }
            }
            return sum
        }
    }

    /// How much the end changes with each operand, if it changes by `g` with what comes of them.
    /// - Parameters:
    ///   - now: Where a value is, if the step is a part of something that was written down once more.
    ///   - isWanted: Of which operands somebody wants to know it.
    func shares(of g: Node, now: @escaping (Ref) -> Ref = { $0 }, _ isWanted: (Ref) -> Bool) -> [(to: Ref, slope: Node)] {
        let i = instruction, n = self.number
        var all: [(to: Ref, slope: Node)] = []
        func give(_ r: Ref, _ slope: @autoclosure () -> Node) { let r = resolved(r); if isWanted(r) { all.append((r, slope())) } }
        /// An operand as it is, and as a `float`.
        func node(_ r: Ref) -> Node { Recording.node(of: now(resolved(r))) }
        func value(_ r: Ref) -> Node { node(r).converted(to: .float) }
        let t = g.type, zero = Node(every: t, 0)
        /// What `select` gives: one of two where a condition is so.
        func select(_ c: Node, _ a: Node, _ b: Node) -> Node { Recording.add(.select, a.type, a, b, c) }
        func call(_ f: Function, _ a: Node, _ b: Node = .none) -> Node { Recording.add(.call, a.type, a, b, function: f) }
        func number(_ x: Double, _ t: ValueType = t) -> Node { Node(every: t, UInt64(Float(x).bitPattern)) }
        func squared(_ x: Node) -> Node { x * x }
        var result: Node { node(Ref(instruction: n)).converted(to: .float) }

        switch i.op {
        case .add: give(i.a, g); give(i.b, g)
        case .subtract: give(i.a, g); give(i.b, -g)
        case .multiply: give(i.a, g * value(i.b)); give(i.b, g * value(i.a))
        case .divide: give(i.a, g / value(i.b)); give(i.b, -(g * result / value(i.b)))
        case .remainder: give(i.a, g); give(i.b, -(g * call(.trunc, value(i.a) / value(i.b))))
        case .select: give(i.a, select(node(i.c), g, zero)); give(i.b, select(node(i.c), zero, g))
        case .convert: give(i.a, g)
        case .reinterpret where i.isOwn:
            let way = Recording.ways[Int(i.y)], to = way.to.map { $0.isKnown ? .none : resolved($0.ref) }
            if to.contains(where: isWanted) { for (r, s) in zip(to, way.back(g)) { give(r, s) } }
        case .reinterpret where node(i.a).type.scalar.isFloat: give(i.a, g)
        case .splat: give(i.a, Recording.add(.call, t.lane, g, number(1), function: .dot))
        case .extract: give(i.a, Recording.add(.insert, node(i.a).type.with(.float), Node(every: node(i.a).type.with(.float), 0), g, x: Int(i.x)))
        case .insert: give(i.a, Recording.add(.insert, t, g, number(0, t.lane), x: Int(i.x))); give(i.b, Recording.add(.extract, t.lane, g, x: Int(i.x)))
        case .shuffle:
            for (source, r) in [i.a, i.b].enumerated() where r != .none && isWanted(resolved(r)) {
                let whole = node(r).type.with(.float)
                var all = Node(every: whole, 0), sums = [Node?](repeating: nil, count: Int(whole.lanes))
                for lane in 0..<Int(t.lanes) {
                    let from = Int(i.x) >> (4 * lane) & 15
                    guard from >> 3 == source else { continue }
                    let part = Recording.add(.extract, t.lane, g, x: lane)
                    sums[from & 7] = sums[from & 7].map { $0 + part } ?? part
                }
                for (lane, sum) in sums.enumerated() { if let sum { all = Recording.add(.insert, whole, all, sum, x: lane) } }
                give(r, all)
            }
        case .load:
            // The cosine, which the sine has left there.
            guard let angle = Self.cosine(i).first else { fail("memory") }
            give(angle, -(g * value(i.b)))
        case .call:
            switch i.function {
            case .sin, .sincos: give(i.a, g * call(.cos, value(i.a)))
            case .cos: give(i.a, -(g * call(.sin, value(i.a))))
            case .tan: give(i.a, g * (number(1) + squared(result)))
            case .asin: give(i.a, g * call(.rsqrt, number(1) - squared(value(i.a))))
            case .acos: give(i.a, -(g * call(.rsqrt, number(1) - squared(value(i.a)))))
            case .atan: give(i.a, g / (number(1) + squared(value(i.a))))
            case .atan2:
                let y = value(i.a), x = value(i.b), part = g / (squared(y) + squared(x))
                give(i.a, part * x); give(i.b, -(part * y))
            case .sinh: give(i.a, g * call(.cosh, value(i.a)))
            case .cosh: give(i.a, g * call(.sinh, value(i.a)))
            case .tanh: give(i.a, g * (number(1) - squared(result)))
            case .asinh: give(i.a, g * call(.rsqrt, squared(value(i.a)) + number(1)))
            case .acosh: give(i.a, g * call(.rsqrt, squared(value(i.a)) - number(1)))
            case .atanh: give(i.a, g / (number(1) - squared(value(i.a))))
            case .sinpi: give(i.a, g * number(.pi) * call(.cospi, value(i.a)))
            case .cospi: give(i.a, -(g * number(.pi) * call(.sinpi, value(i.a))))
            case .tanpi: give(i.a, g * number(.pi) * (number(1) + squared(result)))
            case .exp: give(i.a, g * result)
            case .exp2: give(i.a, g * result * number(0.693_147_180_559_945_3))
            case .exp10: give(i.a, g * result * number(2.302_585_092_994_045_7))
            case .log: give(i.a, g / value(i.a))
            case .log2: give(i.a, g / (value(i.a) * number(0.693_147_180_559_945_3)))
            case .log10: give(i.a, g / (value(i.a) * number(2.302_585_092_994_045_7)))
            case .pow, .powr:
                let x = value(i.a), y = value(i.b)
                give(i.a, g * y * call(i.function, x, y - number(1)))
                give(i.b, { let isAbove = Recording.add(.less, ValueType(.bool, Int(t.lanes)), zero, x); return select(isAbove, g * result * call(.log, select(isAbove, x, number(1))), zero) }())
            case .sqrt: give(i.a, g * number(0.5) / result)
            case .rsqrt: give(i.a, g * number(-0.5) * result * squared(result))
            case .floor, .ceil, .round, .rint, .trunc, .sign: break
            case .fract, .nextafter: give(i.a, g)
            case .fmod: give(i.a, g); give(i.b, -(g * call(.trunc, value(i.a) / value(i.b))))
            case .abs: give(i.a, g * call(.sign, value(i.a)))
            case .min, .max:
                let (a, b) = (node(i.a), node(i.b)), isFirst = Recording.add(.less, ValueType(.bool, Int(t.lanes)), i.function == .min ? a : b, i.function == .min ? b : a)
                give(i.a, select(isFirst, g, zero)); give(i.b, select(isFirst, zero, g))
            case .clamp, .saturate:
                let x = node(i.a), isClamp = i.function == .clamp, flags = ValueType(.bool, Int(t.lanes)), one = Node(every: x.type, x.type.scalar.bits(of: 1))
                let isBelow = Recording.add(.less, flags, x, isClamp ? node(i.b) : Node(every: x.type, 0)), isAbove = Recording.add(.less, flags, isClamp ? node(i.c) : one, x)
                give(i.a, select(isBelow, zero, select(isAbove, zero, g)))
                if isClamp { give(i.b, select(isBelow, g, zero)); give(i.c, select(isAbove, g, zero)) }
            case .min3, .max3, .median3:
                let y = node(Ref(instruction: n)), flags = ValueType(.bool, Int(t.lanes)), isA = Recording.add(.equal, flags, node(i.a), y), isB = Recording.add(.equal, flags, node(i.b), y)
                give(i.a, select(isA, g, zero)); give(i.b, select(isA, zero, select(isB, g, zero))); give(i.c, select(isA, zero, select(isB, zero, g)))
            case .ldexp: give(i.a, call(.ldexp, g, node(i.b)))
            case .fma: give(i.a, g * value(i.b)); give(i.b, g * value(i.a)); give(i.c, g)
            case .mix: give(i.a, g * (number(1) - value(i.c))); give(i.b, g * value(i.c)); give(i.c, g * (value(i.b) - value(i.a)))
            case .dot:
                let all = Recording.add(.splat, node(i.a).type.with(.float), g)
                give(i.a, all * value(i.b)); give(i.b, all * value(i.a))
            default: fail("a function that it doesn't know (\(i.function.rawValue))")
            }
        case .sample: for s in Looks(i, now: now).shares(of: g, isWanted) { give(s.to, s.slope) }
        case .reinterpret: fail("the bits of a number")
        default: fail("something that isn't arithmetic (\(i.op.rawValue))")
        }
        return all
    }
}
extension Instruction {
    /// Whether somebody has said how to go back through it.
    var isOwn: Bool { op == .reinterpret && x == 2 }
}

extension Scalar {
    /// The bits of a small number.
    func bits(of x: Double) -> UInt64 {
        switch self { case .half: UInt64(Float16(x).bitPattern); case .bfloat: UInt64(BFloat16(Float(x)).bitPattern); default: UInt64(Float(x).bitPattern) }
    }
}
extension Node {
    func converted(to scalar: Scalar) -> Node { type.scalar == scalar ? self : Recording.add(.convert, type.with(scalar), self) }
    /// Whether it is this number in all lanes.
    private func isKnown(_ x: Float) -> Bool { isKnown && (0..<Int(type.lanes)).allSatisfy { bits[$0] == UInt64(x.bitPattern) } }

    // What slopes are made of.
    static func + (a: Node, b: Node) -> Node { Recording.add(.add, a.type, a, b) }
    static func - (a: Node, b: Node) -> Node { Recording.add(.subtract, a.type, a, b) }
    static func * (a: Node, b: Node) -> Node { a.isKnown(1) ? b : b.isKnown(1) ? a : Recording.add(.multiply, a.type, a, b) }
    static func / (a: Node, b: Node) -> Node { Recording.add(.divide, a.type, a, b) }
    static prefix func - (a: Node) -> Node { a * Node(every: a.type, UInt64(Float(-1).bitPattern)) }
}
