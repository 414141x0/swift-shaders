// Shaders/Gradients.swift
// How much a value changes with those that it was made of. What was written down on the way is gone through once more, from its end, and what follows from each step is written
// down too. So it is a part of the same shader, and what nobody needs of it costs nothing.

import ShaderIR

/// What a function gives, and how much that changes with what it is given.
///
///     let (y, slope) = withGradient(at: x) { sin($0) * $0 }
///     let normal = normalize(withGradient(at: p) { distance(toShapesFrom: $0) }.gradient)      // the way out of a surface
///
/// If the function gives a vector, it is the sum of its lanes that counts. At a corner, such as that of `max(x, 0)` at 0, it is the slope of one of the sides.
///
/// It goes through everything that is done with fractions, and through `select`. It can't go through an `If` or a loop inside of the function, nor through textures, and the shader
/// isn't made then. What is read from memory counts as a constant.
public func withGradient<X: FractionValue, Y: FractionValue>(at x: X, _ body: (X) -> Y) -> (value: Y, gradient: X) {
    let x = x.node.independent, y = body(X(node: x))
    return (y, X(slope: y.node.gradients(to: [x])[0]))
}
public func withGradient<A: FractionValue, B: FractionValue, Y: FractionValue>(at a: A, _ b: B, _ body: (A, B) -> Y) -> (value: Y, gradient: (A, B)) {
    let a = a.node.independent, b = b.node.independent, y = body(A(node: a), B(node: b)), all = y.node.gradients(to: [a, b])
    return (y, (A(slope: all[0]), B(slope: all[1])))
}
public func withGradient<A: FractionValue, B: FractionValue, C: FractionValue, Y: FractionValue>(at a: A, _ b: B, _ c: C, _ body: (A, B, C) -> Y) -> (value: Y, gradient: (A, B, C)) {
    let a = a.node.independent, b = b.node.independent, c = c.node.independent, y = body(A(node: a), B(node: b), C(node: c)), all = y.node.gradients(to: [a, b, c])
    return (y, (A(slope: all[0]), B(slope: all[1]), C(slope: all[2])))
}
/// The same value, which counts as a constant for whoever asks for a gradient: because it is meant to be one, or because what would come of it is zero in the end.
public func withoutGradient<V: FractionValue>(_ x: V) -> V { x.node.isKnown ? x : V(node: Recording.add(.reinterpret, V.shaderType, x.node, x: 1)) }

extension FractionValue {
    fileprivate init(slope n: Node?) { self.init(node: n.map { $0.converted(to: Self.shaderType.scalar) } ?? Self().node) }
}

// MARK: For who works with nodes

extension Node {
    /// The same value, but what is made of it doesn't count as made of anything else.
    public var independent: Node { Recording.node(type) { $0.add(Instruction(.reinterpret, type, isKnown ? $0.constant(Constant(type, bits)) : ref)) } }

    /// How much this value changes with each of `others`, which were there before it, or nil if it doesn't.
    ///
    /// None of them counts as made of another. All slopes are as precise as a `float`, also those of numbers with 16 bits, so that small ones don't vanish.
    /// - Parameter share: How much what you are after changes with this value: as many `float`s as it has lanes. Without it, it is this value itself, or the sum of its lanes.
    public func gradients(times share: Node? = nil, to others: [Node]) -> [Node?] {
        precondition(type.form == .number && type.scalar.isFloat, "only fractions have a gradient")
        guard !isKnown, let first = others.lazy.filter({ !$0.isKnown }).map({ $0.ref.index }).min() else { return others.map { _ in nil } }
        var way = WayBack(from: self, to: others, first)
        return way.gone(share ?? Node(every: type.with(.float), UInt64(Float(1).bitPattern)))
    }
}

private func resolved(_ r: Ref) -> Ref { Recording.with { $0.resolved(r) } }
/// An operand as it is, and as a `float`.
private func node(_ r: Ref) -> Node { Recording.node(of: resolved(r)) }
private func value(_ r: Ref) -> Node { node(r).converted(to: .float) }

/// The steps from some values to one that was made of them, backwards.
private struct WayBack {
    private enum Part: UInt8 { case no, yes, one }
    /// The step that the first of both lists is for.
    private let first: Int, end: Node, others: [Node]
    /// Which steps are made of the values, and which are one of them, and how much the end changes with each.
    private var parts: [Part], slopes: [Node?]

    init(from y: Node, to others: [Node], _ first: Int) {
        self.first = first; end = y; self.others = others
        let count = max(y.ref.index - first + 1, 1)
        slopes = [Node?](repeating: nil, count: count)
        parts = Recording.with { r in
            var all = [Part](repeating: .no, count: count)
            for o in others where !o.isKnown && o.ref.index - first < count { all[o.ref.index - first] = .one }
            for n in 0..<count where all[n] == .no {
                let i = r.program.instructions[first + n]
                func isPart(_ ref: Ref) -> Bool { let ref = r.resolved(ref); return ref.isInstruction && ref.index >= first && ref.index < first + n && all[ref.index - first] != .no }
                // Whole numbers made of fractions are as good as constants, as long as they aren't their bits.
                guard i.type.form == .number, i.type.scalar.isFloat || [.reinterpret, .and, .or, .xor].contains(i.op), !(i.op == .reinterpret && i.x == 1) else { continue }
                if isPart(i.a) || isPart(i.b) || i.op != .select && isPart(i.c) || i.op.takesMany && stride(from: Int(i.x), to: Int(i.x + i.y), by: i.op == .phi ? 2 : 1).contains(where: { isPart(r.program.operands[$0]) }) { all[n] = .yes }
            }
            return all
        }
    }

    mutating func gone(_ share: Node) -> [Node?] {
        if parts[slopes.count - 1] != .no, end.ref.index == first + slopes.count - 1 { slopes[slopes.count - 1] = share }
        for n in slopes.indices.reversed() where parts[n] == .yes { if let g = slopes[n] { slopes[n] = nil; back(through: first + n, g) } }
        return others.map { $0.isKnown || $0.ref.index - first >= slopes.count ? nil : slopes[$0.ref.index - first] }
    }

    // MARK: What belongs to an operand

    private func isPart(_ r: Ref) -> Bool { let r = resolved(r); return r.isInstruction && r.index >= first && r.index - first < parts.count && parts[r.index - first] != .no }
    private mutating func give(_ r: Ref, _ slope: @autoclosure () -> Node) {
        guard isPart(r) else { return }
        let n = resolved(r).index - first, new = slope()
        slopes[n] = slopes[n].map { $0 + new } ?? new
    }

    /// Passes on what step `n` is worth. `g` is how much the end changes with it.
    private mutating func back(through n: Int, _ g: Node) {
        let i = Recording.with { $0.program.instructions[n] }, t = g.type, zero = Node(every: t, 0)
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
        case .reinterpret where node(i.a).type.scalar.isFloat: give(i.a, g)
        case .splat: give(i.a, Recording.add(.call, t.lane, g, number(1), function: .dot))
        case .extract: give(i.a, Recording.add(.insert, node(i.a).type.with(.float), Node(every: node(i.a).type.with(.float), 0), g, x: Int(i.x)))
        case .insert: give(i.a, Recording.add(.insert, t, g, number(0, t.lane), x: Int(i.x))); give(i.b, Recording.add(.extract, t.lane, g, x: Int(i.x)))
        case .shuffle:
            for (source, r) in [i.a, i.b].enumerated() where isPart(r) {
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
            let sine = resolved(i.b), from = Recording.with { sine.isInstruction ? $0.program.instructions[sine.index] : nil }
            guard let from, from.op == .call, from.function == .sincos else { fail("memory") }
            give(from.a, -(g * value(sine)))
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
        case .phi: fail("an `If` or a loop: choose with `select`")
        case .reinterpret: fail("the bits of a number")
        default: fail("something that isn't arithmetic (\(i.op.rawValue))")
        }
    }
    private func fail(_ what: String) -> Never { preconditionFailure("a gradient can't go back through " + what) }
}

extension Node {
    /// Each of its lanes as a `float`, and `float`s as the lanes of one value.
    public var floats: [float] { let x = converted(to: .float); return type.lanes == 1 ? [float(node: x)] : (0..<Int(type.lanes)).map { float(.extract, x, x: $0) } }
    public init(floats lanes: [float]) {
        precondition(1...4 ~= lanes.count, "a value has up to four lanes")
        let t = ValueType(.float, lanes.count)
        self = lanes.count == 1 ? lanes[0].node : lanes.enumerated().reduce(Node(every: t, 0)) { Recording.add(.insert, t, $0, $1.element.node, x: $1.offset) }
    }
}
extension Scalar {
    /// The bits of a small number.
    fileprivate func bits(of x: Double) -> UInt64 {
        switch self { case .half: UInt64(Float16(x).bitPattern); case .bfloat: UInt64(BFloat16(Float(x)).bitPattern); default: UInt64(Float(x).bitPattern) }
    }
}
extension Node {
    fileprivate func converted(to scalar: Scalar) -> Node { type.scalar == scalar ? self : Recording.add(.convert, type.with(scalar), self) }
    /// Whether it is this number in all lanes.
    private func isKnown(_ x: Float) -> Bool { isKnown && (0..<Int(type.lanes)).allSatisfy { bits[$0] == UInt64(x.bitPattern) } }

    // What slopes are made of.
    fileprivate static func + (a: Node, b: Node) -> Node { Recording.add(.add, a.type, a, b) }
    fileprivate static func - (a: Node, b: Node) -> Node { Recording.add(.subtract, a.type, a, b) }
    fileprivate static func * (a: Node, b: Node) -> Node { a.isKnown(1) ? b : b.isKnown(1) ? a : Recording.add(.multiply, a.type, a, b) }
    fileprivate static func / (a: Node, b: Node) -> Node { Recording.add(.divide, a.type, a, b) }
    fileprivate static prefix func - (a: Node) -> Node { a * Node(every: a.type, UInt64(Float(-1).bitPattern)) }
}
