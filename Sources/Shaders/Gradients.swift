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
/// It goes through everything that is done with fractions, through `select`, and through each `If` and each loop, however often that goes round. Those are done once more, and for every number
/// that comes in from outside something is added to each of their steps: so it is best if few do. It can't go through what changes memory in there, and the shader isn't made then. What is
/// read from memory counts as a constant, and so do the pixels of a texture, but not where one looks at it: between them it goes from one to the next.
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

/// A value whose way back you say yourself: because you know a shorter one, or one that doesn't overflow, or because you want another slope than it has.
///
///     let p = 1 / (1 + exp(-x))
///     withGradient(of: log(1 + exp(x)), to: x) { $0 * p }                         // no ∞ divided by ∞ where x is large
///     withGradient(of: round(x), to: x) { $0 }                                    // as if it hadn't been rounded
///     withGradient(of: x, to: x) { clamp($0, -1, 1) }                             // the same value, and never a large slope
///
/// - Parameters:
///   - y: The value. How it was made doesn't matter for the gradient any more.
///   - x: What it is to count as made of.
///   - back: Is given how much the end changes with `y`, and says how much it changes with `x`. Slopes have the lanes of the value, and are always `float`s. It may use all values that
///     are there where `y` is.
public func withGradient<X: FractionValue, Y: FractionValue>(of y: Y, to x: X, _ back: @escaping @Sendable (_ slope: Y.Slope) -> X.Slope) -> Y {
    Y(node: Recording.node(y.node, to: [x.node]) { [back(Y.Slope(node: $0)).node] })
}
public func withGradient<A: FractionValue, B: FractionValue, Y: FractionValue>(of y: Y, to a: A, _ b: B, _ back: @escaping @Sendable (_ slope: Y.Slope) -> (A.Slope, B.Slope)) -> Y {
    Y(node: Recording.node(y.node, to: [a.node, b.node]) { let all = back(Y.Slope(node: $0)); return [all.0.node, all.1.node] })
}
public func withGradient<A: FractionValue, B: FractionValue, C: FractionValue, Y: FractionValue>(of y: Y, to a: A, _ b: B, _ c: C, _ back: @escaping @Sendable (_ slope: Y.Slope) -> (A.Slope, B.Slope, C.Slope)) -> Y {
    Y(node: Recording.node(y.node, to: [a.node, b.node, c.node]) { let all = back(Y.Slope(node: $0)); return [all.0.node, all.1.node, all.2.node] })
}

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

func resolved(_ r: Ref) -> Ref { Recording.with { $0.resolved(r) } }
func instruction(_ n: Int) -> Instruction { Recording.with { $0.program.instructions[n] } }
func fail(_ what: String) -> Never { preconditionFailure("a gradient can't go through " + what) }

// MARK: - From the end to the beginning

/// The steps from some values to one that was made of them, backwards.
private struct WayBack {
    private enum Part: UInt8 { case no, yes, one }
    /// The step that the first of both lists is for.
    private let first: Int, end: Node, others: [Node]
    /// Which steps are made of the values, and which are one of them, and how much the end changes with each.
    private var parts: [Part], slopes: [Node?]
    /// Pieces with branches and loops on the way. One can't go through them from their end, as nobody knows any more which way it was.
    private var pieces: [Range<Int>]

    init(from y: Node, to others: [Node], _ first: Int) {
        self.first = first; end = y; self.others = others
        let pieces = Recording.with { $0.pieces(endingAfter: first) }.filter { $0.lowerBound <= y.ref.index }
        // The end may be in one of them, if it goes through there in any case.
        let count = max(y.ref.index, pieces.last.map { $0.upperBound } ?? 0) - first + 1
        slopes = [Node?](repeating: nil, count: count)
        let ways = Recording.ways
        parts = Recording.with { r in
            var all = [Part](repeating: .no, count: count), isSure = false
            for o in others where !o.isKnown && o.ref.index - first < count { all[o.ref.index - first] = .one }
            while !isSure {
                // What a loop begins with may be made of what comes later.
                isSure = true
                for n in 0..<count where all[n] == .no {
                    let i = r.program.instructions[first + n]
                    func isPart(_ ref: Ref) -> Bool { let ref = r.resolved(ref); return ref.isInstruction && ref.index >= first && ref.index < first + count && all[ref.index - first] != .no }
                    // Whole numbers made of fractions are as good as constants, as long as they aren't their bits.
                    guard i.type.form == .number, i.type.scalar.isFloat || [.reinterpret, .and, .or, .xor].contains(i.op), !(i.op == .reinterpret && i.x == 1) else { continue }
                    let isMade = i.isOwn ? ways[Int(i.y)].to.contains { isPart($0.ref) }
                        : isPart(i.a) || isPart(i.b) || i.op != .select && isPart(i.c) || i.op.takesMany && stride(from: Int(i.x), to: Int(i.x + i.y), by: i.op == .phi ? 2 : 1).contains(where: { isPart(r.program.operands[$0]) })
                    if isMade { all[n] = .yes; if !pieces.isEmpty { isSure = false } }
                }
            }
            return all
        }
        self.pieces = pieces
    }

    mutating func gone(_ share: Node) -> [Node?] {
        for o in others where !o.isKnown && pieces.contains(where: { $0.contains(o.ref.index) }) { fail("what was read or made in an `If` or a loop: do it before, or use a `for` of Swift") }
        if parts[end.ref.index - first] != .no { slopes[end.ref.index - first] = share }
        var n = slopes.count - 1
        while n >= 0 {
            if let piece = pieces.last, piece.upperBound > first + n {
                pieces.removeLast()
                go(through: piece)
                n = piece.lowerBound - first - 1
                continue
            }
            if parts[n] == .yes, let g = slopes[n] {
                let i = instruction(first + n)
                // It belongs to the piece before it.
                if i.op == .phi { if !isBehindPiece(first + n) { fail("a loop that isn't over") } } else { slopes[n] = nil; for s in Step(first + n).shares(of: g, isPart) { give(s.to, s.slope) } }
            }
            n -= 1
        }
        return others.map { $0.isKnown || $0.ref.index - first >= slopes.count ? nil : slopes[$0.ref.index - first] }
    }
    private func isPart(_ r: Ref) -> Bool { r.isInstruction && r.index >= first && r.index - first < parts.count && parts[r.index - first] != .no }
    private mutating func give(_ r: Ref, _ slope: Node) { slopes[r.index - first] = slopes[r.index - first].map { $0 + slope } ?? slope }
    /// Whether the block of an instruction is where the ways of a piece meet again.
    private func isBehindPiece(_ n: Int) -> Bool {
        guard let piece = pieces.last else { return false }
        return Recording.with { r in (piece.upperBound...n).allSatisfy { $0 == piece.upperBound ? r.program.instructions[$0].op == .block : r.program.instructions[$0].op == .phi } }
    }

    // MARK: Through branches and loops

    /// Goes through a piece from its beginning, for each number that comes in from before it. Everything is done once more, and beside each value there is how much that changes with the number.
    private mutating func go(through piece: Range<Int>) {
        var copy = Recording.with { $0.copy(of: piece) }
        let all = copy.piece.lowerBound..<min(copy.piece.upperBound, first + slopes.count), ends = all.filter { slopes[$0 - first] != nil }
        if ends.isEmpty { return }
        /// What a value is made of, as far as slopes go.
        func sources(_ i: Instruction) -> [Ref] {
            (i.op == .phi ? values(comingTo: i) : Step.sources(i)).filter(isPart)
        }
        var begins: [Ref] = []
        for n in all where parts[n - first] != .no { for r in sources(instruction(n)) where r.index < all.lowerBound && !begins.contains(r) { begins.append(r) } }
        var ways = begins.flatMap { r in (0..<Int(Recording.node(of: r).type.lanes)).map { Ahead(from: r, lane: $0, count: all.count) } }
        // First who depends on what: a loop begins with what comes later.
        for w in ways.indices {
            var isSure = false
            while !isSure {
                isSure = true
                for n in all where parts[n - first] != .no && !ways[w].isMade[n - all.lowerBound] {
                    if sources(instruction(n)).contains(where: { $0 == ways[w].from || $0.index >= all.lowerBound && ways[w].isMade[$0.index - all.lowerBound] }) { ways[w].isMade[n - all.lowerBound] = true; isSure = false }
                }
            }
        }
        for n in all {
            if !Recording.with({ $0.copy(n, &copy) }) { fail("an `If` or a loop that changes memory") }
            let i = instruction(n), t = i.type.with(.float)
            for w in ways.indices where ways[w].isMade[n - all.lowerBound] {
                let way = ways[w]
                func slope(_ r: Ref) -> Node? { way.slope(r, all.lowerBound) }
                ways[w].slopes[n - all.lowerBound] = i.op == .phi ? Recording.node(t) { [copy] in $0.phi(t, like: n, copy) } : Step(n).change(now: { copy.now($0) }, slope)
            }
        }
        Recording.with { [copy] in $0.end(copy) }
        for way in ways {
            for n in all where way.isMade[n - all.lowerBound] && instruction(n).op == .phi {
                guard let p = way.slopes[n - all.lowerBound] else { continue }
                let given = values(comingTo: instruction(n)).map { way.slope($0, all.lowerBound) ?? Node(every: p.type, 0) }
                Recording.with { r in let refs = given.map { $0.isKnown ? r.constant(Constant($0.type, $0.bits)) : $0.ref }; r.complete(p.ref, with: refs) }
            }
        }
        // How much the end changes with each of the numbers is what it changes with all that comes out.
        var sums = [Node?](repeating: nil, count: ways.count)
        for n in ends {
            guard let g = slopes[n - first] else { continue }
            slopes[n - first] = nil
            for (w, way) in ways.enumerated() {
                guard let s = way.slopes[n - all.lowerBound] else { continue }
                if !s.isKnown { Recording.with { $0.keep(s.ref) } }
                let part = s.type.lanes == 1 ? g * s : Recording.add(.call, s.type.lane, g, s, function: .dot)
                sums[w] = sums[w].map { $0 + part } ?? part
            }
        }
        for r in begins {
            let mine = ways.indices.filter { ways[$0].from == r }
            if mine.contains(where: { sums[$0] != nil }) { give(r, Node(floats: mine.map { sums[$0].map { float(node: $0) } ?? 0 })) }
        }
    }
    /// What a value is on each way that leads to it.
    private func values(comingTo i: Instruction) -> [Ref] { Recording.with { r in stride(from: Int(i.x), to: Int(i.x + i.y), by: 2).map { r.resolved(r.program.operands[$0]) } } }
    /// One number that comes into a piece, and how much everything in there changes with it.
    private struct Ahead {
        let from: Ref, lane: Int
        var isMade: [Bool], slopes: [Node?]
        init(from r: Ref, lane: Int, count: Int) { from = r; self.lane = lane; isMade = [Bool](repeating: false, count: count); slopes = [Node?](repeating: nil, count: count) }
        func slope(_ r: Ref, _ start: Int) -> Node? {
            if r == from { var bits = SIMD4<UInt64>.zero; bits[lane] = UInt64(Float(1).bitPattern); return Node(known: Recording.node(of: r).type.with(.float), bits) }
            return r.isInstruction && r.index >= start ? slopes[r.index - start] : nil
        }
    }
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
