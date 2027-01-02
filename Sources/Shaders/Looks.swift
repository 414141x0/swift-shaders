// Shaders/Looks.swift
// How much what one sees of a texture changes with where one looks.

import ShaderIR

/// A look at a texture, and others a little beside it.
///
/// Only the GPU knows how it goes from one pixel to the next: that is a matter of the sampler, of levels, and of edges. So it is asked, a quarter of a pixel to both sides. Between two pixels it goes in a
/// straight line, and then this is the slope. Where the line bends, in the middle of a pixel, it is a mean of both slopes there.
struct Looks {
    private let step: Instruction, look: Look, operands: [Ref], now: (Ref) -> Ref
    /// The sampler, if the shader brings it with it.
    private let sampler: UInt64?

    init(_ i: Instruction, now: @escaping (Ref) -> Ref) {
        step = i; self.now = now
        operands = Recording.with { r in (Int(i.x)..<Int(i.x + i.y)).map { r.resolved(r.program.operands[$0]) } }
        look = Recording.with { r in r.known(r.resolved(i.b)).flatMap { Look(rawValue: $0.uint) } } ?? .fitting
        let s = operands[0].isInstruction ? instruction(operands[0].index) : nil
        sampler = s?.op == .fixedSampler ? UInt64(UInt32(bitPattern: s!.x)) | UInt64(UInt32(bitPattern: s!.y)) << 32 : nil
    }
    private var place: Ref { operands[1] }
    private var level: Ref? { look == .level || look == .bias ? operands[5] : nil }
    /// Whether what one sees stays the same until the next pixel comes, or the next level.
    private var hasSteps: Bool { look == .gather || sampler.map { $0 >> 9 & 15 == 0 } ?? false }
    private var hasLevelSteps: Bool { sampler.map { $0 >> 13 & 3 != 2 } ?? false }
    private func node(_ r: Ref) -> Node { Recording.node(of: now(resolved(r))) }

    /// What is seen from another place, or on another level.
    private func seen(at place: [float]? = nil, level: float? = nil) -> [float] {
        var all = operands.map(node)
        if let place { all[1] = Node(floats: place) }
        if let level { all[5] = level.node }
        return Recording.add(.sample, step.type, node(step.a), node(step.b), node(step.c), many: all).floats
    }
    /// A quarter of a pixel, in each direction.
    private var quarter: [float] {
        let texture = node(step.a), place = node(place).floats.map { withoutGradient($0) }, none = uint(0).node
        func size(_ f: TextureFact) -> float { float(uint(.textureFact, texture, none, x: Int(f.rawValue))) }
        var pixel: [float]
        if let s = sampler, s >> 15 & 1 != 0 { pixel = place.map { _ in 1 } } else if texture.type.shape.form == .cube {
            // A side of a cube is two long, if it is one away from the middle.
            pixel = [float](repeating: 2 * max(abs(place[0]), abs(place[1]), abs(place[2])) / size(.width), count: 3)
        } else { pixel = zip(place, [TextureFact.width, .height, .depth]).map { 1 / size($1) } }
        func steps(_ k: Int) -> [float] { node(operands[k]).floats.map { abs(withoutGradient($0)) } }
        switch look {
        case .gather: break
        case .level:
            // There are fewer on a smaller level.
            if sampler.map({ $0 >> 13 & 3 != 0 }) ?? true, !Recording.with({ r in r.known(operands[5])?.isZero ?? false }) { let n = exp2(clamp(withoutGradient(float(node: node(operands[5]))), 0, size(.levels) - 1)); pixel = pixel.map { $0 * n } }
        case .steps: pixel = zip(pixel, zip(steps(5), steps(6))).map { max($0, $1.0, $1.1) }
        case .fitting, .bias: pixel = zip(pixel, place).map { max($0, abs(dfdx($1)), abs(dfdy($1))) }
        }
        return pixel.map { $0 * 0.25 }
    }
    private func check(_ isWanted: (Ref) -> Bool) { for r in [operands[4]] + (look == .steps ? [operands[5], operands[6]] : []) where isWanted(r) { fail("how a texture's level is found: say which one it is") } }

    /// How much what is seen changes, if the place and the level do.
    func change(_ slope: (Ref) -> Node?) -> Node? {
        check { slope($0) != nil }
        var sums: [float]?
        func add(_ x: [float]) { sums = sums.map { zip($0, x).map { $0 + $1 } } ?? x }
        if !hasSteps, let way = slope(place)?.floats {
            // As far as a quarter of a pixel is in the direction in which most of them are crossed.
            let far = zip(way, quarter).map { abs(withoutGradient($0)) / $1 }, most = far.dropFirst().reduce(far[0]) { max($0, $1) }, by = way.map { $0 / max(most, 1e-30) }, at = node(place).floats
            add(zip(seen(at: zip(at, by).map { $0 + $1 }), seen(at: zip(at, by).map { $0 - $1 })).map { ($0 - $1) * most * 0.5 })
        }
        if !hasLevelSteps, let l = level, let way = slope(l) { let at = float(node: node(l)), way = float(node: way); add(zip(seen(level: at + 0.25), seen(level: at - 0.25)).map { ($0 - $1) * way * 2 }) }
        return sums.map { Node(floats: $0) }
    }
    /// How much the end changes with the place and with the level, if it changes by `g` with what is seen.
    func shares(of g: Node, _ isWanted: (Ref) -> Bool) -> [(to: Ref, slope: Node)] {
        check(isWanted)
        let g = g.floats
        func part(_ more: [float], _ less: [float]) -> float { let all = zip(g, zip(more, less)).map { $0 * ($1.0 - $1.1) }; return all.dropFirst().reduce(all[0]) { $0 + $1 } }
        var all: [(to: Ref, slope: Node)] = []
        if !hasSteps, isWanted(place) {
            let at = node(place).floats, quarter = quarter
            func moved(_ k: Int, _ by: float) -> [float] { var p = at; p[k] += by; return p }
            all.append((place, Node(floats: at.indices.map { k in part(seen(at: moved(k, quarter[k])), seen(at: moved(k, -quarter[k]))) / (2 * quarter[k]) })))
        }
        if !hasLevelSteps, let l = level, isWanted(l) { let at = float(node: node(l)); all.append((l, (part(seen(level: at + 0.25), seen(level: at - 0.25)) * 2).node)) }
        return all
    }
}
