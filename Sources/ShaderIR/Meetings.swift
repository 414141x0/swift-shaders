// ShaderIR/Meetings.swift
// Rays that ask about what they meet, while it moves. A GPU can't stop such a ray to ask: it calls a function for each triangle, box or curve instead.
// So what a program does with a candidate is taken out of it here and becomes these functions. What they need to know goes along with the ray, and what they change comes back with it.

/// What the GPU tells a function that it calls on the way of a ray.
public enum RayInput: UInt8, BitwiseCopyable, Sendable {
    case distance, far, primitive, geometry, instance, label, place, isFront, isOpaque, alongCurve, origin, direction, data
    /// Four columns in memory, and lists of instances with their length, if scenes are inside of each other.
    case toObject, toWorld, instances, depth, labels, depthOfLabels
    /// What goes along with the ray.
    case load
}

/// What a function is that the GPU calls on the way of a ray.
public struct Meeting: Equatable, Sendable {
    /// A triangle, a box or a curve.
    public var kind: RayAnswer
    /// How the ray is followed, whether through a scene, and what of it anybody wants to know: bit `n` is the `RayFact` with this number.
    public var rules: RayRules, isScene: Bool, facts: UInt32
    /// How much goes along.
    public var byteCount: Int
    /// Where the GPU looks for it among all functions of a pipeline. The host puts 64 bits there that say which one it is.
    public var place: Int

    /// Each stage of a pipeline has places of its own, and each of its rays has one for each kind of thing. Those of a ray have to begin at a multiple of 64 bytes, so five of eight stay empty:
    /// otherwise the GPUs of the Apple 10 family ask nobody, though those before don't mind.
    static let perRay = 8, perStage = 192
    static func first(_ stage: Stage) -> Int { stage == .fragment ? 2 * perStage : stage == .mesh ? perStage : 0 }
    public static var mostPlaces: Int { 3 * perStage }
}

extension Program {
    private func asks(_ i: Instruction) -> Bool { i.op == .search && RayRules(bits: constants[i.b.index].uint).hasTime }

    /// The program without rays that ask while something moves, and behind it the functions that it needs for them.
    public func split() -> [Program] {
        var main = self, functions: [Program] = [], ray = 0
        while let n = main.instructions.firstIndex(where: main.asks) {
            let cut = Cut(main, search: n, first: Meeting.first(stage) + Meeting.perRay * ray)
            functions += cut.functions
            main = cut.rest
            ray += 1
        }
        precondition(ray * Meeting.perRay <= Meeting.perStage, "a shader can have \(Meeting.perStage / Meeting.perRay) rays that ask while something moves")
        return [main] + functions
    }
}

/// Another program, made of pieces of one.
private struct Copy {
    let from: Program
    var to: Program
    /// What the values of the old one are in the new one.
    var places: [Ref], phis: [Int] = []

    init(_ p: Program, into to: Program) { from = p; self.to = to; self.to.instructions = []; self.to.operands = []; places = [Ref](repeating: .none, count: p.instructions.count) }

    subscript(_ r: Ref) -> Ref { r.isInstruction ? places[r.index] : r }
    @discardableResult mutating func put(_ op: Op, _ type: ValueType = .nothing, _ a: Ref = .none, _ b: Ref = .none, _ c: Ref = .none, x: Int = 0, y: Int = 0) -> Ref {
        to.instructions.append(Instruction(op, type, a, b, c, x: Int32(truncatingIfNeeded: x), y: Int32(truncatingIfNeeded: y)))
        return Ref(instruction: to.instructions.count - 1)
    }
    @discardableResult mutating func put(_ op: Op, _ type: ValueType = .nothing, _ a: Ref = .none, _ b: Ref = .none, many: [Ref]) -> Ref {
        to.operands += many
        return put(op, type, a, b, x: to.operands.count - many.count, y: many.count)
    }
    mutating func known(_ type: ValueType, _ x: Int) -> Ref { to.constants.append(Constant(type, [UInt64(x), 0, 0, 0])); return Ref(constant: to.constants.count - 1) }
    mutating func known(_ x: Int) -> Ref { known(.uint, x) }
    mutating func input(_ i: Input, _ type: ValueType) -> Ref {
        if let n = to.inputs.firstIndex(where: { $0.0 == i }) { return put(.input, type, x: n) }
        to.inputs.append((i, type))
        return put(.input, type, x: to.inputs.count - 1)
    }
    /// What an instruction of the old program does, done by the new one. What it takes is there already, except for what comes back to the beginning of a loop.
    mutating func copy(_ n: Int) {
        var i = from.instructions[n]
        if i.type == .nothing && !i.hasEffect { return }
        (i.a, i.b, i.c) = (self[i.a], self[i.b], self[i.c])
        if i.op.takesMany || i.op == .choose {
            let many = from.operands[Int(i.x)..<Int(i.x + i.y)]
            i.x = Int32(truncatingIfNeeded: to.operands.count)
            if i.op == .phi { phis.append(to.instructions.count) }
            to.operands += i.op == .phi || i.op == .choose ? Array(many) : many.map { self[$0] }
        }
        to.instructions.append(i)
        places[n] = Ref(instruction: to.instructions.count - 1)
    }
    consuming func finished() -> Program {
        for n in phis { let i = to.instructions[n]; for k in stride(from: Int(i.x), to: Int(i.x + i.y), by: 2) { to.operands[k] = self[to.operands[k]] } }
        to.blockCount = to.instructions.count { $0.op == .block }
        return to
    }
}

/// What goes along with a ray: values of several types, one behind the other.
private struct Load {
    private var types: [ValueType] = []
    mutating func add(_ t: ValueType) -> Int { types.append(t.form == .number && t.scalar == .bool ? t.with(.uint8) : t); return types.count - 1 }
    var byteCount: Int { (types.reduce(0) { $0 + $1.byteCount } + 15) & ~15 }
    /// The large ones come first, so that there is nothing between them.
    private func offset(_ n: Int) -> Int {
        let size = types[n].byteCount
        return types.indices.reduce(0) { types[$1].byteCount > size || (types[$1].byteCount == size && $1 < n) ? $0 + types[$1].byteCount : $0 }
    }
    private func address(_ n: Int, at load: Ref, _ c: inout Copy) -> Ref {
        c.put(.address, .pointer(to: types[n].form == .number ? types[n] : ValueType(.uint8), in: c.to.type(of: load).space), load, y: offset(n))
    }
    func put(_ v: Ref, _ n: Int, at load: Ref, _ c: inout Copy) {
        let t = types[n], v = c.to.type(of: v) == t ? v : c.put(.convert, t, v)
        c.put(.store, .nothing, address(n, at: load, &c), v, y: min(t.byteCount, 16))
    }
    func take(_ n: Int, as type: ValueType, at load: Ref, _ c: inout Copy) -> Ref {
        let v = c.put(.load, types[n], address(n, at: load, &c), y: min(types[n].byteCount, 16))
        return types[n] == type ? v : c.put(.convert, type, v)
    }
}

/// The piece of a program that asks about what one ray meets, and how it is taken out.
///
///     before             before
///     head: step? ↘      head: puts what the functions need into the load, follows the ray, and takes out what they changed
///     body    │     →    end: after
///     again ↗ │
///     end: after         and as functions: body
private struct Cut {
    private let program: Program, search: Ref, first: Int, rules: RayRules
    /// Where the loop begins, where it goes on if there is a candidate, and where what comes after it begins. Then what is done for each candidate.
    private let head: Int, branch: Int, end: Int, body: [Int]
    private var load = Load()
    /// What is known outside and needed inside, the variables that may change, and those that are others if somebody leaves in the middle.
    private var given: [(value: Ref, place: Int)] = [], changing: [(phi: Int, place: Int)] = [], leaving: [(phi: Int, place: Int)] = []
    /// Where it says that nobody is to be asked any more: 1 after `stop`, 2 if somebody has left. The GPU goes on until something is taken.
    private var ending: Int?
    private let arguments: Int

    private static let bytes = ValueType(.uint8), float = ValueType(.float)
    private var all: [Instruction] { program.instructions }

    init(_ p: Program, search n: Int, first: Int) {
        program = p; search = Ref(instruction: n); self.first = first; rules = RayRules(bits: p.constants[p.instructions[n].b.index].uint)
        func next(_ from: Int, _ isIt: (Instruction) -> Bool) -> Int { p.instructions[from...].firstIndex(where: isIt) ?? p.instructions.count - 1 }
        let step = next(n) { $0.op == .step && $0.a == Ref(instruction: n) }, branch = next(step) { $0.op == .branch }, nobody = p.instructions[branch].x
        let out = next(branch) { $0.op == .block && $0.x == nobody }, over = next(out) { $0.op == .jump }, after = p.instructions[over].x
        head = p.instructions[..<step].lastIndex { $0.op == .block } ?? 0
        self.branch = branch
        end = next(over) { $0.op == .block && $0.x == after }
        body = (branch + 1..<end).filter { !(out...over ~= $0) && p.instructions[$0].op != .input && (p.instructions[$0].type != .nothing || p.instructions[$0].hasEffect) }
        arguments = load.add(.pointer(to: Self.bytes, in: .constant))

        for p in phis(from: head) { changing.append((p, load.add(all[p].type))) }
        let isLeft = !jumps(to: end).isEmpty
        if isLeft || body.contains(where: { [search] in p.instructions[$0].op == .answer && p.instructions[$0].a == search && p.instructions[$0].x == RayAnswer.stop.rawValue }) { ending = load.add(.uint) }
        if isLeft { for p in phis(from: end) { leaving.append((p, load.add(all[p].type))) } }
        var seen = [Bool](repeating: false, count: all.count)
        func need(_ r: Ref, _ s: inout Cut) {
            guard s.isOutside(r), !seen[r.index] else { return }
            seen[r.index] = true
            let i = s.all[r.index]
            if s.isFoundAgain(r) { for v in s.values(i) { need(v, &s) }; return }
            precondition(i.type.form == .number || (i.type.form == .pointer && (i.type.space == .device || i.type.space == .constant)),
                         "a ray that asks while something moves can't take memory of a thread or a group along: make the room where it asks, or use `@Local`")
            s.given.append((r, s.load.add(i.type)))
        }
        for v in needed { need(v, &self) }
    }

    /// Whether a value is made outside. What the GPU tells the program is there everywhere.
    private func isOutside(_ r: Ref) -> Bool { r.isInstruction && r != search && (!(head..<end ~= r.index) || all[r.index].op == .input) }
    private func values(_ i: Instruction) -> [Ref] {
        [i.a, i.b, i.c] + (i.op.takesMany ? stride(from: Int(i.x), to: Int(i.x + i.y), by: i.op == .phi ? 2 : 1).map { program.operands[$0] } : [])
    }
    private func phis(from block: Int) -> [Int] { all.indices[(block + 1)...].prefix { all[$0].op == .phi || (all[$0].type == .nothing && !all[$0].hasEffect) }.filter { all[$0].op == .phi } }
    private func jumps(to block: Int) -> [Int] { body.filter { all[$0].op == .jump && all[$0].x == all[block].x } }
    /// What a variable is when one comes from a block.
    private func value(_ phi: Int, from label: Int32) -> Ref {
        let i = all[phi]
        return stride(from: Int(i.x), to: Int(i.x + i.y), by: 2).first { program.operands[$0 + 1].rawValue == label }.map { program.operands[$0] } ?? .none
    }
    /// The block that an instruction is in.
    private func label(of n: Int) -> Int32 { all[...n].last { $0.op == .block }?.x ?? 0 }
    /// All that the functions have to know.
    private var needed: [Ref] {
        body.flatMap { values(all[$0]) } + jumps(to: head).flatMap { n in changing.map { value($0.phi, from: label(of: n)) } } + jumps(to: end).flatMap { n in leaving.map { value($0.phi, from: label(of: n)) } }
    }
    /// What is as quick to find again as to take along, or can't go along: textures, samplers, and what the program was given.
    private func isFoundAgain(_ r: Ref) -> Bool {
        let i = all[r.index]
        return switch i.op {
        case .arguments, .fixedSampler, .table, .handle: true
        case .address: i.type.space == .constant && i.a.isInstruction && isFoundAgain(i.a) && !i.b.isInstruction
        case .load: (i.type.form != .number && i.type.form != .pointer) || isFoundAgain(i.a)
        default: false
        }
    }
    /// What anybody wants to know about what the ray meets.
    private var facts: UInt32 { all.reduce(0) { $1.op == .rayFact && $1.a == search ? $0 | 1 << UInt32(truncatingIfNeeded: $1.x) : $0 } }

    /// The program without what it asks.
    var rest: Program {
        var c = Copy(program, into: program), room = Ref.none
        for n in 0..<head where n != search.index {
            c.copy(n)
            // Rooms belong to the first block: somebody may come here many times.
            if n == 0 { room = c.put(.address, .pointer(to: Self.bytes, in: .thread), c.put(.room, .pointer(to: ValueType(.uint32, 4), in: .thread), x: load.byteCount / 16)) }
        }
        c.copy(head)
        for n in head..<end where all[n].op == .input { c.copy(n) }
        // The program may not need them by itself.
        load.put(c.put(.arguments, .pointer(to: Self.bytes, in: .constant)), arguments, at: room, &c)
        for g in given { load.put(c[g.value], g.place, at: room, &c) }
        for v in changing { load.put(c[program.operands[Int(all[v.phi].x)]], v.place, at: room, &c) }
        if let ending { load.put(c.known(0), ending, at: room, &c) }

        let i = all[search.index], functions = c.put(.address, .pointer(to: Self.bytes, in: .device), c.input(.rayFunctions, .pointer(to: Self.bytes, in: .device)), y: 8 * first)
        let about = (Int(i.x)..<Int(i.x + i.y)).map { c[program.operands[$0]] } + [functions, room, c.known(load.byteCount), c.known(Int(facts))]
        c.places[search.index] = c.put(.trace, ValueType(form: .hit), c[i.a], i.b, many: about)
        for v in changing { c.places[v.phi] = load.take(v.place, as: all[v.phi].type, at: room, &c) }
        for p in phis(from: end) {
            c.places[p] = c[value(p, from: all[branch].x)]
            guard let ending, let other = leaving.first(where: { $0.phi == p }) else { continue }
            let left = c.put(.equal, .bool, load.take(ending, as: .uint, at: room, &c), c.known(2))
            c.places[p] = c.put(.select, all[p].type, load.take(other.place, as: all[p].type, at: room, &c), c.places[p], left)
        }
        c.put(.jump, x: Int(all[end].x))
        for n in end..<all.count where c.places[n] == .none { c.copy(n) }
        return c.finished()
    }

    var functions: [Program] {
        [(RayRules.Kinds.triangles, RayAnswer.triangle), (.boxes, .box), (.curves, .curve)].enumerated().compactMap { n, k in rules.has.contains(k.0) ? function(k.1, place: first + n) : nil }
    }
    private func function(_ kind: RayAnswer, place: Int) -> Program {
        var to = Program(name: program.name + ".meets\(place)", stage: .meeting)
        (to.constants, to.fields, to.tables, to.texts, to.isPrecise) = (program.constants, program.fields, program.tables, program.texts, program.isPrecise)
        to.meeting = Meeting(kind: kind, rules: rules, isScene: program.type(of: all[search.index].a).detail == 1, facts: facts, byteCount: load.byteCount, place: place)
        var c = Copy(program, into: to)
        let start = (all.map { $0.op == .block ? $0.x : 0 }.max() ?? 0) + 1, over = Int(start) + 1, words = ValueType.pointer(to: .uint, in: .thread)
        c.put(.block, x: Int(start))
        // The driver wants each list together with its length.
        if rules.levels > 1 { for (i, t) in [(RayInput.instances, words), (.depth, Self.bytes), (.labels, words), (.depthOfLabels, Self.bytes)] { _ = c.input(.ofRay(i), t) } }
        let load = c.input(.ofRay(.load), .pointer(to: Self.bytes, in: .ray)), arguments = self.load.take(self.arguments, as: .pointer(to: Self.bytes, in: .constant), at: load, &c)
        // Whether it is taken, whether the ray goes on, and how far away the nearest is that was taken.
        let isTaken = c.put(.room, words, x: 2), goesOn = c.put(.address, words, isTaken, y: 4), distance = c.put(.room, .pointer(to: Self.float, in: .thread), x: 1), (no, yes) = (c.known(0), c.known(1))
        c.put(.store, .nothing, isTaken, no); c.put(.store, .nothing, goesOn, yes)
        c.put(.store, .nothing, distance, c.input(.ofRay(.far), Self.float))
        for g in given { c.places[g.value.index] = self.load.take(g.place, as: program.type(of: g.value), at: load, &c) }
        for v in changing { c.places[v.phi] = self.load.take(v.place, as: all[v.phi].type, at: load, &c) }
        func find(_ r: Ref, _ c: inout Copy) {
            guard isOutside(r), c.places[r.index] == .none else { return }
            if all[r.index].op == .arguments { c.places[r.index] = arguments; return }
            for v in values(all[r.index]) { find(v, &c) }
            c.copy(r.index)
            // This one has no arguments by itself.
            if all[r.index].op == .handle { c.to.instructions[c.to.instructions.count - 1].c = arguments }
        }
        for v in needed { find(v, &c) }
        func stop(_ why: Int, _ c: inout Copy) { c.put(.store, .nothing, goesOn, no); if let ending { self.load.put(c.known(why), ending, at: load, &c) } }
        if let ending { c.put(.branch, .nothing, c.put(.equal, .bool, self.load.take(ending, as: .uint, at: load, &c), no), x: Int(all[branch].y), y: over) } else { c.put(.jump, x: Int(all[branch].y)) }

        let inside = Set(body.filter { all[$0].op == .block }.map { all[$0].x })
        for n in body {
            let i = all[n]
            switch i.op {
            case .rayFact where i.a == search: c.places[n] = fact(i, kind, distance, &c)
            case .answer where i.a == search:
                if i.x == RayAnswer.stop.rawValue { stop(1, &c) }
                if i.x == kind.rawValue { c.put(.store, .nothing, isTaken, yes); if kind == .box { c.put(.store, .nothing, distance, c[i.b]) } }
            case .jump where i.x == all[head].x:
                // All at once, as one may be what another was.
                for v in changing { self.load.put(c[value(v.phi, from: label(of: n))], v.place, at: load, &c) }
                c.put(.jump, x: over)
            case .jump where i.x == all[end].x:
                for v in leaving { self.load.put(c[value(v.phi, from: label(of: n))], v.place, at: load, &c) }
                stop(2, &c)
                c.put(.jump, x: over)
            default:
                precondition(i.op != .jump || inside.contains(i.x), "what a ray asks can't leave what is around it: use `stop`")
                precondition(isAllowed(i), "a ray that asks while something moves can't wait for others, look at a texture without saying which level, or follow another ray while it asks")
                c.copy(n)
                if i.op == .handle { c.to.instructions[c.to.instructions.count - 1].c = arguments }
            }
        }
        c.put(.block, x: over)
        var results = [isTaken, goesOn].map { c.put(.notEqual, .bool, c.put(.load, .uint, $0), no) }
        c.to.outputs = [(.isTaken, .bool), (.goesOn, .bool)]
        if kind == .box { results.append(c.put(.load, Self.float, distance)); c.to.outputs.append((.takenAt, Self.float)) }
        c.put(.leave, many: results)
        return c.finished()
    }
    private func isAllowed(_ i: Instruction) -> Bool {
        switch i.op {
        case .trace, .search, .step, .answer, .rayFact, .barrier, .discard, .groupRoom, .tilePixel, .readTarget, .writeTarget, .interpolate, .setMesh, .payload, .invoke: false
        case .sample: [Look.level, .steps, .gather].contains(Look(rawValue: program.constants[i.b.index].uint) ?? .fitting)
        case .call: !i.function.isOfMany
        default: true
        }
    }
    /// What the program asks about the candidate. The GPU tells each function only what there is of its kind of thing.
    private func fact(_ i: Instruction, _ kind: RayAnswer, _ distance: Ref, _ c: inout Copy) -> Ref {
        let fact = RayFact(rawValue: i.x) ?? .kind, three = ValueType(.float, 3)
        func given(_ input: RayInput, _ c: inout Copy) -> Ref { c.input(.ofRay(input), i.type) }
        func only(_ kinds: [RayAnswer], _ input: RayInput, _ c: inout Copy) -> Ref { kinds.contains(kind) ? given(input, &c) : c.known(i.type, 0) }
        func column(_ n: Int32, _ input: RayInput, _ c: inout Copy) -> Ref {
            let p = c.input(.ofRay(input), .pointer(to: three, in: .thread))
            return c.put(.load, three, c.put(.address, .pointer(to: three, in: .thread), p, c.known(Int(n)), x: 16))
        }
        func level(_ one: RayInput, _ many: RayInput, _ c: inout Copy) -> Ref {
            if rules.levels == 1 { return given(one, &c) }
            return c.put(.load, .uint, c.put(.address, .pointer(to: .uint, in: .thread), c.input(.ofRay(many), .pointer(to: .uint, in: .thread)), c[i.b], x: 4))
        }
        // What was taken so far is only asked for to compare how far away it is. Where nothing was, that is as far as the ray goes.
        if i.y == 0 { return fact == .kind ? c.known(1) : c.put(.load, Self.float, distance) }
        return switch fact {
        case .kind: c.known(kind == .triangle ? 1 : kind == .box ? 2 : 3)
        case .distance: only([.triangle], .distance, &c)
        case .curveDistance: only([.curve], .distance, &c)
        case .primitive: given(.primitive, &c)
        case .geometry: given(.geometry, &c)
        case .data: given(.data, &c)
        case .instance: level(.instance, .instances, &c)
        case .label: level(.label, .labels, &c)
        case .depth: c.put(.convert, i.type, c.input(.ofRay(.depth), Self.bytes))
        case .place: only([.triangle], .place, &c)
        case .isFront: only([.triangle], .isFront, &c)
        case .alongCurve: only([.curve], .alongCurve, &c)
        case .origin: given(.origin, &c)
        case .direction: given(.direction, &c)
        case .isOpen: kind == .box ? c.put(.equal, .bool, given(.isOpaque, &c), c.known(.bool, 0)) : c.known(.bool, 0)
        case .toObject0, .toObject1, .toObject2, .toObject3: column(i.x - RayFact.toObject0.rawValue, .toObject, &c)
        case .toWorld0, .toWorld1, .toWorld2, .toWorld3: column(i.x - RayFact.toWorld0.rawValue, .toWorld, &c)
        }
    }
}
