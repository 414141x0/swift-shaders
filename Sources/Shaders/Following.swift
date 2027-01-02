// Shaders/Following.swift
// A shader that is written down once more, and beside each of its steps how much what it makes changes. A gradient goes back from the end; this goes along with the program, and so through
// everything: branches, loops, memory, and what threads do together.

import ShaderIR

extension Shader {
    /// The same shader, which also says how much everything that it writes changes, if some of what it reads does.
    ///
    /// Beside each of `arrays` there is another one then, with the changes: as many values, of the same type, lying in the same way. The shader asks for them after everything else, in the order in which
    /// `arrays` gives them. Where a change is small, twice as much of it gives twice as much of the other.
    ///
    ///     let (both, arrays) = shader.following([0])          // b = sin(a) becomes b = sin(a), b′ = cos(a) · a′, and is given a, b, a′, b′
    ///
    /// What is done with the bits of a number can't be followed, nor what goes into a texture, and the program ends then. Whole numbers don't change, and what is read from arrays that the shader finds in
    /// memory counts as if it didn't.
    /// - Parameter followed: The arrays whose values change, by their place in `program.fields`.
    /// - Returns: The new shader, and all arrays that have another one beside them: those, and the ones that it writes what it makes of them to. Those that have no fractions are left out.
    public func following(_ followed: [Int]) -> (shader: Shader, arrays: [Int]) {
        precondition(program.stage == .kernel, "only kernels can be followed")
        var f = Following(program, followed)
        let arrays = f.arrays
        if arrays.isEmpty { return (self, []) }
        return (Shader(known: Recording.record(beside: program) { f.write() }), arrays)
    }
}

private func lost(_ what: String) -> Never { preconditionFailure("how much something changes can't be followed through " + what) }

private struct Following {
    private let old: Program
    /// Which values change, and which are the bits of one that does. Of pointers: whether there are changes beside what is there.
    private var changes: [Bool], areBits: [Bool]
    /// For a pointer, another one that leads to the same memory. In the end all of them come to one.
    private var towards: [Int]
    /// The field of the arguments that a pointer comes from.
    private var fields: [(pointer: Int, field: Int)] = []
    /// The fields that get another one beside them.
    private(set) var arrays: [Int] = []
    /// How much each value of the new program changes, by its place behind the old one. Of pointers: where the changes are.
    private var beside: [Node?] = []

    // MARK: Who changes

    init(_ p: Program, _ followed: [Int]) {
        old = p
        changes = [Bool](repeating: false, count: p.instructions.count); areBits = changes
        towards = Array(p.instructions.indices)
        var hasFractions = changes
        for (n, i) in p.instructions.enumerated() where i.type.form == .pointer {
            if i.op == .load, i.a.isInstruction, case let place = p.instructions[i.a.index], place.op == .address, place.a.isInstruction, p.instructions[place.a.index].op == .arguments {
                if let f = p.fields.firstIndex(where: { $0.offset == Int(place.y) && $0.stride > 0 }) { fields.append((n, f)) }
            } else if [.address, .reinterpret, .select, .phi].contains(i.op) { anyOperand(i) { if $0.isInstruction, p.instructions[$0.index].type.form == .pointer { towards[root($0)] = root(Ref(instruction: n)) }; return false } }
        }
        for i in p.instructions { if let (place, type) = memory(i), place.isInstruction, type.scalar.isFloat { hasFractions[root(place)] = true } }
        for (n, f) in fields where followed.contains(f) && hasFractions[root(Ref(instruction: n))] { changes[root(Ref(instruction: n))] = true }

        var isSure = false
        while !isSure {
            // A loop begins with what comes later, and memory has what was written anywhere.
            isSure = true
            for (n, i) in p.instructions.enumerated() {
                if let r = kept(i), does(r), case let all = root(memory(i)!.place), !changes[all] { changes[all] = true; isSure = false }
                if i.type.form == .pointer || i.type.form == .nothing { continue }
                if !changes[n], isMadeOfChanges(i) { changes[n] = true; isSure = false }
                if !areBits[n], isMadeOfBits(i) { areBits[n] = true; isSure = false }
            }
        }
        arrays = p.fields.indices.filter { f in fields.contains { $0.field == f && changes[root(Ref(instruction: $0.pointer))] } }
    }
    private func root(_ r: Ref) -> Int { var n = r.index; while towards[n] != n { n = towards[n] }; return n }
    /// Whether a value changes, or what a pointer leads to.
    private func does(_ r: Ref) -> Bool { r.isInstruction && changes[old.instructions[r.index].type.form == .pointer ? root(r) : r.index] }
    private func isBits(_ r: Ref) -> Bool { r.isInstruction && areBits[r.index] }
    /// Whether something is so for a value that a step is made of.
    @discardableResult private func anyOperand(_ i: Instruction, _ isSo: (Ref) -> Bool) -> Bool {
        if isSo(i.a) || isSo(i.b) || isSo(i.c) { return true }
        return i.op.takesMany && stride(from: Int(i.x), to: Int(i.x + i.y), by: i.op == .phi ? 2 : 1).contains { isSo(old.operands[$0]) }
    }
    /// The place in memory that a step is about, and what it reads or writes there.
    private func memory(_ i: Instruction) -> (place: Ref, type: ValueType)? {
        switch i.op {
        case .load where i.type.form == .number: (i.a, i.type)
        case .store: (i.a, old.type(of: i.b))
        case .atomic: (i.a, i.type.form == .nothing ? old.type(of: i.b) : i.type)
        case .call where i.function == .matrixLoad: (i.a, i.type)
        case .call where i.function == .matrixStore: (i.b, old.type(of: i.a))
        case .call where i.function == .sincos: (i.b, i.type)
        default: nil
        }
    }
    /// What a step leaves in memory, or what that is made of.
    private func kept(_ i: Instruction) -> Ref? {
        switch i.op {
        case .store, .atomic: i.b
        case .call where i.function == .matrixStore || i.function == .sincos: i.a
        default: nil
        }
    }
    private func isMadeOfChanges(_ i: Instruction) -> Bool {
        guard i.type.form == .matrix || i.type.scalar.isFloat else { return false }
        switch i.op {
        case .load, .atomic: return does(i.a)
        case .call where i.function == .matrixLoad: return does(i.a)
        // Somebody wants it to count as a constant.
        case .reinterpret where i.x == 1: return false
        default: return anyOperand(i) { $0.isInstruction && old.instructions[$0.index].type.form != .pointer && changes[$0.index] }
        }
    }
    private func isMadeOfBits(_ i: Instruction) -> Bool {
        if i.type.scalar.isFloat { return false }
        switch i.op {
        case .reinterpret: return does(i.a) || isBits(i.a)
        case .call where i.function == .pack: return does(i.a) || does(i.b)
        case .and, .or, .xor, .select, .phi: return anyOperand(i, isBits)
        default: return false
        }
    }

    // MARK: The program

    mutating func write() {
        var phis: [(new: Ref, of: Instruction)] = [], zeros: [Node] = []
        /// What takes the place of a change if there is none.
        func none(_ t: ValueType) -> Node { zeros.first { $0.type == t } ?? Node(every: t.with(.float), 0) }
        for (n, i) in old.instructions.enumerated() where i.type.form != .nothing || i.hasEffect {
            Recording.with { $0.math = i.math; $0.repeatStep(n) }
            beside += [Node?](repeating: nil, count: Recording.with { $0.program.instructions.count } - old.instructions.count - beside.count)
            let place = beside.count - 1
            if i.op == .arguments {
                // Whatever is the same for the whole program has to be there before any loop begins.
                let given = arrays.map { a in let f = old.fields[a]; return Recording.node(f.type) { $0.buffer(f.kind, f.type, stride: f.stride, each: f.each).pointer } }
                pointers = fields.map { f in arrays.firstIndex(of: f.field).map { given[$0] } }
                for s in [Scalar.half, .bfloat, .float] where old.instructions.contains(where: { $0.type.form == .matrix && $0.type.scalar == s }) {
                    zeros.append(Recording.add(.call, ValueType(form: .matrix, scalar: s), Node(every: ValueType(s), 0), function: .matrixFill))
                }
            } else if i.op == .phi {
                if !(i.type.form == .pointer ? does(Ref(instruction: n)) : changes[n]) { continue }
                let t = i.type.form == .number ? i.type.with(.float) : i.type, p = Recording.node(t) { $0.phi(t, like: n) }
                phis.append((p.ref, i)); beside[place] = p
            } else { let c = change(n, i, none); beside[place] = c }
        }
        for p in phis {
            let given = stride(from: Int(p.of.x), to: Int(p.of.x + p.of.y), by: 2).map { Recording.ref(change(of: old.operands[$0]) ?? none(p.of.type)) }
            Recording.with { $0.complete(p.new, with: given) }
        }
    }
    /// Beside each of `fields`, where its changes are.
    private var pointers: [Node?] = []
    /// How much a value of the old program changes, which was written down already, or where the changes are beside what a pointer leads to.
    private func change(of r: Ref) -> Node? { let n = resolved(r).index - old.instructions.count; return r.isInstruction && n >= 0 && n < beside.count ? beside[n] : nil }
    /// A step once more, with other operands.
    private func again(_ i: Instruction, _ a: Node?, _ b: Node? = nil) -> Node {
        var i = i
        if let a { i.a = Recording.ref(a) }
        if let b { i.b = Recording.ref(b) }
        return Recording.node(i.type) { [i] in $0.add(i) }
    }

    /// Writes down how much step `n` changes what it makes or what it writes.
    private func change(_ n: Int, _ i: Instruction, _ none: (ValueType) -> Node) -> Node? {
        /// The change of something that is written somewhere or handed on as it is.
        func full(_ r: Ref) -> Node { let t = old.type(of: r); return (change(of: r) ?? none(t)).converted(to: t.scalar) }
        if i.type.form == .pointer {
            guard does(Ref(instruction: n)) else { return nil }
            switch i.op {
            case .room, .groupRoom: return again(i, nil)
            case .address, .reinterpret: return again(i, change(of: i.a))
            case .select: return again(i, change(of: i.a), change(of: i.b))
            case .load: if let k = fields.firstIndex(where: { $0.pointer == n }), let p = pointers[k] { return p }; lost("an array that the shader finds in memory")
            default: lost("memory of this kind (\(i.op.rawValue))")
            }
        }
        switch i.op {
        case .store:
            if does(i.a), old.type(of: i.b).scalar.isFloat { _ = again(i, change(of: i.a), full(i.b)) }
            return nil
        case .load where changes[n]:
            var i = i
            i.b = .none
            return again(i, change(of: i.a)).converted(to: .float)
        case .atomic:
            guard does(i.a), memory(i)!.type.scalar.isFloat else { return nil }
            guard let k = AtomicKind(rawValue: i.x), [.load, .store, .exchange, .add, .subtract].contains(k) else { lost("the least or the largest of an atomic number") }
            let before = again(i, change(of: i.a), i.b == .none ? nil : full(i.b))
            return i.type.form == .nothing ? nil : before.converted(to: .float)
        case .call where i.function.isOfMany: return together(n, i, full)
        case .call where i.function == .sincos:
            guard let angle = change(of: i.a) else { return nil }
            let cosine = Recording.add(.load, i.type, Recording.node(of: i.b), Recording.node(of: Ref(instruction: n))).converted(to: .float), sine = Recording.node(of: Ref(instruction: n)).converted(to: .float)
            Recording.add(.store, .nothing, change(of: i.b)!, (angle * -sine).converted(to: i.type.scalar))
            return angle * cosine
        case .call where i.type.scalar.isFloat && i.function == .unpack && isBits(i.a), .reinterpret where i.type.scalar.isFloat && isBits(i.a): lost("the bits of a number")
        // Its value is what it is, whatever somebody has said about the way back.
        case .reinterpret where changes[n]: return change(of: i.a)
        case .add, .subtract, .multiply, .divide, .remainder, .select, .convert, .splat, .extract, .insert, .shuffle, .call: return changes[n] ? Step(n).change { change(of: $0) } : nil
        default:
            // What is only asked about a number doesn't change with it.
            if changes[n] || i.hasEffect && i.op != .note, anyOperand(i, { $0.isInstruction && old.instructions[$0.index].type.form == .number && changes[$0.index] }) { lost("a texture, a ray, or what else isn't arithmetic (\(i.op.rawValue))") }
            return nil
        }
    }
    /// What threads do together.
    private func together(_ n: Int, _ i: Instruction, _ full: (Ref) -> Node) -> Node? {
        func matrix(_ f: Function, _ a: Node, _ b: Node, _ c: Node = .none) -> Node { Recording.add(.call, i.type, a, b, c, function: f) }
        func now(_ r: Ref) -> Node { Recording.node(of: r) }
        if i.function == .matrixStore { if does(i.b) { _ = again(i, full(i.a), change(of: i.b)) }; return nil }
        if !changes[n] { return nil }
        switch i.function {
        case .simdSum, .simdPrefixSum, .simdPrefixSumInclusive, .simdBroadcast, .simdBroadcastFirst, .simdShuffle, .simdShuffleDown, .simdShuffleUp, .simdRotateDown, .simdRotateUp, .simdShuffleXor,
            .quadSum, .quadPrefixSum, .quadPrefixSumInclusive, .quadBroadcast, .quadBroadcastFirst, .quadShuffle, .quadShuffleDown, .quadShuffleUp, .quadRotateDown, .quadRotateUp, .quadShuffleXor:
            return again(i, full(i.a)).converted(to: .float)
        case .simdFillDown, .simdFillUp, .quadFillDown, .quadFillUp: return again(i, full(i.a), full(i.b)).converted(to: .float)
        case .simdMin, .simdMax, .quadMin, .quadMax:
            // That of the thread that has it, or the middle of those of several.
            let best = now(Ref(instruction: n)), t = i.type.with(.float), sum: Function = i.function == .simdMin || i.function == .simdMax ? .simdSum : .quadSum
            let isBest = Recording.add(.equal, ValueType(.bool, Int(t.lanes)), now(i.a), best)
            func all(_ x: Node) -> Node { Recording.add(.call, t, Recording.add(.select, t, x, Node(every: t, 0), isBest), function: sum) }
            return change(of: i.a).map { all($0) / all(Node(every: t, UInt64(Float(1).bitPattern))) }
        case .matrixLoad, .matrixFill, .matrixOfLanes: return again(i, i.function == .matrixLoad ? change(of: i.a) : full(i.a))
        case .lanesOfMatrix: return again(i, full(i.a)).converted(to: .float)
        case .matrixMultiply, .matrixMultiplyAdd:
            var sum = i.function == .matrixMultiply ? nil : change(of: i.c)
            func add(_ a: Node, _ b: Node) { sum = sum.map { matrix(.matrixMultiplyAdd, a, b, $0) } ?? matrix(.matrixMultiply, a, b) }
            if let a = change(of: i.a) { add(a, now(i.b)) }
            if let b = change(of: i.b) { add(now(i.a), b) }
            return sum
        default: lost("a function of many threads that isn't a sum (\(i.function.rawValue))")
        }
    }
}
