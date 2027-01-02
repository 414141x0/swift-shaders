// ShaderIR/Recorder.swift
// Writes a program down while it is told. Variables become values here: a value that depends on the way there is a `phi`.

public struct Label: Equatable, BitwiseCopyable, Sendable { var number: Int32 }

public struct Recorder: Sendable {
    public var program: Program
    /// What each variable is now. Those of an inner block are behind those of the outer.
    var variables: [Ref] = []
    var current = Label(number: 0), labels: Int32 = 1
    /// Whether the GPU ever comes to this place. What is behind a `break` isn't written down.
    public private(set) var isReachable = true
    /// For a value that turned out to be another one.
    var same = Notes(Ref.none)
    /// The largest that some values can be, where it doesn't follow from how they are made.
    var limits = Notes(UInt32.max), ends = Notes(Ref.none)
    var frames: [Frame] = []
    /// The struct of all arguments, and how many of them are buffers.
    let arguments = Ref(instruction: 1)
    var buffers = 0, inputs: [Ref] = []
    /// How what comes now is computed.
    public var math = MathMode.relaxed
    /// Whether the program is to tell of an index that there isn't.
    public let tells: Bool
    /// The pieces of the program that are over, and that the GPU may not have come to. What was made there can't be used any more, except for what variables have taken out of there.
    var over: [Range<Int>] = [], kept = Notes(false)
    /// Something about a few of the instructions, by their number.
    struct Notes<T: BitwiseCopyable & Sendable>: Sendable {
        private var all: [T] = []
        private let none: T
        init(_ none: T) { self.none = none }
        subscript(r: Ref) -> T {
            @inline(__always) get { r.index < all.count ? all[r.index] : none }
            set { while all.count <= r.index { all.append(none) }; all[r.index] = newValue }
        }
    }

    /// A way from one block to another, and what the variables were on it.
    struct Edge: Sendable { var from: Label, variables: [Ref] }
    /// A piece of program that can be left, or begun again, from inside.
    struct Frame: Sendable {
        /// Where it begins.
        var start = 0
        var end: Label, next: Label?, leaving: [Edge] = [], repeating: [Edge] = []
        /// How many variables there were before it.
        var depth: Int
    }

    public init(name: String, stage: Stage, group: Int = 0, tells: Bool = false) {
        self.tells = tells
        program = Program(name: name, stage: stage)
        program.group = group
        program.instructions.reserveCapacity(256)
        program.instructions = [Instruction(.block, .nothing, x: 0), Instruction(.arguments, .pointer(to: ValueType(.uint8), in: .constant))]
        program.blockCount = 1
    }

    // MARK: Values

    public mutating func constant(_ c: Constant) -> Ref {
        // The last few are often asked for again.
        var i = program.constants.count
        let end = max(0, i - 32)
        while i > end { i -= 1; if program.constants[i] == c { return Ref(constant: i) } }
        program.constants.append(c)
        return Ref(constant: program.constants.count - 1)
    }
    public mutating func uint(_ x: UInt32) -> Ref { constant(.uint(x)) }

    @discardableResult public mutating func add(_ i: Instruction) -> Ref {
        guard isReachable else { return constant(Constant(i.type, .zero)) }
        program.instructions.append(i)
        if math != .relaxed { program.instructions[program.instructions.count - 1].math = math }
        return Ref(instruction: program.instructions.count - 1)
    }
    @discardableResult public mutating func add(_ op: Op, _ type: ValueType, _ a: Ref = .none, _ b: Ref = .none, _ c: Ref = .none, many: [Ref], function: Function = .sin) -> Ref {
        guard isReachable else { return constant(Constant(type, .zero)) }
        program.operands.append(contentsOf: many)
        return add(Instruction(op, type, a, b, c, x: Int32(program.operands.count - many.count), y: Int32(many.count), function: function))
    }
    /// The bits of `r`, if they are known.
    public func type(_ r: Ref) -> ValueType { program.type(of: r) }
    public func known(_ r: Ref) -> Constant? { r.isConstant ? program.constants[r.index] : nil }

    /// What a value turned out to be.
    package func resolved(_ r: Ref) -> Ref {
        var r = r
        while r.isInstruction { let s = same[r]; if s == .none { break }; r = s }
        return r
    }

    // MARK: Arguments

    /// The next field of the struct of arguments: a value, or a pointer.
    public mutating func field(_ kind: Field.Kind, _ type: ValueType, stride: Int = 0, each: Int = 0) -> Ref { argument(type, at: place(kind, type, 1, stride, each)) }
    /// The next two fields: where a buffer is, and how much is in it.
    public mutating func buffer(_ kind: Field.Kind, _ type: ValueType, stride: Int, each: Int) -> (pointer: Ref, count: Ref, number: Int) {
        buffers += 1
        return (field(kind, type, stride: stride, each: each), field(.value, .uint), buffers)
    }
    /// The next field, which has textures or samplers. Gives its number.
    public mutating func handles(_ kind: Field.Kind, _ type: ValueType, count: Int) -> Int { _ = place(kind, type, count, 0, 0); return program.fields.count - 1 }
    private mutating func place(_ kind: Field.Kind, _ type: ValueType, _ count: Int, _ stride: Int, _ each: Int) -> Int {
        let size = type.byteCount, offset = (program.argumentBytes + size - 1) / size * size
        program.fields.append(Field(kind: kind, type: type, offset: offset, count: count, stride: stride, each: each))
        program.argumentBytes = offset + size * count
        return offset
    }
    /// Where a field is. That of a handle is a pointer to bytes.
    func argumentAddress(_ type: ValueType, at offset: Int) -> Instruction { Instruction(.address, .pointer(to: type.form == .number ? type : ValueType(.uint8), in: .constant), arguments, y: Int32(offset)) }
    mutating func argument(_ type: ValueType, at offset: Int) -> Ref { let p = add(argumentAddress(type, at: offset)); return add(Instruction(.load, type, p)) }
    public mutating func input(_ i: Input, _ type: ValueType) -> Ref {
        if let n = program.inputs.firstIndex(where: { $0.0 == i }) { return inputs[n] }
        program.inputs.append((i, type))
        // It is there everywhere, even if this is a place where nobody comes.
        program.instructions.append(Instruction(.input, type, x: Int32(program.inputs.count - 1)))
        inputs.append(Ref(instruction: program.instructions.count - 1))
        if program.group > 0, i == .indexInGroup || i == .positionInGroup { limits[inputs[inputs.count - 1]] = UInt32(program.group - 1) }
        return inputs[inputs.count - 1]
    }

    // MARK: Ranges

    /// Says that `r` is never more than `most` from here on.
    public mutating func limit(_ r: Ref, to most: UInt32) { if r.isInstruction { limits[r] = most } }
    /// Says that `r` is less than `end` from here on, whatever that is.
    public mutating func limit(_ r: Ref, below end: Ref) { if r.isInstruction && end.isInstruction { ends[r] = end } }
    /// Whether it is certain that `r` is less than `end`.
    public func isBelow(_ r: Ref, _ end: Ref) -> Bool { r.isInstruction && end.isInstruction && ends[r] == end }
    /// The largest that a whole number without a sign can be, as far as one can tell from how it is made. What is known to be inside of an array needn't be checked.
    public func largest(_ r: Ref, depth: Int = 0) -> UInt32 {
        if let c = known(r) { return c.bits.x > UInt64(UInt32.max) ? .max : c.uint }
        guard r.isInstruction, depth < 16 else { return .max }
        let l = limits[r]
        if l != .max { return l }
        let i = program.instructions[r.index]
        func most(_ r: Ref) -> UInt32 { largest(r, depth: depth + 1) }
        func whole(_ r: Ref) -> UInt32? { known(r)?.uint }
        switch i.type.scalar { case .bool: return 1; case .uint8: return 0xFF; case .uint16: return 0xFFFF; case .uint32: break; default: return .max }
        switch i.op {
        case .add: let (s, isMore) = most(i.a).addingReportingOverflow(most(i.b)); return isMore ? .max : s
        case .multiply: let (p, isMore) = most(i.a).multipliedReportingOverflow(by: most(i.b)); return isMore ? .max : p
        case .divide: return most(i.a) / max(whole(i.b) ?? 1, 1)
        case .shiftRight: return most(i.a) >> (min(whole(i.b) ?? 0, 31))
        case .remainder: if let n = whole(i.b), n > 0 { return min(most(i.a), n - 1) } else { return most(i.a) }
        case .and: return min(most(i.a), most(i.b))
        case .select: return max(most(i.a), most(i.b))
        case .convert: switch type(i.a).scalar { case .bool, .uint8, .uint16, .uint32: return most(i.a); default: return .max }
        case .extract: return most(i.a)
        case .call: return i.function == .min ? min(most(i.a), most(i.b)) : i.function == .max ? max(most(i.a), most(i.b)) : .max
        default: return .max
        }
    }

    // MARK: Variables

    public mutating func variable(_ start: Ref) -> Int { variables.append(start); return variables.count - 1 }
    public func value(ofVariable v: Int) -> Ref { precondition(v < variables.count, "a variable isn't there outside of the block that it was made in"); return variables[v] }
    public mutating func assign(_ r: Ref, toVariable v: Int) { precondition(v < variables.count, "a variable isn't there outside of the block that it was made in"); if isReachable { variables[v] = r } }

    // MARK: Blocks

    /// Says that what was written down from `start` on is over.
    mutating func close(from start: Int) {
        while let last = over.last, last.lowerBound >= start { over.removeLast() }
        over.append(start..<program.instructions.count)
    }
    /// Whether the GPU has come to where a value was made, if it is here now.
    public func isThere(_ r: Ref) -> Bool {
        guard r.isInstruction, let last = over.last, r.index < last.upperBound else { return true }
        var low = 0, high = over.count
        while low < high { let m = (low + high) / 2; if over[m].upperBound <= r.index { low = m + 1 } else { high = m } }
        return !over[low].contains(r.index) || program.instructions[r.index].op == .input || kept[r]
    }

    mutating func label() -> Label { labels += 1; return Label(number: labels - 1) }
    var edge: Edge { Edge(from: current, variables: variables) }

    /// Begins a block that one comes to on `edges`.
    mutating func start(_ l: Label, from edges: [Edge], depth: Int) {
        variables.removeLast(variables.count - depth)
        isReachable = !edges.isEmpty
        guard isReachable else { return }
        current = l
        program.blockCount += 1
        add(Instruction(.block, .nothing, x: l.number))
        for v in 0..<depth {
            let first = resolved(edges[0].variables[v])
            if edges.allSatisfy({ resolved($0.variables[v]) == first }) {
                variables[v] = first
                if !isThere(first) { kept[first] = true }
            } else {
                let type = program.type(of: first)
                variables[v] = add(.phi, type, many: edges.flatMap { [$0.variables[v], Ref(rawValue: $0.from.number)] })
            }
        }
    }
    /// Goes to `l`, and says from where.
    mutating func jump(to l: Label) -> Edge? {
        guard isReachable else { return nil }
        add(Instruction(.jump, .nothing, x: l.number))
        let e = edge
        isReachable = false
        return e
    }

    /// Does `yes` where the condition is so, else `no`.
    public struct Choice: Sendable { var end: Label, no: Label, before: Edge?, edges: [Edge] = [], depth: Int, start: Int }
    public mutating func beginChoice(_ condition: Ref) -> Choice {
        let yes = label(), no = label(), end = label()
        let before = isReachable ? edge : nil
        add(Instruction(.branch, .nothing, condition, x: yes.number, y: no.number))
        let place = program.instructions.count
        start(yes, from: before.map { [$0] } ?? [], depth: variables.count)
        return Choice(end: end, no: no, before: before, depth: variables.count, start: place)
    }
    public mutating func otherwise(_ c: inout Choice) {
        if let e = jump(to: c.end) { c.edges.append(e) }
        close(from: c.start)
        if let b = c.before { variables = b.variables }
        start(c.no, from: c.before.map { [$0] } ?? [], depth: c.depth)
    }
    public mutating func endChoice(_ c: Choice) {
        var edges = c.edges
        if let e = jump(to: c.end) { edges.append(e) }
        close(from: c.start)
        start(c.end, from: edges, depth: c.depth)
    }

    /// What is done again and again, until something leaves it.
    public struct Loop: Sendable { var head: Label, phis: [Ref], before: [Ref], start: Int }
    public mutating func beginLoop() -> Loop {
        let head = label(), end = label(), next = label()
        let from = jump(to: head), place = program.instructions.count
        frames.append(Frame(end: end, next: next, depth: variables.count))
        isReachable = from != nil
        guard let from else { return Loop(head: head, phis: [], before: [], start: place) }
        current = head
        program.blockCount += 1
        add(Instruction(.block, .nothing, x: head.number))
        // Nobody knows yet what changes in it, so everything may.
        for v in variables.indices { variables[v] = add(.phi, program.type(of: resolved(from.variables[v])), many: [from.variables[v], Ref(rawValue: from.from.number), .none, .none]) }
        return Loop(head: head, phis: variables, before: from.variables, start: place)
    }
    /// The place that `continue` goes to.
    public mutating func nextRound() {
        guard let next = frames.last?.next else { preconditionFailure("there is no loop here") }
        let last = jump(to: next)
        start(next, from: frames[frames.count - 1].repeating + (last.map { [$0] } ?? []), depth: frames[frames.count - 1].depth)
    }
    public mutating func endLoop(_ l: Loop) {
        let frame = frames.removeLast()
        if let back = jump(to: l.head) {
            for (v, phi) in l.phis.enumerated() {
                let start = Int(program.instructions[phi.index].x)
                program.operands[start + 2] = back.variables[v]
                program.operands[start + 3] = Ref(rawValue: back.from.number)
                let last = resolved(back.variables[v])
                if last == phi || last == resolved(l.before[v]) { same[phi] = l.before[v] }
            }
        } else {
            // It is never done twice.
            for (v, phi) in l.phis.enumerated() { same[phi] = l.before[v] }
        }
        close(from: l.start)
        start(frame.end, from: frame.leaving, depth: frame.depth)
    }

    /// A loop that is written down once for each of its rounds.
    public mutating func beginRounds() { frames.append(Frame(start: program.instructions.count, end: label(), next: label(), depth: variables.count)) }
    public mutating func nextOfRounds() {
        let i = frames.count - 1
        guard let next = frames[i].next else { preconditionFailure("there is no loop here") }
        let last = jump(to: next)
        // Somebody may not have come to the end of it.
        if !frames[i].repeating.isEmpty { close(from: frames[i].start) }
        start(next, from: frames[i].repeating + (last.map { [$0] } ?? []), depth: frames[i].depth)
        frames[i].repeating = []; frames[i].next = label()
    }
    public mutating func endRounds() {
        let last = jump(to: frames[frames.count - 1].end), frame = frames.removeLast()
        if !frame.leaving.isEmpty { close(from: frame.start) }
        start(frame.end, from: frame.leaving + (last.map { [$0] } ?? []), depth: frame.depth)
    }

    /// A piece that can be left from inside. Gives its number.
    public mutating func beginScope() -> Int { frames.append(Frame(start: program.instructions.count, end: label(), next: nil, depth: variables.count)); return frames.count - 1 }
    public mutating func endScope() {
        let end = frames[frames.count - 1].end
        let last = jump(to: end)
        let frame = frames.removeLast()
        let edges = frame.leaving + (last.map { [$0] } ?? [])
        if !frame.leaving.isEmpty { close(from: frame.start) }
        start(end, from: edges, depth: frame.depth)
    }
    /// Leaves the piece `n`, or the innermost loop.
    public mutating func leave(_ n: Int? = nil) {
        guard let i = n ?? frames.lastIndex(where: { $0.next != nil }) else { preconditionFailure("there is no loop here") }
        if let e = jump(to: frames[i].end) { frames[i].leaving.append(e) }
    }
    public mutating func again() {
        guard let i = frames.lastIndex(where: { $0.next != nil }), let next = frames[i].next else { preconditionFailure("there is no loop here") }
        if let e = jump(to: next) { frames[i].repeating.append(e) }
    }
    /// Ends the program, with its outputs.
    public mutating func finish(with outputs: [(Output, Ref)]) {
        guard isReachable else { return }
        program.outputs = outputs.map { ($0.0, program.type(of: $0.1)) }
        add(.leave, .nothing, many: outputs.map { $0.1 })
        isReachable = false
    }

    // MARK: The end

    /// The program with everything in its place, and without what nobody needs.
    public consuming func finished() -> Program {
        finish(with: [])
        trim()
        program.gatherChoices()
        return program
    }
    private mutating func trim() {
        for i in program.instructions.indices {
            program.instructions[i].a = resolved(program.instructions[i].a)
            program.instructions[i].b = resolved(program.instructions[i].b)
            program.instructions[i].c = resolved(program.instructions[i].c)
        }
        var needed = [Bool](repeating: false, count: program.instructions.count), open: [Int] = []
        for i in program.instructions.indices where program.instructions[i].hasEffect { needed[i] = true; open.append(i) }
        while let i = open.popLast() {
            let n = program.instructions[i]
            func need(_ r: Ref) { if r.isInstruction, !needed[r.index] { needed[r.index] = true; open.append(r.index) } }
            need(n.a); need(n.b); need(n.c)
            guard n.op.takesMany else { continue }
            for k in Int(n.x)..<Int(n.x + n.y) where n.op != .phi || (k - Int(n.x)) & 1 == 0 {
                program.operands[k] = resolved(program.operands[k])
                need(program.operands[k])
            }
        }
        // What isn't needed becomes nothing.
        for i in program.instructions.indices where !needed[i] { program.instructions[i] = Instruction(.add, .nothing) }
    }

    // MARK: Once more

    /// Begins a program that is another one once more, with something beside its steps. The steps of the other one are there until ``finished(without:)``, and whoever writes uses their values.
    package init(beside other: Program) {
        self.init(name: other.name, stage: other.stage, group: other.group)
        program = other
    }
    /// Writes step `n` of the other program down. Blocks keep their labels.
    package mutating func repeatStep(_ n: Int) {
        same[Ref(instruction: n)] = Ref(instruction: program.instructions.count)
        program.instructions.append(program.instructions[n])
    }
    /// Another value that depends on the way, beside number `n`. Nobody has said yet what it is on each of them: see ``complete(_:with:)``.
    package mutating func phi(_ type: ValueType, like n: Int) -> Ref {
        let i = program.instructions[n]
        return add(.phi, type, many: (0..<Int(i.y)).map { $0 % 2 == 0 ? .none : program.operands[Int(i.x) + $0] })
    }
    /// The new program, without the first `count` steps, which were those of the other one.
    package consuming func finished(without count: Int) -> Program {
        var steps: [Instruction] = [], operands: [Ref] = []
        steps.reserveCapacity(program.instructions.count - count)
        func moved(_ r: Ref) -> Ref { let r = resolved(r); return r.isInstruction ? Ref(instruction: r.index - count) : r }
        for var i in program.instructions[count...] {
            i.a = moved(i.a); i.b = moved(i.b); i.c = moved(i.c)
            if i.op.takesMany || i.op == .choose {
                let all = Int(i.x)..<Int(i.x + i.y)
                i.x = Int32(operands.count)
                // Labels are numbers too.
                for (k, n) in all.enumerated() { operands.append(i.op == .choose || i.op == .phi && k % 2 == 1 ? program.operands[n] : moved(program.operands[n])) }
            }
            steps.append(i)
        }
        program.instructions = steps; program.operands = operands; same = Notes(.none)
        trim()
        return program
    }
}
