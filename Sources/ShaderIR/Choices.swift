// ShaderIR/Choices.swift
// Questions about one number that come one after the other. A GPU that is told all of them at once needs one step instead of many.

extension Program {
    /// A condition that says what a number may be, and the instructions that nobody needs when it is asked in another way.
    private struct Question { var number: Ref, answers: [Ref], parts: [Int] }

    /// Makes one `choose` of three or more answers in a row, as in `if x == 1 … else if x == 2 || x == 3 …`.
    mutating func gatherChoices() {
        var count = 0
        for i in instructions where i.op == .block { count = max(count, Int(i.x) + 1) }
        guard count > 6 else { return }
        // Where each block begins and ends, how many ways lead to it, and how often each value is used.
        var begins = [Int](repeating: 0, count: count), ends = begins, ways = begins, uses = [Int](repeating: 0, count: instructions.count), last = 0
        for (n, i) in instructions.enumerated() {
            for r in [i.a, i.b, i.c] as InlineArray<3, Ref> where r.isInstruction { uses[r.index] += 1 }
            if i.op.takesMany { for k in stride(from: Int(i.x), to: Int(i.x + i.y), by: i.op == .phi ? 2 : 1) where operands[k].isInstruction { uses[operands[k].index] += 1 } }
            switch i.op {
            case .block: last = Int(i.x); begins[last] = n
            case .jump: ends[last] = n; ways[Int(i.x)] += 1
            case .branch: ends[last] = n; ways[Int(i.x)] += 1; ways[Int(i.y)] += 1
            case .leave: ends[last] = n
            default: break
            }
        }
        /// What a condition asks, if it is only what a number is.
        func question(_ r: Ref, isOver: Bool = true) -> Question? {
            guard r.isInstruction else { return nil }
            let i = instructions[r.index], isOver = isOver && uses[r.index] == 1, part = isOver ? [r.index] : []
            if i.op == .or {
                guard let a = question(i.a, isOver: isOver), let b = question(i.b, isOver: isOver), a.number == b.number else { return nil }
                return Question(number: a.number, answers: a.answers + b.answers, parts: part + a.parts + b.parts)
            }
            guard i.op == .equal else { return nil }
            let (number, answer) = i.b.isConstant ? (i.a, i.b) : (i.b, i.a), t = type(of: number)
            guard number.isInstruction, answer.isConstant, t.form == .number, t.lanes == 1, [.uint8, .uint16, .uint32, .int8, .int16, .int32].contains(t.scalar) else { return nil }
            return Question(number: number, answers: [answer], parts: part)
        }
        /// The branch of a block that one comes to only from here and that does nothing but ask, and everything from here to there.
        func next(_ label: Int32, about number: Ref) -> (branch: Int, question: Question, gone: [Int])? {
            var label = Int(label), gone: [Int] = []
            while true {
                guard ways[label] == 1 else { return nil }
                let inside = (begins[label] + 1..<ends[label]).filter { instructions[$0].type != .nothing || instructions[$0].hasEffect }, end = instructions[ends[label]]
                gone += [begins[label], ends[label]]
                if end.op == .jump, inside.isEmpty { label = Int(end.x); continue }
                guard end.op == .branch, let q = question(end.a), q.number == number, inside.allSatisfy({ q.parts.contains($0) }) else { return nil }
                return (ends[label], q, gone + q.parts)
            }
        }
        for i in instructions.indices where instructions[i].op == .branch {
            guard let first = question(instructions[i].a) else { continue }
            var answers = first.answers.map { ($0, instructions[i].x) }, gone = first.parts, otherwise = instructions[i].y
            while let n = next(otherwise, about: first.number) {
                answers += n.question.answers.map { ($0, instructions[n.branch].x) }
                otherwise = instructions[n.branch].y
                gone += n.gone
            }
            guard answers.count > 2 else { continue }
            let start = operands.count
            var known: [UInt64] = []
            operands.append(Ref(rawValue: otherwise))
            // The first one who says that it is theirs gets it.
            for (answer, label) in answers where !known.contains(constants[answer.index].bits.x) {
                known.append(constants[answer.index].bits.x)
                operands.append(answer)
                operands.append(Ref(rawValue: label))
            }
            instructions[i] = Instruction(.choose, .nothing, first.number, x: Int32(truncatingIfNeeded: start), y: Int32(truncatingIfNeeded: operands.count - start))
            for g in gone {
                if instructions[g].op == .block { blockCount -= 1 }
                instructions[g] = Instruction(.add, .nothing)
            }
        }
    }
}
