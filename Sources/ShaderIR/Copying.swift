// ShaderIR/Copying.swift
// A piece of a program that is written down once more, with its branches and loops, so that something can be added to each of its steps.

/// Where the values and the blocks of a piece are in its copy.
package struct Copied: Sendable {
    /// The instructions of the piece: what leads into it, what is in it, and the block where all ways meet again with its first values. `end` is that block.
    package let piece: Range<Int>, end: Int
    fileprivate let start: Int, entry: Label
    fileprivate var refs: [Ref], labels: [Int32: Label] = [:], phis: [(copy: Ref, of: Int)] = []

    /// Where a value is now. One from before the piece is where it was.
    package func now(_ r: Ref) -> Ref { r.isInstruction && piece.contains(r.index) ? refs[r.index - piece.lowerBound] : r }
    /// Somebody may come from before the piece.
    fileprivate func now(_ label: Int32) -> Label { labels[label] ?? entry }
}

extension Recorder {
    /// The pieces with branches and loops that are over and end behind `first`, in their order. None is a part of another.
    package func pieces(endingAfter first: Int) -> [Range<Int>] { over.filter { $0.upperBound > first } }

    /// Begins to write a piece down once more.
    /// - Parameter piece: One of ``pieces(endingAfter:)``.
    package mutating func copy(of piece: Range<Int>) -> Copied {
        let before = program.instructions[piece.lowerBound - 1].op, from = piece.lowerBound - (before == .branch || before == .jump ? 1 : 0)
        var end = piece.upperBound + 1
        while end < program.instructions.count, program.instructions[end].op == .phi { end += 1 }
        var c = Copied(piece: from..<end, end: piece.upperBound, start: program.instructions.count, entry: current, refs: [Ref](repeating: .none, count: end - from))
        for n in c.piece where program.instructions[n].op == .block { c.labels[program.instructions[n].x] = label() }
        return c
    }
    /// Writes the next instruction of the piece down once more. Nothing can be if it changes memory: then it says so.
    package mutating func copy(_ n: Int, _ c: inout Copied) -> Bool {
        let i = program.instructions[n]
        func now(_ r: Ref) -> Ref { c.now(resolved(r)) }
        var new = i
        new.a = now(i.a); new.b = now(i.b); new.c = now(i.c)
        switch i.op {
        // These are there everywhere.
        case .input: c.refs[n - c.piece.lowerBound] = Ref(instruction: n); return true
        // One that turned out to be something else is never asked for.
        case .phi where same[Ref(instruction: n)] != .none: return true
        case .phi:
            let p = phi(i.type, like: n, c)
            c.phis.append((p, n)); c.refs[n - c.piece.lowerBound] = p
            return true
        case .block:
            if n == c.end { close(from: c.start) }
            current = c.now(i.x); new.x = current.number
            program.blockCount += 1
        case .jump: new.x = c.now(i.x).number
        case .branch: new.x = c.now(i.x).number; new.y = c.now(i.y).number
        default:
            if i.hasEffect, !isReport(i.a) { return false }
            if i.op.takesMany {
                new.x = Int32(program.operands.count)
                for k in Int(i.x)..<Int(i.x + i.y) { program.operands.append(now(program.operands[k])) }
            }
        }
        program.instructions.append(new)
        c.refs[n - c.piece.lowerBound] = Ref(instruction: program.instructions.count - 1)
        return true
    }
    /// Whether a pointer leads to where the program tells of an index that there isn't. That can be told twice.
    private func isReport(_ r: Ref) -> Bool {
        guard r.isInstruction else { return false }
        let i = program.instructions[r.index]
        return i.op == .address ? isReport(i.a) : i.op == .input && program.inputs[Int(i.x)].0 == .report
    }
    /// Another value that depends on the way, beside the copy of number `n`. Nobody has said yet what it is on each of them: see ``complete(_:with:)``.
    package mutating func phi(_ type: ValueType, like n: Int, _ c: Copied) -> Ref {
        let i = program.instructions[n]
        return add(.phi, type, many: (0..<Int(i.y)).map { $0 % 2 == 0 ? .none : Ref(rawValue: c.now(program.operands[Int(i.x) + $0].rawValue).number) })
    }
    /// Says what it is on each way.
    package mutating func complete(_ phi: Ref, with values: [Ref]) { for (k, r) in values.enumerated() { program.operands[Int(program.instructions[phi.index].x) + 2 * k] = r } }
    /// Ends the copy, when all of it is there.
    package mutating func end(_ c: Copied) {
        for p in c.phis { let i = program.instructions[p.of]; complete(p.copy, with: stride(from: Int(i.x), to: Int(i.x + i.y), by: 2).map { c.now(resolved(program.operands[$0])) }) }
    }
    /// Lets a value be used outside of the piece that it was made in. Whoever says so knows that the GPU has come there.
    package mutating func keep(_ r: Ref) { if r.isInstruction { kept[r] = true } }
}
