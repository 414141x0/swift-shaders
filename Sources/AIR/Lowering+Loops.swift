// AIR/Lowering+Loops.swift
// Loops that Apple's compiler gets wrong if nobody holds on to them.

import ShaderIR

extension Program {
    /// The loops whose variables feed each other, as in `(x, z) = (z * 7, x - z * 3)`, or the lanes of one, and those around them.
    ///
    /// The compiler works out behind a loop what is only wanted there, although it is made of variables in their last round. By then another variable may have been overwritten that it needs, if
    /// both have the same place: silent wrong numbers, also for whole numbers and for shaders in Metal's own language. Seen on macOS 27.3 with an M4 Pro. Most often there is a loop in a loop.
    /// - Returns: Where each begins, the jump that ends it, and whether it is around others and nothing is around it.
    var loopsToHold: [(begin: Int, end: Int, isAround: Bool)] {
        var begins: [Int32: Int] = [:], held: [(begin: Int, end: Int, isAround: Bool)] = []
        for (n, i) in instructions.enumerated() {
            if i.op == .block { begins[i.x] = n }
            guard i.op == .jump, let head = begins[i.x] else { continue }
            // A jump back ends a loop, and those inside of it have ended before.
            let inner = held.indices.filter { held[$0].begin > head }
            if inner.isEmpty, !variablesFeedEachOther(from: head, to: n) { continue }
            for k in inner { held[k].isAround = false }
            held.append((head, n, !inner.isEmpty))
        }
        return held
    }

    /// Whether what one variable of a loop becomes depends on what another one was, or one lane on what another lane was. One that only counts doesn't matter.
    private func variablesFeedEachOther(from head: Int, to last: Int) -> Bool {
        /// The variables that a value depends on, one bit for each, and those of which it took other lanes. More than there are bits for share the last one.
        struct Needs: Equatable { var all: UInt64 = 0, turned: UInt64 = 0 }
        var needs = [Needs](repeating: Needs(), count: last - head + 1), variables: [(bit: UInt64, next: Ref)] = [], first = last
        func incoming(_ i: Instruction) -> StrideTo<Int> { stride(from: Int(i.x), to: Int(i.x + i.y), by: 2) }
        for n in (head + 1)...last where instructions[n].type != .nothing || instructions[n].hasEffect {
            let i = instructions[n]
            guard i.op == .phi else { first = n; break }
            guard let next = incoming(i).map({ operands[$0] }).first(where: { $0.isInstruction && $0.index > n }) else { continue }
            let step = instructions[next.index]
            if step.op == .add, step.a.isInstruction, step.a.index == n, step.b.isConstant { continue }
            variables.append((1 << UInt64(min(variables.count, 63)), next))
            needs[n - head].all = variables[variables.count - 1].bit
        }
        // Again, until nothing new comes up: loops inside of it look ahead.
        var isNew = !variables.isEmpty
        while isNew {
            isNew = false
            for n in first...last {
                let i = instructions[n]
                var mine = needs[n - head]
                func add(_ r: Ref) {
                    guard r.isInstruction, r.index >= head, r.index <= last else { return }
                    let its = needs[r.index - head], lanes = instructions[r.index].type.lanes
                    mine.all |= its.all
                    mine.turned |= its.turned | (lanes > 1 && (i.type.lanes != lanes || i.op == .shuffle) ? its.all : 0)
                }
                add(i.a); add(i.b); add(i.c)
                if i.op == .phi { for k in incoming(i) { add(operands[k]) } } else if i.op.takesMany { for k in Int(i.x)..<Int(i.x + i.y) { add(operands[k]) } }
                if mine != needs[n - head] { needs[n - head] = mine; isNew = true }
            }
        }
        return variables.contains { v in
            let next = needs[v.next.index - head]
            return next.all & ~v.bit != 0 || next.turned & v.bit != 0
        }
    }
}
