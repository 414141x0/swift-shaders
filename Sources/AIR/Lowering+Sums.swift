// AIR/Lowering+Sums.swift
// Products of matrices that a SIMD group makes at once. The system brings functions for them, which use the units that the newest GPUs have for just this.

import ShaderIR

/// The sums of a SIMD group: where this thread has its part, and what the functions want to know each time.
struct Sums {
    let form: SumForm, sum: Scalar
    let room: Value, width: Value
    /// Two numbers, for the place of a sum, and the same three pairs for each product: how far a tensor reaches, how far its numbers are apart, and what is to be done.
    let pair: Value, extents: Value, steps: Value, about: Value
}

extension Lowering {
    /// The number that such a function knows a type by.
    private static func number(of s: Scalar) -> Int { switch s { case .half: 0x1000_0010; case .bfloat: 0x9000_0010; default: 0x1000_0020 } }
    /// What to do, one after the other: rows, columns, how many are multiplied (−1 for any number), whether the sides are turned, not relaxed, and that it is added to what is there.
    private func about(_ f: SumForm, _ m: inout Module) -> [Value] {
        func flag(_ x: Bool) -> Value { m.constant(Constant(ValueType(.uint8), [x ? 1 : 0, 0, 0, 0])) }
        return [m.int(f.rows), m.int(f.columns), m.int(-1), flag(f.left.isTurned), flag(f.right.isTurned), flag(false), m.int(1)]
    }
    private func types(_ f: SumForm, _ sum: Scalar, _ m: inout Module) -> [Value] { [f.left.scalar, f.right.scalar, sum].map { m.int(Self.number(of: $0)) } }
    /// Calls a function about the sums themselves.
    private mutating func ask(_ name: StaticString, _ key: Int, _ s: (form: SumForm, sum: Scalar), _ result: Int, _ rest: [(Value, Int)], makesValue: Bool = true, _ m: inout Module) -> Value {
        let u = m.type(.uint), b = m.type(ValueType(.uint8)), all = [(m.int(2), u)] + zip(about(s.form, &m), [u, u, u, b, b, b, u]) + rest
        return call(m.declared(4 << 40 | UInt64(key), .threads, result, all.map { $0.1 }, outside: true) { "__tensorops_impl_matmul2d_op_cooperative_tensor_\(name)" }, all.map { $0.0 }, makesValue: makesValue)
    }

    /// Makes room, as all of it has to be there before any branch.
    mutating func prepareSums(_ m: inout Module) {
        guard program.instructions.contains(where: { $0.op == .sums }) else { return }
        let u = m.type(.uint), byte = m.type(ValueType(.uint8)), wide = m.type(ValueType(.uint64)), two = m.array(of: u, 2)
        let one = m.declared(4 << 40 | 100, .none, u, []) { "air.get_simdgroup_size.i32" }, width = call(one, [])
        func bytes(_ count: Value, _ alignment: Int) -> Value { make(19, [.number(byte), .number(wide), .value(count), .number(log2(alignment) + 1 | 1 << 6)]) }
        /// What a function of ours says that only works this out.
        func size(_ work: (inout Self, inout Module) -> Value) -> Value {
            let f = m.defineSize(), (mine, count) = (body, results)
            (body, results) = (Body(), 0)
            body.blockCount = 1
            let x = work(&self, &m)
            put(10, [.back(x)])
            sizes.append(body)
            (body, results) = (mine, count)
            return call(f, [])
        }
        let pair = room(two, alignment: 4, &m), extents = room(two, alignment: 4, &m), steps = room(two, alignment: 4, &m), what = room(m.productForm(), alignment: 4, &m)
        for (n, i) in program.instructions.enumerated() where i.op == .sums {
            let form = SumForm(i), sum = i.type.scalar
            let size = size { l, m in let width = l.call(one, []); return l.ask("data_size", 0, (form, sum), wide, l.types(form, sum, &m).map { ($0, u) } + [(width, u)], &m) }
            sums[n] = Sums(form: form, sum: sum, room: bytes(size, 8), width: width, pair: pair, extents: extents, steps: steps, about: what)
        }
        let half = m.type(ValueType(.uint16)), f = m.declared(4 << 40 | 101, .none, half, [half, half]) { "air.get_descriptor_size_tensor" }
        func short(_ x: UInt64) -> Value { m.constant(Constant(ValueType(.uint16), [x, 0, 0, 0])) }
        let rank = short(2), four = short(4)
        for (n, i) in program.instructions.enumerated() where i.op == .addProduct {
            let size = size { l, _ in l.cast(1, l.call(f, [rank, four]), wide) }
            sides[n] = (bytes(size, 8), bytes(size, 8))
        }
    }

    mutating func sum(_ i: Instruction, _ number: Int, _ m: inout Module) -> Value {
        let n = i.op == .sums ? number : i.a.index
        guard let s = sums[n] else { preconditionFailure("sums are always the same ones") }
        let u = m.type(.uint), half = m.type(ValueType(.uint16)), byte = m.type(ValueType(.uint8)), here = m.pointer(to: byte, .thread), kinds = types(s.form, s.sum, &m).map { ($0, u) }, form = (s.form, s.sum), room = (s.room, here)
        func which(_ r: Ref) -> (Value, Int) { (cast(0, value(r, &m), half), half) }
        switch i.op {
        case .sums:
            _ = ask("init", 1, form, m.type(.nothing), [room] + kinds + [(s.width, u)], makesValue: false, &m)
            return s.room
        case .sumCount: return cast(1, ask("num_elements", 2, form, half, [room] + kinds.dropLast() + [(s.width, u)], &m), u)
        case .sumAt: return cast(11, ask("get_element_pointer", 3, form, here, [room, which(i.b)] + kinds, &m), m.type(i.type))
        case .placeOfSum:
            let which = which(i.b), two = m.array(of: u, 2), pair = cast(11, s.pair, here)
            _ = ask("get_coordinate", 4, form, m.type(.nothing), [room, which, (pair, here), (m.int(0x2000_0020), u), (s.width, u)] + kinds, makesValue: false, &m)
            let isThere = cast(1, ask("is_valid_element", 5, form, m.type(.bool), [room, which] + kinds + [(s.width, u)], &m), u)
            let found = [1, 0].map { load(.uint, address(two, s.pair, [m.wide(0), m.wide($0)]), &m) } + [isThere]
            return found.enumerated().reduce(m.undefined(m.type(i.type))) { insert($0, $1.element, m.int($1.offset)) }
        default: break
        }
        guard let side = sides[number] else { preconditionFailure("each product has its tensors") }
        let many = operand(i, 4), count = value(many, &m), tensor = m.tensorHandle(), two = m.array(of: u, 2), known = many.isConstant ? m.int(Int(program.constants[many.index].uint)) : m.int(-1)
        /// Describes a matrix, with what follows each other in memory first, and says what the function wants to know of it. Sizes that are known make it faster.
        func describe(_ place: Value, _ data: Ref, row: Ref, stays: Int, countsFirst: Bool) -> (name: String, arguments: [Value]) {
            func inOrder(_ count: Value) -> [Value] { countsFirst ? [count, m.int(stays)] : [m.int(stays), count] }
            func small(_ x: UInt64, _ s: Scalar) -> Value { m.constant(Constant(ValueType(s), [x, 0, 0, 0])) }
            let isHere = type(data).space == .group, memory = ValueType.pointer(to: ValueType(.uint8), in: isHere ? .group : .device), bytes = m.type(memory)
            for (room, pair) in [(s.extents, inOrder(count)), (s.steps, [m.int(1), value(row, &m)])] { for k in 0..<2 { store(pair[k], .uint, at: address(two, room, [m.wide(0), m.wide(k)])) } }
            let f = m.declared(4 << 40 | 102 + (isHere ? 1 : 0), .changes, m.type(.nothing), [tensor, half, bytes, here, here, byte, bytes, u, byte]) { "air.init_strided_private_tensor.i32." + (isHere ? "local" : "global") }
            _ = call(f, [cast(11, place, tensor), small(2, .uint16), cast(11, value(data, &m), bytes), cast(11, s.extents, here), cast(11, s.steps, here), small(1, .uint8), m.zero(memory), m.int(0), small(0xFF, .uint8)], makesValue: false)
            // It has two directions, and no scales.
            return ((isHere ? "tg_" : "dv_") + Lowering.short(type(data).scalar), [place, m.int(2), m.int(0), m.int(0), m.int(0)] + inOrder(known))
        }
        let left = describe(side.left, operand(i, 0), row: operand(i, 1), stays: s.form.rows, countsFirst: !s.form.left.isTurned)
        let right = describe(side.right, operand(i, 2), row: operand(i, 3), stays: s.form.columns, countsFirst: s.form.right.isTurned)
        for (k, x) in about(s.form, &m).enumerated() { store(x, 3...5 ~= k ? ValueType(.uint8) : .uint, at: address(m.productForm(), s.about, [m.wide(0), m.int(k)])) }
        let all = ask("get_element_pointer", 3, form, here, [room, (m.constant(Constant(ValueType(.uint16), [0xFFFF, 0, 0, 0])), half)] + kinds, &m), what = m.pointer(to: m.productForm(), .thread)
        let name = "__tensorops_impl_matmul2d_op_run_cooperative_" + left.name + "_" + right.name + "_" + Lowering.short(s.sum) + "_v2", matrix = [here] + [Int](repeating: u, count: 6)
        // Names are few, and as long as they say all there is to know.
        let key = name.utf8.reduce(5 << 40) { $0 &* 31 &+ UInt64($1) }
        return call(m.declared(key, .threads, m.type(.nothing), [what] + matrix + matrix + [here, u], outside: true) { name }, [s.about] + left.arguments + right.arguments + [all, s.width], makesValue: false)
    }
    private static func short(_ s: Scalar) -> String { switch s { case .half: "f16"; case .bfloat: "b16"; default: "f32" } }
}
