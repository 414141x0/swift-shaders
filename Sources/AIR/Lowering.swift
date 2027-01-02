// AIR/Lowering.swift
// Each instruction of a program becomes one or a few of LLVM.

import ShaderIR

/// Writes one program into a module.
struct Lowering {
    let program: Program, signature: Signature
    /// Whether textures and samplers are parameters of their own, as simulators want it, instead of numbers among the arguments.
    let isBound: Bool
    var body = Body(), values: [Value] = [], results = 0
    /// The functions beside this one, which say how large something is.
    var sizes: [Body] = []
    /// The number that each label's block has.
    var blocks: [Int] = []
    /// What an earlier shader kept of the pixel, one value after the other.
    var kept: [Value] = []
    /// What is asked about each ray, by the number of the instruction that follows it: nothing else is worked out.
    var questions: [Int: RayTags] = [:]
    /// What is asked about each, and the values, by the ray and by where they are in what the GPU gives for it.
    var wanted: [Int: [RayFact]] = [:], found: [SIMD2<Int>: Value] = [:]
    /// Where the instances are that lead to what a ray has hit, and their numbers, if scenes are inside of each other.
    var ways: [Int: [Value]] = [:]
    /// All that came of a look at a texture, not only what was seen, by the number of the instruction.
    var answers: [Int: Value] = [:]
    /// The second one of two pixels that an instruction reads.
    var others: [Int: Value] = [:]
    /// Room for the sums of products, and for what describes the matrices of each, by the number of the instruction.
    var sums: [Int: Sums] = [:], sides: [Int: (left: Value, right: Value)] = [:]
    /// How freely numbers with a fraction may be computed here: in any order, and with fused and approximate operations, but what isn't a number stays so.
    var flags = 0, isPrecise = false

    init(_ p: Program, _ s: Signature, isBound: Bool) { program = p; signature = s; self.isBound = isBound }

    mutating func result() -> Value { results += 1; return Value(.result, results - 1) }
    mutating func put(_ code: Int, _ operands: [Operand]) { body.records.append(Record(code: code, operands: operands)) }
    mutating func make(_ code: Int, _ operands: [Operand]) -> Value { body.records.append(Record(code: code, makesValue: true, operands: operands)); return result() }

    mutating func value(_ r: Ref, _ m: inout Module) -> Value { r.isConstant ? m.constant(program.constants[r.index]) : values[r.index] }
    func type(_ r: Ref) -> ValueType { program.type(of: r) }
    /// Number `k` of the many operands of an instruction.
    func operand(_ i: Instruction, _ k: Int) -> Ref { program.operands[Int(i.x) + k] }

    mutating func lower(into m: inout Module) -> Body {
        body.parameterCount = signature.parameters.count
        body.blockCount = program.blockCount
        let n = program.instructions.count
        values = [Value](repeating: Value(.result, 0), count: n)
        for i in program.instructions where i.op == .block { while blocks.count <= Int(i.x) { blocks.append(0) } }
        var count = 0
        for i in program.instructions where i.op == .block { blocks[Int(i.x)] = count; count += 1 }
        // What has to be there wherever the GPU goes comes first.
        if signature.parameters.contains(.kept) { kept = (program.tile?.types ?? []).indices.map { field(signature.value(.kept), $0) } }
        prepareRays(&m)
        prepareSums(&m)
        let loops = program.loopsToHold, ends = loops.filter { $0.isAround }.map { $0.end }
        var phis: [(record: Int, instruction: Int)] = [], held = loops.map { $0.begin }
        for i in 0..<n {
            let x = program.instructions[i]
            if x.op == .phi { phis.append((body.records.count, i)); values[i] = make(16, []); continue }
            if x.type == .nothing && !x.hasEffect { continue }
            // Behind the variables of a loop, the threads of a SIMD group meet: the compiler doesn't move such a block. They go on together anyhow, so it takes no time.
            if x.op != .block, let k = held.firstIndex(where: { $0 < i }) { held.remove(at: k); _ = lower(Instruction(.barrier, .nothing, y: 1), i, &m) }
            let math = program.isPrecise ? .precise : x.math
            isPrecise = math == .precise
            // From the lowest: an old one for all, no NaN, no ∞, no sign of zero, reciprocals, contraction, approximations, another order.
            flags = switch math { case .precise: 0; case .relaxed: 0b1111_1000; case .finite: 0b1111_1110 }
            values[i] = lower(x, i, &m)
            // And it turns one around others less, if its rounds are to stay as they are.
            if ends.contains(i) { body.loops.append((body.records.count - 1, m.leavesRounds())) }
        }
        for p in phis {
            let x = program.instructions[p.instruction]
            var operands = [Operand.number(m.type(x.type))]
            for k in stride(from: 0, to: Int(x.y), by: 2) { operands.append(.away(value(operand(x, k), &m))); operands.append(.number(blocks[Int(operand(x, k + 1).rawValue)])) }
            body.records[p.record].operands = operands
        }
        return body
    }

    // MARK: Small pieces

    mutating func binary(_ opcode: Int, _ a: Value, _ b: Value, _ flags: Int = 0) -> Value { make(2, [.back(a), .back(b), .number(opcode)] + (flags == 0 ? [] : [.number(flags)])) }
    mutating func cast(_ opcode: Int, _ a: Value, _ type: Int) -> Value { make(3, [.back(a), .number(type), .number(opcode)]) }
    mutating func extract(_ a: Value, _ lane: Value) -> Value { make(6, [.back(a), .back(lane)]) }
    mutating func insert(_ a: Value, _ x: Value, _ lane: Value) -> Value { make(7, [.back(a), .back(x), .back(lane)]) }
    mutating func field(_ a: Value, _ i: Int) -> Value { make(26, [.back(a), .number(i)]) }
    mutating func address(_ element: Int, _ base: Value, _ indices: [Value]) -> Value { make(43, [.number(1), .number(element), .back(base)] + indices.map { .back($0) }) }
    /// What is at a pointer. It is a multiple of `alignment`, or of its own size.
    mutating func load(_ t: ValueType, _ p: Value, _ m: inout Module, alignment: Int = 0) -> Value { make(20, [.back(p), .number(m.type(t)), .number(log2(alignment > 0 ? alignment : t.byteCount) + 1), .number(0)]) }
    mutating func store(_ x: Value, _ t: ValueType, at p: Value, alignment: Int = 0) { put(44, [.back(p), .back(x), .number(log2(alignment > 0 ? alignment : t.byteCount) + 1), .number(0)]) }
    /// What the functions are called that go past what a core keeps.
    static func coherent(_ t: ValueType) -> String { suffix(t) + ".p1" + suffix(t).dropFirst() }
    /// Room for one value of this thread.
    mutating func room(_ t: Int, alignment: Int, _ m: inout Module) -> Value { make(19, [.number(t), .number(m.type(.uint)), .value(m.int(1)), .number(log2(alignment) + 1 | 1 << 6)]) }
    /// The same number in each lane.
    mutating func splat(_ x: Value, _ t: ValueType, _ m: inout Module) -> Value {
        let v = insert(m.undefined(m.type(t)), x, m.int(0))
        return make(8, [.back(v), .back(m.undefined(m.type(t))), .back(m.zero(ValueType(.uint32, Int(t.lanes))))])
    }
    /// Calls a function; the value is of no use if it gives none.
    mutating func call(_ f: (Value, Int), _ arguments: [Value], makesValue: Bool = true, flags: Int = 0) -> Value {
        var operands: [Operand] = [.number(0), .number(1 << 15 | (flags != 0 ? 1 << 17 : 0))]
        if flags != 0 { operands.append(.number(flags)) }
        operands += [.number(f.1), .back(f.0)] + arguments.map { .back($0) }
        if makesValue { return make(34, operands) }
        put(34, operands)
        return f.0
    }
    /// `.v4f32`, `.i16`
    static func suffix(_ t: ValueType) -> String {
        let s = switch t.scalar { case .bool: "i1"; case .int8, .uint8: "i8"; case .int16, .uint16: "i16"; case .int32, .uint32: "i32"; case .int64, .uint64: "i64"; case .half: "f16"; case .bfloat: "bf16"; case .float: "f32" }
        let lanes = t.form == .matrix ? 64 : t.lanes
        return lanes == 1 ? "." + s : ".v\(lanes)" + s
    }
    static func sign(_ t: ValueType) -> String { t.scalar.isFloat ? ".f" : t.scalar.isSigned ? ".s" : ".u" }

    // MARK: Short numbers that are shifted

    /// Numbers of 16 bits in 32, with nothing above them.
    private mutating func widened(_ r: Ref, _ m: inout Module) -> Value { cast(1, value(r, &m), m.type(type(r).with(.uint32))) }
    /// Short numbers that are in 32 bits, moved down by as many bits as another one says. The A14 takes what is above 16 bits down as well if it is told to do so with short numbers (iOS 27.3).
    private mutating func shiftedDown(_ x: Value, _ n: Value, _ t: ValueType, _ m: inout Module) -> Value { cast(0, binary(8, x, n, 0), m.type(t)) }
    /// The same for turning them: they are there twice, one above the other.
    mutating func turned(_ i: Instruction, _ m: inout Module) -> Value {
        let t = i.type, wide = t.with(.uint32), x = widened(i.a, &m)
        func all(_ n: UInt64) -> Value { m.constant(Constant(wide, [n, n, n, n])) }
        let twice = binary(11, x, binary(7, x, all(16), 0), 0), n = binary(10, widened(i.b, &m), all(15), 0)
        return shiftedDown(binary(7, twice, n, 0), all(16), t, &m)
    }

    // MARK: Instructions

    mutating func lower(_ i: Instruction, _ number: Int, _ m: inout Module) -> Value {
        let t = i.type, isFloat = t.scalar.isFloat
        switch i.op {
        case .shiftRight where t.scalar == .uint16 && !i.b.isConstant: return shiftedDown(widened(i.a, &m), widened(i.b, &m), t, &m)
        case .add, .subtract, .multiply, .divide, .remainder, .and, .or, .xor, .shiftLeft, .shiftRight:
            let opcode = switch i.op {
            case .add: 0
            case .subtract: 1
            case .multiply: 2
            case .divide: isFloat || t.scalar.isSigned ? 4 : 3
            case .remainder: isFloat || t.scalar.isSigned ? 6 : 5
            case .shiftLeft: 7
            case .shiftRight: t.scalar.isSigned ? 9 : 8
            case .and: 10
            case .or: 11
            default: 12
            }
            return binary(opcode, value(i.a, &m), value(i.b, &m), isFloat ? flags : 0)
        case .equal, .notEqual, .less, .lessEqual:
            let of = type(i.a).scalar, place = i.op == .equal ? 0 : i.op == .notEqual ? 1 : i.op == .less ? 2 : 3
            let predicate = of.isFloat ? [1, 14, 4, 5][place] : of.isSigned ? [32, 33, 40, 41][place] : [32, 33, 36, 37][place]
            return make(28, [.back(value(i.a, &m)), .back(value(i.b, &m)), .number(predicate)])
        case .select: return make(29, [.back(value(i.a, &m)), .back(value(i.b, &m)), .back(value(i.c, &m))])
        case .convert: return convert(value(i.a, &m), type(i.a), t, &m)
        case .reinterpret: return cast(11, value(i.a, &m), m.type(t))
        case .call: return callFunction(i, &m)
        case .splat: return splat(value(i.a, &m), t, &m)
        case .extract: return extract(value(i.a, &m), i.b == .none ? m.int(Int(i.x)) : value(i.b, &m))
        case .insert: return insert(i.a == .none ? m.undefined(m.type(t)) : value(i.a, &m), value(i.b, &m), i.c == .none ? m.int(Int(i.x)) : value(i.c, &m))
        case .shuffle:
            let width = UInt32(type(i.a).lanes)
            let lanes = SIMD4<UInt32>(0, 4, 8, 12), nibbles = (SIMD4(repeating: UInt32(bitPattern: i.x)) &>> lanes) & 15
            var mask = SIMD4<UInt64>.zero
            for k in 0..<Int(t.lanes) { mask[k] = UInt64(nibbles[k] < 8 ? nibbles[k] : nibbles[k] - 8 + width) }
            let second = i.b == .none ? m.undefined(m.type(type(i.a))) : value(i.b, &m)
            return make(8, [.back(value(i.a, &m)), .back(second), .back(m.constant(Constant(ValueType(.uint32, Int(t.lanes)), mask)))])
        case .address: return address(i, &m)
        case .load:
            // A handle is where the pointer only says that there are bytes.
            let p = value(i.a, &m)
            if i.x == 1 { return call(m.declared(key(i, type(i.a)) | 1 << 40, .changes, m.type(t), [m.type(type(i.a))]) { "air.load.device_coherent" + Lowering.coherent(t) }, [p]) }
            let found = load(t, t.form == .number ? p : cast(11, p, m.pointer(to: m.type(t), type(i.a).space)), &m, alignment: Int(i.y))
            guard t.form == .pointer, i.c != .none else { return found }
            // The place may be among what never changes, which is another kind of memory to the compiler, but not to the GPU.
            let long = m.type(ValueType(.uint64)), isThere = make(28, [.back(value(i.c, &m)), .back(m.zero(type(i.c))), .number(33)])
            return make(29, [.back(found), .back(cast(10, cast(9, p, long), m.type(t))), .back(isThere)])
        case .store where i.x == 1:
            let t = type(i.b)
            return call(m.declared(key(i, type(i.a)) | 1 << 40, .changes, m.type(.nothing), [m.type(t), m.type(type(i.a))]) { "air.store.device_coherent" + Lowering.coherent(t) }, [value(i.b, &m), value(i.a, &m)], makesValue: false)
        case .store:
            let t = type(i.b), p = value(i.a, &m)
            store(value(i.b, &m), t, at: t.form == .number ? p : cast(11, p, m.pointer(to: m.type(t), type(i.a).space)), alignment: Int(i.y))
            return values[0]
        case .atomic: return atomic(i, &m)
        case .room:
            let whole = m.array(of: m.type(t.pointee), Int(i.x)), v = room(whole, alignment: t.pointee.byteCount, &m)
            return address(whole, v, [m.wide(0), m.wide(0)])
        case .groupRoom:
            let element = m.type(t.pointee), whole = m.array(of: element, Int(i.x))
            let g = m.global(whole, .group, start: m.undefined(whole), isConstant: false, alignment: t.pointee.byteCount, name: program.name + ".group.\(results)")
            return address(whole, g, [m.wide(0), m.wide(0)])
        case .table:
            let (g, whole) = m.table(program.tables[Int(i.x)], name: program.name + ".table.\(i.x)")
            return address(whole, g, [m.wide(0), m.wide(0)])
        case .arguments: return program.fields.isEmpty ? values[0] : cast(11, signature.value(.arguments), m.type(t))
        case .input:
            let given = signature.value(.input(Int(i.x)))
            return switch program.inputs[Int(i.x)].0 {
            case .ofTile(let n): kept[n]
            case .ofRay(.load): cast(11, given, m.type(t))
            case .ofRay(.toObject), .ofRay(.toWorld): address(m.array(of: m.type(t.pointee), 4), given, [m.wide(0), m.wide(0)])
            default: given
            }
        case .handle: return handle(i, &m)
        case .payload: return cast(11, signature.value(.payload), m.type(t))
        case .sums, .addProduct, .sumCount, .sumAt, .placeOfSum: return sum(i, number, &m)
        case .setMesh: return setMesh(i, &m)
        case .fixedSampler: return m.sampler(UInt64(UInt32(bitPattern: i.x)) | UInt64(UInt32(bitPattern: i.y)) << 32, UInt64(program.constants[i.a.index].uint))
        case .sample: return sample(i, number, &m)
        case .isThere:
            // The lowest bit says that something was missing.
            let misses = cast(0, answers[i.a.index].map { field($0, 1) } ?? m.zero(ValueType(.uint8)), m.type(.bool))
            return binary(12, misses, m.flag(true))
        case .otherPixel: return others[i.a.index] ?? values[0]
        case .command: return command(i, &m)
        case .note: return note(i, &m)
        case .readTexture, .writeTexture: return pixel(i, number, &m)
        case .textureFact: return fact(i, &m)
        case .textureAtomic: return textureAtomic(i, &m)
        case .textureFence: return call(m.declared(key(i, type(i.a)), .changes, m.type(.nothing), [m.type(type(i.a))]) { "air.fence_" + type(i.a).shape.name }, [value(i.a, &m)], makesValue: false)
        case .trace, .search, .step, .answer, .rayFact, .sceneCount, .sceneShape: return ray(i, number, &m)
        case .invoke: return invoke(i, &m)
        case .tilePixel, .readTarget, .writeTarget: return tile(i, &m)
        case .copyTile: return copyTile(i, &m)
        case .interpolate: return interpolate(i, &m)
        case .fence:
            let u = m.type(.uint), f = m.declared(key(i, .nothing), .changes, m.type(.nothing), [u, u, u]) { "air.atomic.fence" }
            return call(f, [m.int(Int(i.x)), m.int(Int(i.y) & 7), m.int(Int(i.y) >> 3)], makesValue: false)
        case .barrier:
            // `x` is which memory, `y` whether only the SIMD group comes together.
            let u = m.type(.uint), one = i.y != 0
            let f = m.declared(key(i, .nothing) | UInt64(i.y) << 32, .threads, m.type(.nothing), [u, u, u]) { one ? "air.simdgroup.barrier" : "air.wg.barrier" }
            return call(f, [m.int(Int(i.x)), m.int(5), m.int(one ? 4 : 1)], makesValue: false)
        case .discard: return call(m.declared(key(i, .nothing), .threads, m.type(.nothing), []) { "air.discard_fragment" }, [], makesValue: false)
        case .block, .phi: return values[0]
        case .jump: put(11, [.number(blocks[Int(i.x)])]); return values[0]
        case .branch: put(11, [.number(blocks[Int(i.x)]), .number(blocks[Int(i.y)]), .back(value(i.a, &m))]); return values[0]
        case .choose:
            var all: [Operand] = [.number(m.type(type(i.a))), .back(value(i.a, &m)), .number(blocks[Int(program.operands[Int(i.x)].rawValue)])]
            for k in stride(from: Int(i.x) + 1, to: Int(i.x + i.y), by: 2) { all += [.value(value(program.operands[k], &m)), .number(blocks[Int(program.operands[k + 1].rawValue)])] }
            put(12, all)
            return values[0]
        case .leave: return leave(i, &m)
        }
    }

    mutating func leave(_ i: Instruction, _ m: inout Module) -> Value {
        finishRays(&m)
        /// Several values as one.
        func gathered(_ first: Int, _ count: Int, _ type: Int, _ m: inout Module) -> Value {
            var all = m.undefined(type)
            for k in 0..<count { all = make(27, [.back(all), .back(value(operand(i, first + k), &m)), .number(k)]) }
            return all
        }
        let parts = i.y == 0 ? [] : signature.results.map { r -> Value in
            switch r {
            case .output(let n): value(operand(i, n), &m)
            case .clips(let first, let count): gathered(first, count, signature.type(of: r, program, &m), &m)
            case .kept(let first): gathered(first, program.tile?.types.count ?? 0, signature.type(of: r, program, &m), &m)
            }
        }
        if parts.count < 2 { put(10, parts.map { .back($0) }); return values[0] }
        var all = m.undefined(signature.resultType(program, &m))
        for (k, p) in parts.enumerated() { all = make(27, [.back(all), .back(p), .number(k)]) }
        put(10, [.back(all)])
        return values[0]
    }

    /// What a declared function is known by: the instruction and a type of it.
    func key(_ i: Instruction, _ t: ValueType) -> UInt64 { UInt64(i.op.rawValue) << 56 | UInt64(i.function.rawValue) << 48 | UInt64(t.key) }

    mutating func convert(_ a: Value, _ from: ValueType, _ to: ValueType, _ m: inout Module) -> Value {
        let x = from.scalar, y = to.scalar, t = m.type(to)
        if x == y { return a }
        if (x == .bfloat || y == .bfloat) && (to.lanes > 1 || x != .float && y != .float) { return converted(a, from, to, &m) }
        if x == .float && y.isFloat { return cast(7, a, t) }
        if y == .float && x.isFloat { return cast(8, a, t) }
        if y == .bool { return make(28, [.back(a), .back(m.zero(from)), .number(x.isFloat ? 14 : 33)]) }
        if !x.isFloat && !y.isFloat {
            if x != .bool && x.byteCount == y.byteCount { return a }
            return cast(x != .bool && x.byteCount > y.byteCount ? 0 : x.isSigned ? 2 : 1, a, t)
        }
        return converted(a, from, to, &m)
    }
    /// By the GPU's own function. Several `bfloat` at once have to go this way, and a single one may not: the A14 breaks off while it compiles the first, and hangs with the second if it comes from a group's memory (iOS 27.3).
    private mutating func converted(_ a: Value, _ from: ValueType, _ to: ValueType, _ m: inout Module) -> Value {
        let key = UInt64(Op.convert.rawValue) << 56 | UInt64(from.scalar.rawValue) << 40 | UInt64(to.key)
        return call(m.declared(key, .none, m.type(to), [m.type(from)]) { "air.convert" + Lowering.sign(to) + Lowering.suffix(to) + Lowering.sign(from) + Lowering.suffix(from) }, [a])
    }

    /// A texture or a sampler.
    mutating func handle(_ i: Instruction, _ m: inout Module) -> Value {
        let n = Int(i.x), f = program.fields[n], type = m.type(f.type), wide = m.type(ValueType(.uint64))
        if isBound, f.isBound {
            let parameter = signature.value(.bound(field: n))
            if f.count == 1 { return parameter }
            let p = address(m.array(of: type, f.count), parameter, [m.wide(0), cast(1, value(i.a, &m), wide)])
            return make(20, [.back(p), .number(type), .number(4), .number(0)])
        }
        let byte = ValueType(.uint8), all = i.c == .none ? cast(11, signature.value(.arguments), m.type(.pointer(to: byte, in: .constant))) : value(i.c, &m)
        var place = m.wide(f.offset)
        if i.a != .none { place = binary(0, place, binary(2, cast(1, value(i.a, &m), wide), m.wide(8))) }
        return load(f.type, cast(11, address(m.type(byte), all, [place]), m.pointer(to: type, .constant)), &m)
    }

    mutating func address(_ i: Instruction, _ m: inout Module) -> Value {
        let from = type(i.a), to = i.type, base = value(i.a, &m), stride = Int(i.x), offset = Int(i.y)
        let wide = ValueType(.uint64)
        if from.pointee == to.pointee, offset == 0, i.b == .none || stride == from.pointee.byteCount {
            if i.b == .none { return base }
            return address(m.type(from.pointee), base, [cast(1, value(i.b, &m), m.type(wide))])
        }
        // Something inside of a struct: count in bytes.
        let byte = ValueType(.uint8), bytes = m.type(.pointer(to: byte, in: from.space))
        var p = from.pointee == byte ? base : cast(11, base, bytes)
        if i.b != .none {
            let n = cast(1, value(i.b, &m), m.type(wide))
            p = address(m.type(byte), p, [binary(2, n, m.wide(stride))])
        }
        if offset != 0 { p = address(m.type(byte), p, [m.wide(offset)]) }
        return to.pointee == byte ? p : cast(11, p, m.type(to))
    }

    mutating func atomic(_ i: Instruction, _ m: inout Module) -> Value {
        let p = type(i.a), t = p.pointee, kind = AtomicKind(rawValue: i.x) ?? .load
        let isHere = p.space == .group, number = m.type(t), u = m.type(.uint), pointer = m.type(p)
        let order = [m.int(0), m.int(isHere ? 1 : 2), m.int(0), m.flag(true)], rest = [u, u, u, m.type(.bool)]
        let name = { () -> String in
            // Only whole numbers say whether they have a sign.
            let s = Lowering.suffix(t), signed = t.scalar.isFloat ? s : Lowering.sign(t) + s
            let what = switch kind {
            case .load: "load" + s
            case .store: "store" + s
            case .exchange: "xchg" + s
            case .compareExchange: "cmpxchg.weak" + s
            case .add: "add" + signed
            case .subtract: "sub" + signed
            case .min: "min" + signed
            case .max: "max" + signed
            case .and: "and" + signed
            case .or: "or" + signed
            case .xor: "xor" + signed
            }
            return (isHere ? "air.atomic.local." : "air.atomic.global.") + what
        }
        let k = key(i, p) | UInt64(i.x) << 40, a = value(i.a, &m)
        switch kind {
        case .load: return call(m.declared(k, .changes, number, [pointer] + rest, name), [a] + order)
        case .compareExchange:
            // What was expected goes there in memory, and what was found comes back in it.
            let here = ValueType.pointer(to: t, in: .thread), room = room(number, alignment: 4, &m)
            store(value(i.c, &m), t, at: room)
            let f = m.declared(k, .changes, u, [pointer, m.type(here), number, u] + rest, name)
            _ = call(f, [a, room, value(i.b, &m), m.int(0)] + order)
            return load(t, room, &m)
        default: return call(m.declared(k, .changes, m.type(i.type), [pointer, number] + rest, name), [a, value(i.b, &m)] + order, makesValue: i.type != .nothing)
        }
    }
}
