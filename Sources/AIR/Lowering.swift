// AIR/Lowering.swift
// Each instruction of a program becomes one or a few of LLVM.

import ShaderIR

/// Writes one program into a module.
struct Lowering {
    let program: Program
    /// Whether textures and samplers are parameters of their own, as simulators want it, instead of numbers among the arguments.
    let isBound: Bool
    var body = Body(), values: [Value] = [], results = 0
    /// The number that each label's block has.
    var blocks: [Int] = []
    /// Which parameter the mesh is, or the number of them. What is handed on comes after it.
    var meshParameter = 0
    /// How freely numbers with a fraction may be computed: in any order, and with fused and approximate operations, but what isn't a number stays so.
    var flags = 0

    init(_ p: Program, isBound: Bool) { program = p; self.isBound = isBound; flags = p.isPrecise ? 0 : 0b1111_1000 }

    mutating func result() -> Value { results += 1; return Value(.result, results - 1) }
    mutating func put(_ code: Int, _ operands: [Operand]) { body.records.append(Record(code: code, operands: operands)) }
    mutating func make(_ code: Int, _ operands: [Operand]) -> Value { body.records.append(Record(code: code, makesValue: true, operands: operands)); return result() }

    mutating func value(_ r: Ref, _ m: inout Module) -> Value { r.isConstant ? m.constant(program.constants[r.index]) : values[r.index] }
    func type(_ r: Ref) -> ValueType { program.type(of: r) }

    mutating func lower(into m: inout Module) -> Body {
        body.parameterCount = program.inputs.count + (program.fields.isEmpty ? 0 : 1) + (isBound ? program.fields.count { $0.isHandle } : 0)
        meshParameter = body.parameterCount
        if program.stage == .mesh || program.stage == .object { body.parameterCount += program.payloadBytes > 0 ? 2 : 1 }
        body.blockCount = program.blockCount
        let n = program.instructions.count
        values = [Value](repeating: Value(.result, 0), count: n)
        for i in program.instructions where i.op == .block { while blocks.count <= Int(i.x) { blocks.append(0) } }
        var count = 0
        for i in program.instructions where i.op == .block { blocks[Int(i.x)] = count; count += 1 }
        var phis: [(record: Int, instruction: Int)] = []
        for i in 0..<n {
            let x = program.instructions[i]
            if x.op == .phi { phis.append((body.records.count, i)); values[i] = make(16, []); continue }
            if x.type == .nothing && !x.hasEffect { continue }
            values[i] = lower(x, &m)
        }
        for p in phis {
            let x = program.instructions[p.instruction]
            var operands = [Operand.number(m.type(x.type))]
            for k in stride(from: Int(x.x), to: Int(x.x + x.y), by: 2) { operands.append(.away(value(program.operands[k], &m))); operands.append(.number(blocks[Int(program.operands[k + 1].rawValue)])) }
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
    mutating func load(_ t: ValueType, _ p: Value, _ m: inout Module) -> Value { make(20, [.back(p), .number(m.type(t)), .number(log2(alignment(t)) + 1), .number(0)]) }
    func alignment(_ t: ValueType) -> Int { t.byteCount }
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
        let s = switch t.scalar { case .bool: "i1"; case .int8, .uint8: "i8"; case .int16, .uint16: "i16"; case .int32, .uint32: "i32"; case .int64, .uint64: "i64"; case .half: "f16"; case .float: "f32" }
        let lanes = t.form == .matrix ? 64 : t.lanes
        return lanes == 1 ? "." + s : ".v\(lanes)" + s
    }
    static func sign(_ t: ValueType) -> String { t.scalar.isFloat ? ".f" : t.scalar.isSigned ? ".s" : ".u" }

    // MARK: Instructions

    mutating func lower(_ i: Instruction, _ m: inout Module) -> Value {
        let t = i.type, isFloat = t.scalar.isFloat
        switch i.op {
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
        case .convert: return convert(i, &m)
        case .reinterpret: return cast(11, value(i.a, &m), m.type(t))
        case .call: return callFunction(i, &m)
        case .splat:
            let v = insert(m.undefined(m.type(t)), value(i.a, &m), m.int(0))
            return make(8, [.back(v), .back(m.undefined(m.type(t))), .back(m.zero(ValueType(.uint32, Int(t.lanes))))])
        case .extract: return extract(value(i.a, &m), i.b == .none ? m.int(Int(i.x)) : value(i.b, &m))
        case .insert: return insert(i.a == .none ? m.undefined(m.type(t)) : value(i.a, &m), value(i.b, &m), i.c == .none ? m.int(Int(i.x)) : value(i.c, &m))
        case .shuffle:
            let width = UInt32(type(i.a).lanes)
            let lanes = SIMD4<UInt32>(0, 4, 8, 12), nibbles = (SIMD4(repeating: UInt32(bitPattern: i.x)) &>> lanes) & 15
            var mask = SIMD4<UInt32>.zero
            for k in 0..<Int(t.lanes) { mask[k] = nibbles[k] < 8 ? nibbles[k] : nibbles[k] - 8 + width }
            let second = i.b == .none ? m.undefined(m.type(type(i.a))) : value(i.b, &m)
            return make(8, [.back(value(i.a, &m)), .back(second), .back(m.constant(Constant(ValueType(.uint32, Int(t.lanes)), mask)))])
        case .address: return address(i, &m)
        case .load:
            // A handle is where the pointer only says that there are bytes.
            let p = value(i.a, &m)
            return load(t, t.form == .number ? p : cast(11, p, m.pointer(to: m.type(t), type(i.a).space)), &m)
        case .store: put(44, [.back(value(i.a, &m)), .back(value(i.b, &m)), .number(log2(alignment(type(i.b))) + 1), .number(0)]); return values[0]
        case .atomic: return atomic(i, &m)
        case .room:
            let whole = m.array(of: m.type(t.pointee), Int(i.x))
            let v = make(19, [.number(whole), .number(m.type(.uint)), .value(m.int(1)), .number(log2(alignment(t.pointee)) + 1 | 1 << 6)])
            return address(whole, v, [m.wide(0), m.wide(0)])
        case .groupRoom:
            let element = m.type(t.pointee), whole = m.array(of: element, Int(i.x))
            let g = m.global(whole, .group, start: m.undefined(whole), isConstant: false, alignment: alignment(t.pointee), name: program.name + ".group.\(results)")
            return address(whole, g, [m.wide(0), m.wide(0)])
        case .arguments: return program.fields.isEmpty ? values[0] : cast(11, Value(.parameter, program.inputs.count), m.type(t))
        case .input: return Value(.parameter, Int(i.x))
        case .handle: return handle(i, &m)
        case .payload: return cast(11, Value(.parameter, meshParameter + 1), m.type(t))
        case .setMesh: return setMesh(i, &m)
        case .fixedSampler: return m.sampler(UInt64(UInt32(bitPattern: i.x)) | UInt64(UInt32(bitPattern: i.y)) << 32)
        case .sample, .readTexture, .writeTexture, .textureSize: return texture(i, &m)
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
        case .leave:
            if i.y == 0 { put(10, []) } else if i.y == 1 { put(10, [.back(value(program.operands[Int(i.x)], &m))]) } else {
                var all = m.undefined(Lowering.resultType(program, &m))
                for k in 0..<Int(i.y) { all = make(27, [.back(all), .back(value(program.operands[Int(i.x) + k], &m)), .number(k)]) }
                put(10, [.back(all)])
            }
            return values[0]
        }
    }

    static func resultType(_ p: Program, _ m: inout Module) -> Int {
        if p.outputs.count < 2 { return m.type(p.outputs.first?.1 ?? .nothing) }
        let fields = p.outputs.map { m.type($0.1) }
        return m.structure(fields, packed: true)
    }

    /// What a declared function is known by: the instruction and a type of it.
    func key(_ i: Instruction, _ t: ValueType) -> UInt64 { UInt64(i.op.rawValue) << 56 | UInt64(i.function.rawValue) << 48 | UInt64(t.key) }

    mutating func convert(_ i: Instruction, _ m: inout Module) -> Value {
        let from = type(i.a), to = i.type, a = value(i.a, &m), x = from.scalar, y = to.scalar, t = m.type(to)
        if x == y { return a }
        if x.isFloat && y.isFloat { return cast(x == .float ? 7 : 8, a, t) }
        if y == .bool { return make(28, [.back(a), .back(m.zero(from)), .number(x.isFloat ? 14 : 33)]) }
        if !x.isFloat && !y.isFloat {
            if x != .bool && x.byteCount == y.byteCount { return a }
            return cast(x != .bool && x.byteCount > y.byteCount ? 0 : x.isSigned ? 2 : 1, a, t)
        }
        let f = m.declared(key(i, to) | UInt64(x.rawValue) << 40, .none, t, [m.type(from)]) {
            let (into, of) = (Lowering.sign(to) + Lowering.suffix(to), Lowering.sign(from) + Lowering.suffix(from))
            return "air.convert" + into + of
        }
        return call(f, [a])
    }

    /// A texture or a sampler.
    mutating func handle(_ i: Instruction, _ m: inout Module) -> Value {
        let n = Int(i.x), f = program.fields[n], type = m.type(f.type), wide = m.type(ValueType(.uint64))
        if isBound {
            let parameter = Value(.parameter, program.inputs.count + 1 + program.fields[..<n].count { $0.isHandle })
            if f.count == 1 { return parameter }
            let p = address(m.array(of: type, f.count), parameter, [m.wide(0), cast(1, value(i.a, &m), wide)])
            return make(20, [.back(p), .number(type), .number(4), .number(0)])
        }
        let byte = ValueType(.uint8), all = cast(11, Value(.parameter, program.inputs.count), m.type(.pointer(to: byte, in: .constant)))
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
            let s = Lowering.suffix(t), signed = Lowering.sign(t) + s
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
        case .store: return call(m.declared(k, .changes, m.type(.nothing), [pointer, number] + rest, name), [a, value(i.b, &m)] + order, makesValue: false)
        case .compareExchange:
            // What was expected goes there in memory, and what was found comes back in it.
            let here = ValueType.pointer(to: t, in: .thread)
            let room = make(19, [.number(number), .number(u), .value(m.int(1)), .number(3 | 1 << 6)])
            put(44, [.back(room), .back(value(i.c, &m)), .number(3), .number(0)])
            let f = m.declared(k, .changes, u, [pointer, m.type(here), number, u] + rest, name)
            _ = call(f, [a, room, value(i.b, &m), m.int(0)] + order)
            return load(t, room, &m)
        default: return call(m.declared(k, .changes, number, [pointer, number] + rest, name), [a, value(i.b, &m)] + order)
        }
    }

    // MARK: Meshes

    mutating func setMesh(_ i: Instruction, _ m: inout Module) -> Value {
        let part = MeshPart(rawValue: i.x) ?? .position, u = m.type(.uint), none = m.type(.nothing), mesh = Value(.parameter, meshParameter), b = value(i.b, &m), t = type(i.b)
        let k = key(i, t) | UInt64(i.x) << 40
        switch part {
        case .gridSize: return call(m.declared(k, .changes, none, [m.gridHandle(), m.type(t)]) { "air.set_threadgroups_per_grid_mesh_properties" }, [mesh, b], makesValue: false)
        case .triangleCount: return call(m.declared(k, .changes, none, [m.meshHandle(), u]) { "air.set_primitive_count_mesh" }, [mesh, b], makesValue: false)
        case .position: return call(m.declared(k, .changes, none, [m.meshHandle(), u, m.type(t)]) { "air.set_position_mesh" }, [mesh, value(i.a, &m), b], makesValue: false)
        case .index: return call(m.declared(k, .changes, none, [m.meshHandle(), u, m.type(t)]) { "air.set_index_mesh" }, [mesh, value(i.a, &m), b], makesValue: false)
        case .cornerData, .triangleData:
            let f = m.declared(k, .changes, none, [m.meshHandle(), u, u, m.type(t)]) { (part == .cornerData ? "air.set_vertex_data_mesh" : "air.set_primitive_data_mesh") + Lowering.suffix(t) }
            return call(f, [mesh, m.int(Int(i.y)), value(i.a, &m), b], makesValue: false)
        }
    }

    // MARK: Textures

    mutating func texture(_ i: Instruction, _ m: inout Module) -> Value {
        let texture = type(i.a), u = m.type(.uint), shape = texture.shape, handle = m.type(texture), none = m.type(.nothing)
        let name = switch shape { case .flat: "texture_2d"; case .layers: "texture_2d_array"; case .cube: "texture_cube"; case .volume: "texture_3d"; case .depth: "depth_2d" }
        let t = value(i.a, &m), place = ValueType(.uint32, shape == .volume ? 3 : 2), access = m.int(Int(texture.access.rawValue))
        func operand(_ k: Int) -> Ref { program.operands[Int(i.x) + k] }
        // Every kind of place, and of what is there, has functions of its own.
        let four = ValueType(texture.scalar, 4), k = key(i, texture)
        switch i.op {
        case .textureSize:
            if i.x == 2 && shape == .layers { return call(m.declared(k | 2 << 40, .reads, u, [handle]) { "air.get_array_size_" + name }, [t]) }
            return call(m.declared(k | UInt64(i.x) << 40, .reads, u, [handle, u]) { ["air.get_width_", "air.get_height_", "air.get_depth_"][Int(i.x)] + name }, [t, i.b == .none ? m.int(0) : value(i.b, &m)])
        case .writeTexture:
            // The place, the layer, the colour.
            var types = [handle, m.type(place)], values = [t, value(operand(0), &m)]
            if shape == .layers { types.append(u); values.append(value(operand(1), &m)) }
            return call(m.declared(k, .writes, none, types + [m.type(four), u, u]) { "air.write_" + name + Lowering.suffix(four) }, values + [value(operand(2), &m), m.int(0), access], makesValue: false)
        default: break
        }
        let sampler = m.type(.sampler), pair = m.structure([m.type(four), m.type(ValueType(.int8))], packed: false), offset = ValueType(.int32, shape == .volume ? 3 : 2)
        let suffix = Lowering.sign(four) + Lowering.suffix(four)
        // The kind of whole numbers is a part of the name, that of others isn't.
        let what = name + (four.scalar.isFloat ? Lowering.suffix(four) : suffix)
        if i.op == .readTexture {
            // The place, the layer, the level.
            let f = m.declared(1 << 47, .changes, sampler, []) { "air.get_read_sampler" }
            var types = [handle, sampler, m.type(place)], values = [t, call(f, []), value(operand(0), &m)]
            if shape == .layers { types.append(u); values.append(value(operand(1), &m)) }
            if shape == .cube { types.append(u); values.append(value(operand(1), &m)) } else { types.append(m.type(offset)); values.append(m.zero(offset)) }
            return field(call(m.declared(k, .reads, pair, types + [u, u]) { "air.read_" + what }, values + [value(operand(2), &m), access]), 0)
        }
        // The sampler, the place, the layer, and then what the look takes: a level, a bias, two steps or the number of a lane.
        let float = m.type(.init(.float)), zero = m.zero(.init(.float)), flag = m.type(.bool), at = m.type(ValueType(.float, shape == .cube || shape == .volume ? 3 : 2))
        let look = Look(rawValue: program.constants[i.b.index].bits.x) ?? .fitting, compares = i.c != .none, isDepth = shape == .depth, isOne = isDepth && (compares || look != .gather)
        var types = [handle, sampler], values = [t, value(operand(0), &m)]
        func add(_ t: [Int], _ v: [Value]) { types += t; values += v }
        if isDepth { add([u], [m.int(1)]) }
        add([at], [value(operand(1), &m)])
        if shape == .layers { add([u], [value(operand(2), &m)]) }
        if compares { add([float], [value(i.c, &m)]) }
        if look == .steps { add([at, at, float], [value(operand(3), &m), value(operand(4), &m), zero]) }
        if shape != .cube { add([flag, m.type(offset)], [m.flag(true), m.zero(offset)]) }
        switch look {
        case .steps: break
        case .gather: if !isDepth { add([u], [value(operand(3), &m)]) }
        case .fitting, .level, .bias: add([flag, float, float], [m.flag(look == .level), value(operand(3), &m), zero])
        }
        add([u], [access])
        let result = look != .gather && isDepth ? ValueType(.float) : four, kind = UInt64(look.rawValue) << 40 | (compares ? 1 << 44 : 0)
        let f = m.declared(k | kind, .samples, m.structure([m.type(result), m.type(ValueType(.int8))], packed: false), types) {
            "air." + (look == .gather ? "gather_" : "sample_") + (compares ? "compare_" : "") + (isOne ? name + ".f32" : look == .steps ? name + "_grad" + what.dropFirst(name.count) : what)
        }
        return field(call(f, values), 0)
    }

    // MARK: Functions

    mutating func callFunction(_ i: Instruction, _ m: inout Module) -> Value {
        let t = i.type, of = type(i.a), a = value(i.a, &m), name = i.function.airName
        var values = [a]
        if i.b != .none { values.append(value(i.b, &m)) }
        if i.c != .none { values.append(value(i.c, &m)) }
        var types = [m.type(of)]
        if i.b != .none { types.append(m.type(type(i.b))) }
        if i.c != .none { types.append(m.type(type(i.c))) }
        let s = Lowering.suffix(of), effect: Module.Effect = i.function.isOfMany ? .threads : .none, k = key(i, of)
        switch i.function {
        case .clz, .ctz: types.append(m.type(.bool)); values.append(m.flag(false))
        case .matrixLoad, .matrixStore:
            // `x` is how many numbers a row of the memory has.
            let pointer = i.function == .matrixLoad ? of : type(i.b), matrix = i.function == .matrixLoad ? t : of
            let wide = ValueType(.int64, 2), w = m.type(wide)
            values += [m.pair(Int(i.x), 8), m.pair(1, Int(i.x)), m.zero(wide)]
            let name = (i.function == .matrixLoad ? "air.simdgroup_matrix_8x8_load" : "air.simdgroup_matrix_8x8_store") + Lowering.suffix(matrix) + ".p\(pointer.space.number)" + Lowering.suffix(matrix.lane).dropFirst()
            return call(m.declared(k, .threads, m.type(i.function == .matrixLoad ? t : .nothing), types + [w, w, w]) { name }, values, makesValue: i.function == .matrixLoad)
        case .matrixFill: return call(m.declared(k, .threads, m.type(t), types) { "air.simdgroup_matrix_8x8_init_diag" + Lowering.suffix(t) + s }, values)
        case .matrixMultiply, .matrixMultiplyAdd:
            if values.count == 2 { values.append(m.zero(t)); types.append(m.type(t)) }
            return call(m.declared(UInt64(Function.matrixMultiply.rawValue) << 48 | 1 << 60 | UInt64(of.key), .threads, m.type(t), types) { "air.simdgroup_matrix_8x8_multiply_accumulate" + s + s + s + s }, values, flags: flags)
        default: break
        }
        let isFloat = of.scalar.isFloat, isFast = of.scalar == .float && !program.isPrecise && i.function.rawValue <= Function.ldexp.rawValue
        let f = m.declared(k, effect, m.type(t), types) {
            switch i.function {
            case .simdBallot: return "air.simd_ballot.i64"
            case .any, .all, .simdAny, .simdAll: return "air." + name + (of.lanes == 1 ? "" : s)
            case .unpackUnorm4x8, .unpackSnorm4x8: return "air." + name + Lowering.suffix(t)
            default: break
            }
            if isFloat { return "air." + (isFast ? "fast_" : "") + (i.function == .abs || i.function == .min || i.function == .max ? "f" : "") + name + s }
            return "air." + name + (i.function.minds ? Lowering.sign(of) : "") + s
        }
        return call(f, values, flags: t.scalar.isFloat ? flags : 0)
    }
}

extension Function {
    /// Whether the function for whole numbers says in its name whether they have a sign.
    var minds: Bool {
        switch self { case .abs, .min, .max, .clamp, .multiplyHigh, .extractBits, .simdSum, .simdProduct, .simdMin, .simdMax, .simdAnd, .simdOr, .simdXor, .simdPrefixSum, .simdPrefixSumInclusive, .simdBroadcast, .simdBroadcastFirst, .simdShuffle, .simdShuffleDown, .simdShuffleUp, .quadBroadcast, .quadSum: true; default: false }
    }
    var airName: String { functionNames[Int(rawValue)] }
}

/// The names of the functions, in their order.
private let functionNames = [
    "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "exp", "exp2", "exp10", "log", "log2", "log10", "pow", "powr", "sqrt",
    "rsqrt", "floor", "ceil", "round", "rint", "trunc", "fract", "abs", "min", "max", "clamp", "saturate", "fmod", "ldexp", "sign", "fma", "dot", "mix",
    "popcount", "clz", "ctz", "reverse_bits", "mul_hi", "rotate", "extract_bits", "pack.unorm4x8", "unpack.unorm4x8", "pack.snorm4x8", "unpack.snorm4x8",
    "any", "all", "dfdx", "dfdy", "fwidth", "simd_sum", "simd_product", "simd_min", "simd_max", "simd_and", "simd_or", "simd_xor",
    "simd_prefix_exclusive_sum", "simd_prefix_inclusive_sum", "simd_broadcast", "simd_broadcast_first", "simd_shuffle", "simd_shuffle_down",
    "simd_shuffle_up", "simd_any", "simd_all", "simd_ballot", "quad_broadcast", "quad_sum",
    "", "", "", "", "",
]
