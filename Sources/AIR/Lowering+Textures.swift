// AIR/Lowering+Textures.swift
// Every kind of texture has functions of its own, which differ in what they are told: a layer, a side, something beside the place.

import ShaderIR

extension Lowering {
    /// What the functions of a texture are told, one after the other, with the types.
    private struct Given {
        var types: [Int], values: [Value]
        mutating func add(_ t: Int, _ v: Value) { types.append(t); values.append(v) }
    }
    /// The place of a pixel, and how far something is beside a place. A cube knows no beside.
    private func places(_ s: TextureShape) -> (at: ValueType, pixel: ValueType, beside: ValueType?) {
        let n = s.form == .line ? 1 : s.form == .volume || s.form == .cube ? 3 : 2
        return (ValueType(.float, n), ValueType(.uint32, s.form == .cube ? 2 : n), s.form == .cube ? nil : ValueType(.int32, n))
    }
    /// What a function gives: the colour or the depth, and behind it something about whether the texture is there.
    private func answer(_ t: ValueType, _ m: inout Module) -> Int { m.structure([m.type(t), m.type(ValueType(.int8))], packed: false) }

    /// The operands are the sampler, the place, the layer, what is beside it, the least level, and then what the look takes: a level, a bias, two steps or the number of a lane.
    mutating func sample(_ i: Instruction, _ number: Int, _ m: inout Module) -> Value {
        let texture = type(i.a), shape = texture.shape, name = shape.name, u = m.type(.uint), float = m.type(ValueType(.float)), flag = m.type(.bool), (at, _, beside) = places(shape)
        let look = Look(rawValue: program.constants[i.b.index].uint) ?? .fitting, compares = i.c != .none, isGather = look == .gather
        var all = Given(types: [m.type(texture), m.type(.sampler)], values: [value(i.a, &m), value(operand(i, 0), &m)])
        func more(_ k: Int, _ m: inout Module) -> Value { value(operand(i, 5 + k), &m) }
        if shape.isDepth { all.add(u, m.int(1)) }
        all.add(m.type(at), value(operand(i, 1), &m))
        if shape.isLayered { all.add(u, value(operand(i, 2), &m)) }
        if compares { all.add(float, value(i.c, &m)) }
        let least = value(operand(i, 4), &m)
        if look == .steps { all.add(m.type(at), more(0, &m)); all.add(m.type(at), more(1, &m)); all.add(float, least) }
        if let beside {
            all.add(flag, m.flag(shape.form != .line))
            all.add(m.type(beside), type(operand(i, 3)) == beside ? value(operand(i, 3), &m) : m.zero(beside))
        }
        switch look {
        case .steps: break
        case .gather: if !shape.isDepth { all.add(u, more(0, &m)) }
        case .fitting, .level, .bias: all.add(flag, m.flag(look == .level)); all.add(float, more(0, &m)); all.add(float, least)
        }
        all.add(u, m.int(Int(texture.access.rawValue)))
        // A depth is one number, but there are four of them around a place.
        let four = ValueType(texture.scalar, 4), t = isGather || !shape.isDepth ? four : ValueType(.float)
        // The kind of whole numbers is a part of the name, that of others isn't.
        let suffix = isGather && compares ? ".f32" : (t.scalar.isFloat ? "" : Lowering.sign(t)) + Lowering.suffix(t)
        let f = m.declared(key(i, texture) | UInt64(look.rawValue) << 40 | (compares ? 1 << 44 : 0), .samples, answer(t, &m), all.types) {
            "air." + (isGather ? "gather_" : "sample_") + (compares ? "compare_" : "") + name + (look == .steps ? "_grad" : "") + suffix
        }
        let found = call(f, all.values)
        answers[number] = found
        return field(found, 0)
    }

    /// Reads or writes one pixel; if there is a second part, past what a core keeps. The operands are the place, the side, the layer, the level or the sample, and the colour.
    mutating func pixel(_ i: Instruction, _ m: inout Module) -> Value {
        let texture = type(i.a), shape = texture.shape, u = m.type(.uint), (_, at, beside) = places(shape), isRead = i.op == .readTexture
        let t = isRead && shape.isDepth ? ValueType(.float) : ValueType(texture.scalar, 4), suffix = (isRead && t.scalar.isFloat ? "" : Lowering.sign(t)) + Lowering.suffix(t)
        var all = Given(types: [m.type(texture)], values: [value(i.a, &m)])
        if isRead { all.add(m.type(.sampler), call(m.declared(1 << 47, .changes, m.type(.sampler), []) { "air.get_read_sampler" }, [])) }
        if shape.isDepth { all.add(u, m.int(1)) }
        all.add(m.type(at), value(operand(i, 0), &m))
        if shape.form == .cube { all.add(u, value(operand(i, 1), &m)) }
        if shape.isLayered { all.add(u, value(operand(i, 2), &m)) }
        if !isRead { all.add(m.type(t), value(operand(i, 4), &m)) } else if let beside, shape.form != .line, !shape.hasSamples { all.add(m.type(beside), m.zero(beside)) }
        all.add(u, value(operand(i, 3), &m))
        all.add(u, m.int(Int(texture.access.rawValue)))
        let isShared = i.b != .none, k = key(i, texture) | (isShared ? 1 << 40 : 0), name = shape.name + (isShared ? ".device_coherent" : "")
        if isRead { return field(call(m.declared(k, .reads, answer(t, &m), all.types) { "air.read_" + name + suffix }, all.values), 0) }
        return call(m.declared(k, .writes, m.type(.nothing), all.types) { "air.write_" + name + (t.scalar.isFloat ? Lowering.suffix(t) : suffix) }, all.values, makesValue: false)
    }

    /// Something about a texture, or how many functions a table has.
    mutating func fact(_ i: Instruction, _ m: inout Module) -> Value {
        let of = type(i.a), shape = of.shape, fact = TextureFact(rawValue: i.x) ?? .width, k = key(i, of) | UInt64(i.x) << 40, a = value(i.a, &m), handle = m.type(of)
        if of.form == .functions { return call(m.declared(k, .reads, m.type(.uint), [handle]) { "air.get_size_visible_function_table" }, [a]) }
        func ask(_ what: String, _ result: ValueType, _ m: inout Module) -> Value { call(m.declared(k, .reads, m.type(result), [handle]) { "air." + what + "_" + shape.name }, [a]) }
        switch fact {
        case .width, .height, .depth:
            let what = ["air.get_width_", "air.get_height_", "air.get_depth_"][Int(i.x)] + shape.name
            if shape.hasSamples { return call(m.declared(k, .reads, m.type(.uint), [handle]) { what }, [a]) }
            return call(m.declared(k, .reads, m.type(.uint), [handle, m.type(.uint)]) { what }, [a, i.b == .none ? m.int(0) : value(i.b, &m)])
        case .layers: return ask("get_array_size", .uint, &m)
        case .levels: return ask("get_num_mip_levels", .uint, &m)
        case .samples: return ask("get_num_samples", .uint, &m)
        case .isMissing: return ask("is_null", .bool, &m)
        case .level, .levelUnclamped:
            let f = m.declared(k, .samples, m.type(ValueType(.float)), [handle, m.type(.sampler), m.type(places(shape).at), m.type(.uint)]) { (fact == .level ? "air.calculate_clamped_lod_" : "air.calculate_unclamped_lod_") + shape.name }
            return call(f, [a, value(i.b, &m), value(i.c, &m), m.int(Int(of.access.rawValue))])
        }
    }

    /// The operands are the place, the side, the layer, the number, and what is expected.
    mutating func textureAtomic(_ i: Instruction, _ m: inout Module) -> Value {
        let texture = type(i.a), shape = texture.shape, u = m.type(.uint), (_, at, beside) = places(shape), four = ValueType(texture.scalar, 4), none = m.type(.nothing)
        let kind = AtomicKind(rawValue: Int32(bitPattern: program.constants[i.b.index].uint)) ?? .load, isWide = four.scalar.byteCount == 8
        var place = Given(types: [m.type(at)], values: [value(operand(i, 0), &m)])
        if shape.form == .cube { place.add(u, value(operand(i, 1), &m)) }
        if shape.isLayered { place.add(u, value(operand(i, 2), &m)) }
        if let beside { place.add(m.type(beside), m.zero(beside)) }
        let handle = m.type(texture), a = value(i.a, &m), order = [m.int(0), m.int(3)], k = key(i, texture) | UInt64(kind.rawValue) << 40
        let name = { () -> String in
            let what = switch kind {
            case .load: "load"; case .store: "store"; case .exchange: "exchange"; case .compareExchange: "compare_exchange_weak"; case .add: "fetch_add"; case .subtract: "fetch_sub"
            case .min: isWide ? "min" : "fetch_min"; case .max: isWide ? "max" : "fetch_max"; case .and: "fetch_and"; case .or: "fetch_or"; case .xor: "fetch_xor"
            }
            return "air.atomic_" + what + "_explicit_" + shape.name + Lowering.sign(four) + Lowering.suffix(four)
        }
        func number(_ k: Int, _ m: inout Module) -> Value { splat(value(operand(i, k), &m), four, &m) }
        switch kind {
        case .load: return extract(call(m.declared(k, .changes, m.type(four), [handle] + place.types + [u, u], name), [a] + place.values + order), m.int(0))
        case .store: let x = number(3, &m); return call(m.declared(k, .changes, none, [handle, m.type(four)] + place.types + [u, u], name), [a, x] + place.values + order, makesValue: false)
        case .compareExchange:
            let room = room(m.type(four), alignment: 16, &m), expected = number(4, &m), x = number(3, &m)
            store(expected, four, at: room)
            let f = m.declared(k, .changes, m.type(.bool), [handle] + place.types + [m.type(.pointer(to: four, in: .thread)), m.type(four), u, u, u], name)
            _ = call(f, [a] + place.values + [room, x, m.int(0)] + order)
            return extract(load(four, room, &m), m.int(0))
        default:
            let x = number(3, &m), f = m.declared(k, .changes, isWide ? none : m.type(four), [handle] + place.types + [m.type(four), u, u], name)
            if isWide { return call(f, [a] + place.values + [x] + order, makesValue: false) }
            return extract(call(f, [a] + place.values + [x] + order), m.int(0))
        }
    }
}
