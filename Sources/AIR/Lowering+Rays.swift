// AIR/Lowering+Rays.swift
// Rays. What is asked about a hit says which of the GPU's functions follows the ray, so that it doesn't work out what nobody wants.

import ShaderIR

/// What a ray has to find out, and what it goes through. It is a part of the name of each function.
struct RayTags: OptionSet {
    var rawValue: UInt8
    static let scene = RayTags(rawValue: 1), triangle = RayTags(rawValue: 2), curve = RayTags(rawValue: 4), world = RayTags(rawValue: 8), time = RayTags(rawValue: 16)
    var name: String {
        (contains(.scene) ? ".instancing" : "") + (contains(.triangle) ? ".triangle_data" : "") + (contains(.curve) ? ".curve_data" : "") + (contains(.world) ? ".world_space_data" : "")
            + (contains(.time) ? contains(.scene) ? ".primitive_motion.instance_motion" : ".primitive_motion" : "")
    }
}

extension Lowering {
    /// Looks up what is asked about each ray, and makes room for those that go step by step.
    mutating func prepareRays(_ m: inout Module) {
        for (n, i) in program.instructions.enumerated() where i.op == .trace || i.op == .search {
            var tags: RayTags = type(i.a).detail == 1 ? .scene : []
            if i.op == .trace, RayRules(bits: program.constants[i.b.index].uint).hasTime { tags.insert(.time) }
            questions[n] = tags
        }
        guard !questions.isEmpty else { return }
        for i in program.instructions where i.op == .rayFact {
            switch RayFact(rawValue: i.x) ?? .kind {
            case .place, .isFront: questions[i.a.index]?.insert(.triangle)
            case .alongCurve: questions[i.a.index]?.insert(.curve)
            case .toObject0, .toObject1, .toObject2, .toObject3, .toWorld0, .toWorld1, .toWorld2, .toWorld3: if program.instructions[i.a.index].op == .trace { questions[i.a.index]?.insert(.world) }
            case .kind, .distance, .curveDistance, .primitive, .geometry, .data, .instance, .label, .origin, .direction, .isOpen: break
            }
        }
        for n in searches { values[n] = call(m.declared(rayKey(.search, 1, n), .changes, m.type(ValueType(form: .search)), []) { [name = questions[n]?.name ?? ""] in "air.allocate_intersection_query" + name }, []) }
    }
    mutating func finishRays(_ m: inout Module) {
        for n in searches { _ = call(m.declared(rayKey(.search, 2, n), .changes, m.type(.nothing), [m.type(ValueType(form: .search))]) { [name = questions[n]?.name ?? ""] in "air.deallocate_intersection_query" + name }, [values[n]], makesValue: false) }
    }
    private var searches: [Int] { program.instructions.indices.filter { program.instructions[$0].op == .search } }
    private func rayKey(_ op: Op, _ what: Int, _ n: Int) -> UInt64 { UInt64(op.rawValue) << 56 | UInt64(what) << 48 | UInt64(questions[n]?.rawValue ?? 0) << 40 }

    mutating func ray(_ i: Instruction, _ number: Int, _ m: inout Module) -> Value {
        if i.op == .sceneCount { return call(m.declared(key(i, type(i.a)), .reads, m.type(.uint), [m.type(type(i.a))]) { "air.get_instance_count_instance_acceleration_structure" }, [value(i.a, &m)]) }
        let none = m.type(.nothing), query = m.type(ValueType(form: .search))
        switch i.op {
        case .trace, .search:
            let tags = questions[number] ?? [], isSearch = i.op == .search
            var (types, values) = follow(i, tags, isSearch, &m)
            if !isSearch { return call(m.declared(rayKey(.trace, 0, number), .changes, hit(tags, &m), types) { "air.intersect" + tags.name }, values) }
            types.insert(query, at: 0); values.insert(self.values[number], at: 0)
            _ = call(m.declared(rayKey(.search, 0, number), .changes, none, types) { "air.reset_intersection_query" + tags.name }, values, makesValue: false)
            return self.values[number]
        case .step:
            return call(m.declared(rayKey(.step, 0, i.a.index), .changes, m.type(.bool), [query]) { [name = questions[i.a.index]?.name ?? ""] in "air.next_intersection_query" + name }, [value(i.a, &m)])
        case .answer:
            let what = RayAnswer(rawValue: i.x) ?? .stop, hasPlace = what == .box
            let f = m.declared(rayKey(.answer, Int(i.x), i.a.index), .changes, none, hasPlace ? [query, m.type(ValueType(.float))] : [query]) { [name = questions[i.a.index]?.name ?? ""] in
                (what == .stop ? "air.abort_intersection_query" : "air.commit_" + (what == .triangle ? "triangle" : what == .curve ? "curve" : "bounding_box") + "_intersection_intersection_query") + name
            }
            return call(f, hasPlace ? [value(i.a, &m), value(i.b, &m)] : [value(i.a, &m)], makesValue: false)
        default: return program.instructions[i.a.index].op == .trace ? found(i, &m) : asked(i, &m)
        }
    }

    /// What the GPU is told about a ray. The operands are where it begins, its direction, the nearest and the farthest place, a mask and a time.
    private mutating func follow(_ i: Instruction, _ tags: RayTags, _ isSearch: Bool, _ m: inout Module) -> ([Int], [Value]) {
        let r = RayRules(bits: program.constants[i.b.index].uint), scene = type(i.a), isScene = tags.contains(.scene)
        let three = m.type(ValueType(.float, 3)), float = m.type(ValueType(.float)), u = m.type(.uint), flag = m.type(.bool)
        var types = [three, three, float, float, m.type(scene)], values = (0..<4).map { value(operand(i, $0), &m) } + [value(i.a, &m)]
        func add(_ t: Int, _ v: Value) { types.append(t); values.append(v) }
        if isScene { add(u, value(operand(i, 4), &m)) }
        if tags.contains(.time) { add(float, value(operand(i, 5), &m)) }
        if !isSearch {
            // No functions of the host are asked on the way, so there is nothing to hand to them.
            let table = m.tableOfHits(), bytes = ValueType.pointer(to: ValueType(.int8), in: .thread)
            add(table, call(m.declared(1 << 45, .none, table, []) { "air.get_null_intersection_function_table" }, []))
            add(m.type(bytes), m.zero(bytes))
            add(m.type(ValueType(.int64)), m.wide(0))
        }
        for x in [r.isFrontCounterclockwise ? 1 : 0, r.unseenSide.rawValue, r.unseen.rawValue, r.unseenOpacity.rawValue, r.opacity.rawValue, r.has.rawValue] { add(u, m.int(Int(x))) }
        // Nothing is said about which curves there are.
        add(u, m.int(-1)); add(u, m.int(-1)); add(u, m.int(0))
        if isScene { add(flag, m.flag(r.isInPlace)) }
        add(flag, m.flag(r.endsAnywhere))
        return (types, values)
    }

    /// The struct that `intersect` gives.
    private func hit(_ tags: RayTags, _ m: inout Module) -> Int {
        let u = m.type(.uint), float = m.type(ValueType(.float)), three = m.type(ValueType(.float, 3))
        var all = [u, float, u, u, m.type(.pointer(to: ValueType(.uint8), in: .device))]
        if tags.contains(.scene) { all += [u, u] }
        if tags.contains(.triangle) { all += [m.type(ValueType(.float, 2)), m.type(.bool)] }
        if tags.contains(.curve) { all.append(float) }
        if tags.contains(.world) { all += [Int](repeating: three, count: 8) }
        return m.structure(all, packed: false)
    }
    /// A part of that struct.
    private mutating func found(_ i: Instruction, _ m: inout Module) -> Value {
        let tags = questions[i.a.index] ?? [], instance = 5, triangle = instance + (tags.contains(.scene) ? 2 : 0), curve = triangle + (tags.contains(.triangle) ? 2 : 0), world = curve + (tags.contains(.curve) ? 1 : 0)
        let fact = RayFact(rawValue: i.x) ?? .kind
        let place = switch fact {
        case .kind: 0
        case .distance: 1
        case .primitive: 2
        case .geometry: 3
        case .data: 4
        case .instance: instance
        case .label: instance + 1
        case .place: triangle
        case .isFront: triangle + 1
        case .alongCurve: curve
        case .toObject0, .toObject1, .toObject2, .toObject3, .toWorld0, .toWorld1, .toWorld2, .toWorld3: world + Int(fact.rawValue - RayFact.toObject0.rawValue)
        case .curveDistance, .origin, .direction, .isOpen: preconditionFailure("only a candidate knows that")
        }
        return field(value(i.a, &m), place)
    }

    /// A question to a search that goes on: about the candidate, or about what was taken last.
    private mutating func asked(_ i: Instruction, _ m: inout Module) -> Value {
        let fact = RayFact(rawValue: i.x) ?? .kind, isCandidate = i.y == 1, who = isCandidate ? "candidate" : "committed", tags = questions[i.a.index]?.name ?? "", query = m.type(ValueType(form: .search))
        func ask(_ name: String, _ t: Int, as fact: RayFact? = nil, _ m: inout Module) -> Value { call(m.declared(rayKey(.rayFact, Int(fact?.rawValue ?? i.x) << 1 | (isCandidate ? 1 : 0), i.a.index), .reads, t, [query]) { "air." + name + "_intersection_query" + tags }, [value(i.a, &m)]) }
        let t = m.type(i.type)
        switch fact {
        case .kind: return ask("get_\(who)_intersection_type", t, &m)
        case .distance: return ask(isCandidate ? "get_candidate_triangle_distance" : "get_committed_distance", t, &m)
        case .curveDistance: return ask("get_candidate_curve_distance", t, &m)
        case .primitive: return ask("get_\(who)_primitive_id", t, &m)
        case .geometry: return ask("get_\(who)_geometry_id", t, &m)
        case .data: return ask("get_\(who)_primitive_data", t, &m)
        case .instance: return ask("get_\(who)_instance_id", t, &m)
        case .label: return ask("get_\(who)_user_instance_id", t, &m)
        case .place: return ask("get_\(who)_triangle_barycentric_coord", t, &m)
        case .isFront: return ask("is_\(who)_triangle_front_facing", t, &m)
        case .alongCurve: return ask("get_\(who)_curve_parameter", t, &m)
        case .origin: return ask("get_\(who)_ray_origin", t, &m)
        case .direction: return ask("get_\(who)_ray_direction", t, &m)
        case .isOpen: return ask("is_candidate_non_opaque_bounding_box", t, &m)
        case .toObject0, .toObject1, .toObject2, .toObject3, .toWorld0, .toWorld1, .toWorld2, .toWorld3:
            let column = Int(fact.rawValue - RayFact.toObject0.rawValue), three = m.type(ValueType(.float, 3))
            let name = "get_\(who)_" + (column < 4 ? "world_to_object" : "object_to_world") + "_transform"
            return field(ask(name, m.structure([three, three, three, three], packed: false), as: column < 4 ? .toObject0 : .toWorld0, &m), column & 3)
        }
    }
}
