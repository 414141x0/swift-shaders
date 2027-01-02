// AIR/Lowering+Rays.swift
// Rays. What is asked about a hit says which of the GPU's functions follows the ray, so that it doesn't work out what nobody wants.

import ShaderIR

/// What a ray has to find out, and what it goes through. It is a part of the name of each function.
struct RayTags: OptionSet {
    var rawValue: UInt8
    static let scene = RayTags(rawValue: 1), triangle = RayTags(rawValue: 2), curve = RayTags(rawValue: 4), world = RayTags(rawValue: 8), time = RayTags(rawValue: 16), deep = RayTags(rawValue: 32)
    /// Functions are called on the way.
    static let calls = RayTags(rawValue: 64)
    static let deepName = "multi_level_instancing"
    var names: [String] {
        var all: [String] = []
        if contains(.calls) { all.append("intersection_function_buffer") }
        if contains(.deep) { all.append(Self.deepName) } else if contains(.scene) { all.append("instancing") }
        if contains(.triangle) { all.append("triangle_data") }
        if contains(.curve) { all.append("curve_data") }
        if contains(.world) { all.append("world_space_data") }
        if contains(.time) { all.append("primitive_motion"); if contains(.scene) { all.append("instance_motion") } }
        return all
    }
    var name: String { names.reduce("") { $0 + "." + $1 } }
}
extension RayTags {
    init(_ rules: RayRules, isScene: Bool, isSearch: Bool = false) {
        self = isScene ? .scene : []
        if rules.hasTime, !isSearch { insert(.time) }
        if rules.levels > 1 { insert(.deep) }
    }
    /// What the function and the ray that calls it say together: they have to say the same.
    init(_ m: Meeting) { self.init(m.rules, isScene: m.isScene); insert(.calls); add(facts: m.facts) }
    mutating func add(_ fact: RayFact, isSearch: Bool = false) {
        switch fact {
        case .place, .isFront: insert(.triangle)
        case .alongCurve: insert(.curve)
        case .toObject0, .toObject1, .toObject2, .toObject3, .toWorld0, .toWorld1, .toWorld2, .toWorld3: if !isSearch { insert(.world) }
        case .kind, .distance, .curveDistance, .primitive, .geometry, .data, .instance, .label, .depth, .origin, .direction, .isOpen: break
        }
    }
    mutating func add(facts: UInt32) { for n in 0..<32 as Range<Int32> where facts >> UInt32(n) & 1 == 1 { if let f = RayFact(rawValue: n) { add(f) } } }
}

extension Lowering {
    /// Looks up what is asked about each ray, and makes room for those that go step by step.
    mutating func prepareRays(_ m: inout Module) {
        for (n, i) in program.instructions.enumerated() where i.op == .trace || i.op == .search {
            var tags = RayTags(RayRules(bits: program.constants[i.b.index].uint), isScene: type(i.a).detail == 1, isSearch: i.op == .search)
            if calls(i) { tags.insert(.calls); tags.add(facts: program.constants[operand(i, 9).index].uint) }
            questions[n] = tags
        }
        guard !questions.isEmpty else { return }
        for i in program.instructions where i.op == .rayFact {
            if let fact = RayFact(rawValue: i.x), wanted[i.a.index]?.contains(fact) != true { wanted[i.a.index, default: []].append(fact) }
            questions[i.a.index]?.add(RayFact(rawValue: i.x) ?? .kind, isSearch: program.instructions[i.a.index].op == .search)
        }
        for n in searches { values[n] = call(m.declared(rayKey(.search, 1, n), .changes, m.type(ValueType(form: .search)), levels(n, &m).0) { [name = questions[n]?.name ?? ""] in "air.allocate_intersection_query" + name }, levels(n, &m).1) }
    }
    mutating func finishRays(_ m: inout Module) {
        for n in searches { _ = call(m.declared(rayKey(.search, 2, n), .changes, m.type(.nothing), [m.type(ValueType(form: .search))]) { [name = questions[n]?.name ?? ""] in "air.deallocate_intersection_query" + name }, [values[n]], makesValue: false) }
    }
    /// How many scenes can be inside of each other, for functions that want to know. They also count the shape at the end.
    private func levels(_ n: Int, _ m: inout Module) -> ([Int], [Value]) {
        guard questions[n]?.contains(.deep) == true else { return ([], []) }
        let small = ValueType(.uint8), i = program.instructions[n]
        return ([m.type(small)], [m.constant(Constant(small, [UInt64(RayRules(bits: program.constants[i.b.index].uint).levels) + 1, 0, 0, 0]))])
    }
    /// Whether functions are called on the way of this one.
    private func calls(_ i: Instruction) -> Bool { i.op == .trace && i.y > 6 }
    private var searches: [Int] { program.instructions.indices.filter { program.instructions[$0].op == .search } }
    private func rayKey(_ op: Op, _ what: Int, _ n: Int) -> UInt64 { UInt64(op.rawValue) << 56 | UInt64(what) << 48 | UInt64(questions[n]?.rawValue ?? 0) << 40 }

    mutating func ray(_ i: Instruction, _ number: Int, _ m: inout Module) -> Value {
        if i.op == .sceneCount { return call(m.declared(key(i, type(i.a)), .reads, m.type(.uint), [m.type(type(i.a))]) { "air.get_instance_count_instance_acceleration_structure" }, [value(i.a, &m)]) }
        if i.op == .sceneShape {
            return call(m.declared(key(i, type(i.a)), .reads, m.type(i.type), [m.type(type(i.a)), m.type(.uint)]) { "air.get_primitive_acceleration_structure_instance_acceleration_structure" }, [value(i.a, &m), value(i.b, &m)])
        }
        let none = m.type(.nothing), query = m.type(ValueType(form: .search))
        switch i.op {
        case .trace, .search:
            let tags = questions[number] ?? [], isSearch = i.op == .search
            var (types, values) = follow(i, number, tags, isSearch, &m)
            if !isSearch {
                let all = call(m.declared(rayKey(.trace, 0, number), .changes, hit(tags, &m), types) { "air.intersect" + tags.name }, values)
                for f in wanted[number] ?? [] { if let p = place(of: f, tags) { let v = field(all, p); found[[number, p]] = f == .depth ? cast(1, v, m.type(.uint)) : v } }
                if tags.contains(.deep) { ways[number] = ways[number]?.map { copied($0, Int(RayRules(bits: program.constants[i.b.index].uint).levels), &m) } }
                return all
            }
            types.insert(query, at: 0); values.insert(self.values[number], at: 0)
            _ = call(m.declared(rayKey(.search, 0, number), .changes, none, types) { "air.reset_intersection_query" + tags.name }, values, makesValue: false)
            return self.values[number]
        case .step:
            return call(m.declared(rayKey(.step, 0, i.a.index), .changes, m.type(.bool), [query] + levels(i.a.index, &m).0) { [name = questions[i.a.index]?.name ?? ""] in "air.next_intersection_query" + name }, [value(i.a, &m)] + levels(i.a.index, &m).1)
        case .answer:
            let what = RayAnswer(rawValue: i.x) ?? .stop, hasPlace = what == .box
            let f = m.declared(rayKey(.answer, Int(i.x), i.a.index), .changes, none, hasPlace ? [query, m.type(ValueType(.float))] : [query]) { [name = questions[i.a.index]?.name ?? ""] in
                (what == .stop ? "air.abort_intersection_query" : "air.commit_" + (what == .triangle ? "triangle" : what == .curve ? "curve" : "bounding_box") + "_intersection_intersection_query") + name
            }
            return call(f, hasPlace ? [value(i.a, &m), value(i.b, &m)] : [value(i.a, &m)], makesValue: false)
        default: return program.instructions[i.a.index].op == .trace ? found(i, &m) : asked(i, &m)
        }
    }

    /// The same numbers in other memory. The next ray writes where the GPU has put those of this one, though nobody says so.
    private mutating func copied(_ p: Value, _ count: Int, _ m: inout Module) -> Value {
        let u = m.type(.uint), whole = m.array(of: u, count), q = address(whole, room(whole, alignment: 4, &m), [m.wide(0), m.wide(0)])
        for k in 0..<count { store(load(.uint, address(u, p, [m.wide(k)]), &m), .uint, at: address(u, q, [m.wide(k)])) }
        return q
    }

    /// What the GPU is told about a ray. The operands are where it begins, its direction, the nearest and the farthest place, a mask and a time.
    private mutating func follow(_ i: Instruction, _ number: Int, _ tags: RayTags, _ isSearch: Bool, _ m: inout Module) -> ([Int], [Value]) {
        let r = RayRules(bits: program.constants[i.b.index].uint), scene = type(i.a), isScene = tags.contains(.scene)
        let three = m.type(ValueType(.float, 3)), float = m.type(ValueType(.float)), u = m.type(.uint), flag = m.type(.bool)
        var types = [three, three, float, float, m.type(scene)], values = (0..<4).map { value(operand(i, $0), &m) } + [value(i.a, &m)]
        func add(_ t: Int, _ v: Value) { types.append(t); values.append(v) }
        if isScene { add(u, value(operand(i, 4), &m)) }
        if tags.contains(.time) { add(float, value(operand(i, 5), &m)) }
        if !isSearch {
            let bytes = ValueType.pointer(to: ValueType(.int8), in: .thread), wide = m.type(ValueType(.int64))
            if calls(i) {
                // Each function is known by eight bytes, and there is one for each kind of thing.
                add(m.type(.pointer(to: ValueType(.uint8), in: .device)), value(operand(i, 6), &m))
                add(wide, m.wide(24)); add(wide, m.wide(8))
                add(m.type(bytes), value(operand(i, 7), &m)); add(wide, m.wide(Int(program.constants[operand(i, 8).index].uint)))
            } else {
                let table = m.tableOfHits()
                add(table, call(m.declared(1 << 45, .none, table, []) { "air.get_null_intersection_function_table" }, []))
                add(m.type(bytes), m.zero(bytes)); add(wide, m.wide(0))
            }
            if tags.contains(.deep) {
                // Which instances lead there, and the numbers that the host gave them, come back in memory.
                let (t, v) = levels(number, &m), whole = m.array(of: u, Int(r.levels)), one = m.type(.pointer(to: .uint, in: .thread))
                add(t[0], v[0])
                for _ in 0..<2 { add(one, address(whole, room(whole, alignment: 4, &m), [m.wide(0), m.wide(0)])) }
                ways[number] = values.suffix(2)
            }
        }
        for x in [r.isFrontCounterclockwise ? 1 : 0, r.unseenSide.rawValue, r.unseen.rawValue, r.unseenOpacity.rawValue, r.opacity.rawValue, r.has.rawValue] { add(u, m.int(Int(x))) }
        // Nothing is said about which curves there are.
        add(u, m.int(-1)); add(u, m.int(-1)); add(u, m.int(0))
        if isScene { add(flag, m.flag(r.isInPlace)) }
        add(flag, m.flag(r.endsAnywhere))
        // Which function is the first, and how many there are for each part of a shape.
        if tags.contains(.calls) { add(u, m.int(0)); add(u, m.int(1)) }
        return (types, values)
    }

    /// The struct that `intersect` gives.
    private func hit(_ tags: RayTags, _ m: inout Module) -> Int {
        let u = m.type(.uint), float = m.type(ValueType(.float)), three = m.type(ValueType(.float, 3))
        var all = [u, float, u, u, m.type(.pointer(to: ValueType(.uint8), in: .device))]
        // Which of the functions took it.
        if tags.contains(.calls) { all.append(u) }
        if tags.contains(.deep) { all.append(m.type(ValueType(.uint8))) } else if tags.contains(.scene) { all += [u, u] }
        if tags.contains(.triangle) { all += [m.type(ValueType(.float, 2)), m.type(.bool)] }
        if tags.contains(.curve) { all.append(float) }
        if tags.contains(.world) { all += [Int](repeating: three, count: 8) }
        return m.structure(all, packed: false)
    }
    /// Which part of that struct says it, if one does.
    private func place(of fact: RayFact, _ tags: RayTags) -> Int? {
        let instance = tags.contains(.calls) ? 6 : 5, triangle = instance + (tags.contains(.deep) ? 1 : tags.contains(.scene) ? 2 : 0), curve = triangle + (tags.contains(.triangle) ? 2 : 0), world = curve + (tags.contains(.curve) ? 1 : 0)
        return switch fact {
        case .kind: 0
        case .distance: 1
        case .primitive: 2
        case .geometry: 3
        case .data: 4
        case .instance: tags.contains(.deep) ? nil : instance
        case .label: tags.contains(.deep) ? nil : instance + 1
        case .depth: instance
        case .place: triangle
        case .isFront: triangle + 1
        case .alongCurve: curve
        case .toObject0, .toObject1, .toObject2, .toObject3, .toWorld0, .toWorld1, .toWorld2, .toWorld3: world + Int(fact.rawValue - RayFact.toObject0.rawValue)
        case .curveDistance, .origin, .direction, .isOpen: nil
        }
    }
    private mutating func found(_ i: Instruction, _ m: inout Module) -> Value {
        let fact = RayFact(rawValue: i.x) ?? .kind
        if let way = ways[i.a.index], fact == .instance || fact == .label { return load(.uint, address(m.type(.uint), way[fact == .instance ? 0 : 1], [cast(1, value(i.b, &m), m.type(ValueType(.uint64)))]), &m) }
        guard let p = place(of: fact, questions[i.a.index] ?? []), let v = found[[i.a.index, p]] else { preconditionFailure("only a candidate knows that") }
        return v
    }

    /// A question to a search that goes on: about the candidate, or about what was taken last.
    private mutating func asked(_ i: Instruction, _ m: inout Module) -> Value {
        let fact = RayFact(rawValue: i.x) ?? .kind, isCandidate = i.y == 1, who = isCandidate ? "candidate" : "committed", tags = questions[i.a.index]?.name ?? "", query = m.type(ValueType(form: .search))
        let level = i.b == .none ? [] : [value(i.b, &m)]
        func ask(_ name: String, _ t: Int, as fact: RayFact? = nil, _ m: inout Module) -> Value {
            call(m.declared(rayKey(.rayFact, Int(fact?.rawValue ?? i.x) << 1 | (isCandidate ? 1 : 0), i.a.index), .reads, t, [query] + level.map { _ in m.type(.uint) }) { "air." + name + "_intersection_query" + tags }, [value(i.a, &m)] + level)
        }
        let t = m.type(i.type)
        switch fact {
        case .kind: return ask("get_\(who)_intersection_type", t, &m)
        case .distance: return ask(isCandidate ? "get_candidate_triangle_distance" : "get_committed_distance", t, &m)
        case .curveDistance: return ask("get_candidate_curve_distance", t, &m)
        case .primitive: return ask("get_\(who)_primitive_id", t, &m)
        case .geometry: return ask("get_\(who)_geometry_id", t, &m)
        case .data: return ask("get_\(who)_primitive_data", t, &m)
        case .depth: return cast(1, ask("get_\(who)_instance_count", m.type(ValueType(.uint8)), &m), t)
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
