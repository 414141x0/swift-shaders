// AIR/Lowering+Stages.swift
// What only some stages do: make meshes, work on the pixels of a tile, and look at a value elsewhere in the pixel.

import ShaderIR

extension Lowering {
    mutating func setMesh(_ i: Instruction, _ m: inout Module) -> Value {
        let part = MeshPart(rawValue: i.x) ?? .position, u = m.type(.uint), t = type(i.b), b = value(i.b, &m), isGrid = part == .gridSize
        let handle = isGrid ? m.gridHandle() : m.meshHandle(), mesh = signature.value(isGrid ? .grid : .mesh)
        let (name, number): (String, Int?) = switch part {
        case .gridSize: ("air.set_threadgroups_per_grid_mesh_properties", nil)
        case .triangleCount: ("air.set_primitive_count_mesh", nil)
        case .position: ("air.set_position_mesh", nil)
        case .index: ("air.set_index_mesh", nil)
        case .cornerData: ("air.set_vertex_data_mesh" + Lowering.suffix(t), Int(i.y))
        case .triangleData: ("air.set_primitive_data_mesh" + Lowering.suffix(t), Int(i.y))
        case .clip: ("air.set_clip_distance_mesh", Int(i.y))
        case .pointSize: ("air.set_point_size_mesh", nil)
        case .layer: ("air.set_render_target_array_index_mesh.i32", nil)
        case .viewport: ("air.set_viewport_array_index_mesh.i32", nil)
        case .isHidden: ("air.set_primitive_culled_mesh", nil)
        case .number: ("air.set_primitive_id_mesh", nil)
        }
        // Which value it is, which corner or triangle, and the value.
        var types = [handle], values = [mesh]
        if let number { types.append(u); values.append(m.int(number)) }
        if i.a != .none { types.append(u); values.append(value(i.a, &m)) }
        return call(m.declared(key(i, t) | UInt64(i.x) << 40, .changes, m.type(.nothing), types + [m.type(t)]) { name }, values + [b], makesValue: false)
    }

    /// The pixels of a tile: what each keeps, as a pointer, and the colours that are being painted.
    mutating func tile(_ i: Instruction, _ m: inout Module) -> Value {
        let u = m.type(.uint), short = ValueType(.uint16), two = m.type(ValueType(.uint16, 2)), at = value(i.a, &m), sample = value(i.b, &m), none = m.constant(Constant(short, .zero))
        switch i.op {
        case .tilePixel:
            let bytes = ValueType.pointer(to: ValueType(.uint8), in: .tile)
            let p = call(m.declared(key(i, .nothing), .reads, m.type(bytes), [two, u, m.type(short)]) { "air.imageblock_data" }, [at, sample, none])
            return cast(11, i.x == 0 ? p : address(m.type(ValueType(.uint8)), p, [m.wide(Int(i.x))]), m.type(i.type))
        case .readTarget:
            return call(m.declared(key(i, i.type), .reads, m.type(i.type), [u, two, u, m.type(short)]) { "air.load.implicit_imageblock" + Lowering.suffix(i.type) }, [m.int(Int(i.x)), at, sample, none])
        default:
            let t = type(i.c)
            return call(m.declared(key(i, t), .changes, m.type(.nothing), [m.type(t), u, two, u, m.type(short)]) { "air.store.implicit_imageblock" + Lowering.suffix(t) }, [value(i.c, &m), m.int(Int(i.x)), at, sample, none], makesValue: false)
        }
    }

    /// What the corners gave, at another place in the pixel, or that of one corner.
    mutating func interpolate(_ i: Instruction, _ m: inout Module) -> Value {
        let from = type(i.a), a = value(i.a, &m), k = key(i, i.type) | UInt64(min(i.x, 4)) << 40, s = Lowering.suffix(i.type)
        if i.x >= 4 { return call(m.declared(k, .reads, m.type(i.type), [m.type(from), m.type(.uint)]) { "air.get_vertex_value" + s }, [a, m.int(Int(i.x) - 4)]) }
        let spot = ["center", "centroid", "offset", "sample"][Int(i.x)]
        let more = i.b == .none ? [] : [i.b]
        return call(m.declared(k, .reads, m.type(i.type), [m.type(from)] + more.map { m.type(type($0)) }) { "air.interpolate_" + spot + "_perspective" + s }, [a] + more.map { value($0, &m) })
    }
}
