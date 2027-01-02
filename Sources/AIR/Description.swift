// AIR/Description.swift
// What a driver has to know about a function besides its code: where its parameters come from, and where its results go.

import ShaderIR

extension Module {
    /// A node of text and numbers, and behind it how the type is called that it is about.
    private mutating func about(_ parts: [Part], _ type: String, _ name: String = "") -> Int { node(parts + [.text("air.arg_type_name"), .text(type), .text("air.arg_name"), .text(name)]) }

    mutating func describe(_ p: Program, _ s: Signature, _ function: Part) {
        let results = s.results.map { describe($0, p) }, inputs = s.parameters.enumerated().map { describe($1, number: $0, p, s) }
        var more: [Part] = []
        if p.group > 0 && !p.isForTiles { more.append(.node(node([.text("air.max_work_group_size"), .number(p.group)]))) }
        if p.mostMeshGroups > 0 { more.append(.node(node([.text("air.max_mesh_work_groups"), .number(p.mostMeshGroups)]))) }
        if p.testsFirst { more.append(.text("early_fragment_tests")) }
        let list = switch p.stage { case .kernel: "air.kernel"; case .vertex: "air.vertex"; case .fragment: "air.fragment"; case .object: "air.object"; case .mesh: "air.mesh"; case .function: "air.visible"; case .meeting: "air.intersection" }
        if let it = p.meeting { more = [.text(it.kind == .triangle ? "air.triangle" : it.kind == .box ? "air.bounding_box" : "air.curve")] + describe(RayTags(it), levels: it.rules.levels) }
        name(list, [node([function, .node(node(results.map { .node($0) })), .node(node(inputs.map { .node($0) }))] + more)])
    }

    private mutating func describe(_ r: Signature.Result, _ p: Program) -> Int {
        switch r {
        case .clips(_, let count): return about([.text("air.clip_distance"), .text("air.clip_distance_array_size"), .number(count)], "float")
        case .kept: return node(kept(p))
        case .output(let n):
            let (output, type) = p.outputs[n]
            let what: [Part] = switch output {
            case .position: [.text("air.position")] + (p.isInvariant ? [.text("air.invariant")] : [])
            case .pointSize: [.text("air.point_size")]
            case .varying(let n): [.text("air.vertex_output"), .text("user(v\(n))")]
            case .layer: [.text("air.render_target_array_index")]
            case .viewport: [.text("air.viewport_array_index")]
            case .target(let n): [.text("air.render_target"), .number(n), .number(0)]
            case .blend: [.text("air.render_target"), .number(0), .number(1)]
            case .depth(let hint): [.text("air.depth"), .text("air.depth_qualifier"), .text(hint == .any ? "air.any" : hint == .farther ? "air.greater" : "air.less")]
            case .coverage: [.text("air.sample_mask")]
            case .stencil: [.text("air.stencil")]
            case .result: [.text("air.visible_output")]
            case .isTaken: [.text("air.accept_intersection")]
            case .goesOn: [.text("air.continue_search")]
            case .takenAt: [.text("air.distance")]
            case .clip, .ofTile, .isHidden, .number: []
            }
            return about(what, AIR.name(type))
        }
    }

    /// What each pixel keeps, for a fragment shader that gets it or gives it.
    private mutating func kept(_ p: Program) -> [Part] {
        [.text("air.imageblock_data")] + pixels(p, inOrder: true) + [.text("air.arg_type_name"), .text("Pixel"), .text("air.arg_name"), .text("")]
    }
    private mutating func pixels(_ p: Program, inOrder: Bool) -> [Part] {
        guard let tile = p.tile else { return [] }
        let fields = zip(tile.types, tile.offsets).flatMap { t, place -> [Part] in
            [.number(place), .number(t.byteCount), .number(0), .text(AIR.name(t)), .text("")] + (inOrder ? [.text("air.raster_order_group"), .number(0)] : [])
        }
        return [.text("air.imageblock_data_size"), .number(tile.byteCount), .text("air.struct_type_info"), .node(node(fields)), .text("air.arg_type_align_size"), .number(tile.alignment)]
    }

    private mutating func describe(_ x: Signature.Parameter, number: Int, _ p: Program, _ s: Signature) -> Int {
        switch x {
        case .input(let n): return describe(p.inputs[n].0, p.inputs[n].1, number: number, p)
        case .kept: return node([.number(number)] + kept(p))
        case .arguments:
            let size = p.hostBytes, fields = node(describeFields(p, isBound: s.parameters.contains { if case .bound = $0 { true } else { false } }))
            let info: [Part] = [.text("air.buffer_size"), .number(size), .text("air.location_index"), .number(0), .number(1), .text("air.read"), .text("air.address_space"), .number(2), .text("air.struct_type_info"), .node(fields)]
            return about([.number(number), .text("air.indirect_buffer")] + info + [.text("air.arg_type_size"), .number(size), .text("air.arg_type_align_size"), .number(16)], "Arguments", "arguments")
        case .bound(let n):
            let f = p.fields[n], before = p.fields[..<n].reduce(0) { $1.kind == f.kind ? $0 + $1.count : $0 }
            let what: [Part] = [.number(number), .text(f.kind == .texture ? "air.texture" : "air.sampler"), .text("air.location_index"), .number(before), .number(f.count)]
            return about(what + (f.kind == .texture ? [.text(AIR.access(f.type))] : []), f.count == 1 ? AIR.name(f.type) : "array<\(AIR.name(f.type)), \(f.count)>")
        case .mesh:
            guard let mesh = p.mesh else { return node([]) }
            func data(_ all: [ValueType], _ what: String, _ letter: String) -> [Part] { all.enumerated().map { i, t in .node(about([.text(what), .number(i), .text("user(\(letter)\(i))")], AIR.name(t))) } }
            func others(_ all: [Output]) -> [Part] {
                let clips = all.count { if case .clip = $0 { true } else { false } }
                return all.compactMap { o -> Part? in
                    switch o {
                    case .clip(let n): n > 0 ? nil : .node(about([.text("air.clip_distance"), .text("air.clip_distance_array_size"), .number(clips)], "float"))
                    case .pointSize: .node(about([.text("air.point_size")], "float"))
                    case .layer: .node(about([.text("air.render_target_array_index")], "uint"))
                    case .viewport: .node(about([.text("air.viewport_array_index")], "uint"))
                    case .isHidden: .node(about([.text("air.primitive_culled")], "bool"))
                    default: .node(about([.text("air.primitive_id")], "uint"))
                    }
                }
            }
            let corner = node([.node(about([.text("air.position")], "float4"))] + data(mesh.cornerData, "air.mesh_vertex_data", "v") + others(mesh.cornerOthers))
            let triangle = node(data(mesh.triangleData, "air.mesh_primitive_data", "p") + others(mesh.triangleOthers)), kind = ["point", "line", "triangle"][mesh.each - 1]
            let info = node([.text("air.mesh_type_info"), .node(corner), .node(triangle), .number(mesh.corners), .number(mesh.triangles), .text("air." + kind)])
            let isPlain = mesh.triangleData.isEmpty && mesh.triangleOthers.isEmpty
            return about([.number(number), .text("air.mesh"), .node(info)], "mesh<Corner, \(isPlain ? "void" : "Triangle"), \(mesh.corners), \(mesh.triangles), \(kind)>", "mesh")
        case .grid: return about([.number(number), .text("air.mesh_grid_properties")], "mesh_grid_properties", "grid")
        case .payload:
            let n = (p.payloadBytes + 15) / 16, info = node([.number(0), .number(16), .number(n), .text("uint4"), .text("all")])
            return about([.number(number), .text("air.payload"), .text("air.struct_type_info"), .node(info), .text("air.arg_type_size"), .number(n * 16), .text("air.arg_type_align_size"), .number(16)], "Payload", "payload")
        case .colors:
            let targets = p.tileTargets.sorted { $0.key < $1.key }
            let info = node(targets.enumerated().flatMap { i, t -> [Part] in [.number(i * 16), .number(t.value.byteCount), .number(0), .text(AIR.name(t.value)), .text(""), .text("air.render_target"), .number(t.key)] })
            return about([.number(number), .text("air.imageblock"), .text("implicit"), .text("air.struct_type_info"), .node(info), .text("air.arg_type_align_size"), .number(16)], "imageblock<Colors, layout_implicit>", "colors")
        case .pixels: return about([.number(number), .text("air.imageblock"), .text("explicit")] + pixels(p, inOrder: false), "imageblock<Pixel, layout_explicit>", "pixels")
        }
    }

    private func describe(_ tags: RayTags, levels: UInt32) -> [Part] { tags.names.flatMap { [.text("air." + $0)] + ($0 == RayTags.deepName ? [.number(Int(levels) + 1)] : []) } }
    private static func name(_ x: RayInput) -> String {
        switch x {
        case .distance: "distance"; case .far: "max_distance"; case .primitive: "primitive_id"; case .geometry: "geometry_id"; case .instance, .instances: "instance_id"; case .label, .labels: "user_instance_id"
        case .depth: "instance_id_count"; case .depthOfLabels: "user_instance_id_count"; case .place: "barycentric_coord"; case .isFront: "front_facing"; case .isOpaque: "opaque_primitive"; case .alongCurve: "curve_parameter"; case .origin: "origin"
        case .direction: "direction"; case .data: "primitive_data"; case .toObject: "world_to_object_transform"; case .toWorld: "object_to_world_transform"; case .load: "payload"
        }
    }

    private mutating func describe(_ input: Input, _ type: ValueType, number: Int, _ p: Program) -> Int {
        func spot(_ b: Blend) -> String { b.spot == .centroid ? "centroid" : b.spot == .sample ? "sample" : "center" }
        let what: [String] = switch input {
        case .threadPosition: ["thread_position_in_grid"]
        case .groupPosition: ["threadgroup_position_in_grid"]
        case .positionInGroup: ["thread_position_in_threadgroup"]
        case .indexInGroup: ["thread_index_in_threadgroup"]
        case .gridSize: ["threads_per_grid"]
        case .groupSize: ["threads_per_threadgroup"]
        case .groupCount: ["threadgroups_per_grid"]
        case .simdLane: ["thread_index_in_simdgroup"]
        case .simdIndex: ["simdgroup_index_in_threadgroup"]
        case .simdWidth: ["threads_per_simdgroup"]
        case .simdCount: ["simdgroups_per_threadgroup"]
        case .quadLane: ["thread_index_in_quadgroup"]
        case .quadIndex: ["quadgroup_index_in_threadgroup"]
        case .vertex: ["vertex_id"]
        case .instance: ["instance_id"]
        case .firstVertex: ["base_vertex"]
        case .firstInstance: ["base_instance"]
        case .view: ["amplification_id"]
        case .viewCount: ["amplification_count"]
        case .position: ["position", "center", "no_perspective"]
        case .frontFacing: ["front_facing"]
        case .pointCoordinate: ["point_coord"]
        case .sampleIndex: ["sample_id"]
        case .barycentric(let s): ["barycentric_coord", s == .centroid ? "centroid" : "center", "perspective"]
        case .primitive: ["primitive_id"]
        case .coverage: ["sample_mask_in"]
        case .layer: ["render_target_array_index"]
        case .viewport: ["viewport_array_index"]
        case .varying(let n, let b) where b.isOpen: ["fragment_input", "user(v\(n))"] + (b.way == .flat ? ["vertex_value"] : ["interpolation_function", "perspective"])
        case .varying(let n, let b): ["fragment_input", "user(v\(n))"] + (b.way == .flat ? ["flat"] : [spot(b), b.way == .smooth ? "perspective" : "no_perspective"])
        case .ofTriangle(let n): ["fragment_input", "user(p\(n))", "flat"]
        case .target: ["render_target"]
        case .parameter: ["visible_input"]
        case .coverageLeft: ["sample_mask_in", "post_depth_coverage"]
        case .report, .tileRoom, .rayFunctions: ["buffer", "location_index"]
        case .ofRay(let what): [Self.name(what)]
        case .ofTile: []
        }
        var parts: [Part] = [.number(number)] + what.map { .text($0.utf8.last == 0x29 ? $0 : "air." + $0) }
        if input == .report { parts += [.number(1), .number(1), .text("air.read_write"), .text("air.address_space"), .number(1), .text("air.arg_type_size"), .number(4), .text("air.arg_type_align_size"), .number(4)] }
        if input == .rayFunctions { parts += [.number(2), .number(1), .text("air.read"), .text("air.address_space"), .number(1), .text("air.arg_type_size"), .number(1), .text("air.arg_type_align_size"), .number(1)] }
        if input == .ofRay(.load), let it = p.meeting {
            let info = node([.number(0), .number(16), .number(it.byteCount / 16), .text("uint4"), .text("all")])
            return about(parts + [.text("air.struct_type_info"), .node(info), .text("air.arg_type_size"), .number(it.byteCount), .text("air.arg_type_align_size"), .number(16)], "Load", "load")
        }
        if input == .ofRay(.toObject) || input == .ofRay(.toWorld) { return about(parts, "float4x3") }
        if case .tileRoom(let n) = input {
            let size = type.pointee.byteCount
            parts += [.number(n), .number(1), .text("air.read_write"), .text("air.address_space"), .number(3), .text("air.arg_type_size"), .number(size), .text("air.arg_type_align_size"), .number(size)]
        }
        if case .target(let n) = input { parts.append(.number(n)) }
        return about(parts, AIR.name(type))
    }

    /// The struct of arguments, field by field.
    private mutating func describeFields(_ p: Program, isBound: Bool) -> [Part] {
        var parts: [Part] = [], place = 0
        for (n, f) in p.fields.enumerated() {
            let isNumber = isBound && f.isBound, type = isNumber ? "ulong" : AIR.name(f.type), inOrder: [Part] = p.isOrdered ? [.text("air.raster_order_group"), .number(0)] : []
            let (what, more): (String, [Part]) = switch isNumber ? .value : f.kind {
            case .reads, .writes: ("air.buffer", [.text(f.kind == .reads ? "air.read" : "air.read_write"), .text("air.address_space"), .number(1)] + inOrder + [.text("air.arg_type_size"), .number(f.stride), .text("air.arg_type_align_size"), .number(f.type.pointee.byteCount)])
            case .texture: ("air.texture", [.text(AIR.access(f.type))] + inOrder)
            case .sampler: ("air.sampler", [])
            case .value: ("air.indirect_constant", [])
            case .scene: (f.type.detail == 1 ? "air.instance_acceleration_structure" : "air.primitive_acceleration_structure", [.text("air.read")])
            case .functions: ("air.visible_function_table", [.text("air.read")])
            case .commands: ("air.command_buffer", [])
            case .pipeline: (f.type.detail == 0 ? "air.render_pipeline_state" : "air.compute_pipeline_state", [])
            }
            let info = about([.number(n), .text(what), .text("air.location_index"), .number(place), .number(1)] + more, type)
            parts += [.number(f.offset), .number(f.type.byteCount), .number(f.count == 1 ? 0 : f.count), .text(type), .text(""), .text("air.indirect_argument"), .node(info)]
            place += f.count
        }
        return parts
    }
}

extension AIR {
    static func access(_ t: ValueType) -> String { ["air.sample", "air.read", "air.write", "air.read_write"][Int(t.access.rawValue)] }
    /// What Metal calls a type.
    static func name(_ t: ValueType) -> String {
        let number = switch t.scalar {
        case .bool: "bool"; case .int8: "char"; case .uint8: "uchar"; case .int16: "short"; case .uint16: "ushort"; case .int32: "int"; case .uint32: "uint"; case .int64: "long"; case .uint64: "ulong"
        case .half: "half"; case .bfloat: "bfloat"; case .float: "float"
        }
        switch t.form {
        case .texture:
            let s = t.shape, form = ["1d", "2d", "cube", "3d"][Int(s.form.rawValue)]
            return (s.isDepth ? "depth" : "texture") + form + (s.hasSamples ? "_ms" : "") + (s.isLayered ? "_array" : "") + "<" + number + ", " + ["sample", "read", "write", "read_write"][Int(t.access.rawValue)] + ">"
        case .sampler: return "sampler"
        case .scene: return t.detail == 1 ? "acceleration_structure<instancing>" : "acceleration_structure<>"
        case .functions: return "visible_function_table"
        case .commands: return "command_buffer"
        case .pipeline: return t.detail == 0 ? "render_pipeline_state" : "compute_pipeline_state"
        default: return t.lanes == 1 ? number : number + "\(t.lanes)"
        }
    }
}
