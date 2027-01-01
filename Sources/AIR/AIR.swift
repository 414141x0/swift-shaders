// AIR/AIR.swift
// Apple's intermediate form: what `makeLibrary(data:)` takes. The driver makes machine code of it, whatever the chip.

import ShaderIR

public enum AIR {
    /// What a library is for. Each system wants its own name in it.
    public enum Platform: Sendable {
        case macOS, iOS, iOSSimulator, tvOS, visionOS
        #if os(iOS)
        #if targetEnvironment(simulator)
        public static var current: Platform { .iOSSimulator }
        #else
        public static var current: Platform { .iOS }
        #endif
        #elseif os(tvOS)
        public static var current: Platform { .tvOS }
        #elseif os(visionOS)
        public static var current: Platform { .visionOS }
        #else
        public static var current: Platform { .macOS }
        #endif
        var triple: String {
            "air64_v29-apple-" + (self == .macOS ? "macosx27.0.0" : self == .tvOS ? "tvos27.0.0" : self == .visionOS ? "xros27.0.0" : self == .iOS ? "ios27.0.0" : "ios27.0.0-simulator")
        }
    }
    static let layout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"

    /// A library with these programs, as Metal reads it from a file.
    /// - Parameter bindsTextures: Whether textures and samplers are bound one by one, in the order of the arguments, instead of being found by their numbers. Simulators
    ///   can't do it in another way.
    public static func library(_ programs: [Program], for platform: Platform = .current, bindsTextures: Bool? = nil) -> [UInt8] {
        let isBound = bindsTextures ?? (platform == .iOSSimulator)
        var entries: [UInt8] = [], code: [UInt8] = []
        for (i, p) in programs.enumerated() {
            let bitcode = bitcode(p, for: platform, isBound)
            var tags: [UInt8] = []
            func tag(_ name: String, _ bytes: [UInt8]) { tags.append(contentsOf: name.utf8); tags.append(bytes.count, size: 2); tags.append(contentsOf: bytes) }
            func numbers(_ xs: [Int], size: Int) -> [UInt8] { var b: [UInt8] = []; for x in xs { b.append(x, size: size) }; return b }
            tag("NAME", Array(p.name.utf8) + [0])
            let stage: UInt8 = switch p.stage { case .vertex: 0; case .fragment: 1; case .kernel: 2; case .mesh: 7; case .object: 8 }
            tag("TYPE", [stage])
            tag("HASH", fingerprint(bitcode))
            // Where its parts are in the three sections behind this list. The first two have eight bytes for each program.
            tag("OFFT", numbers([i * 8, i * 8, code.count], size: 8))
            tag("VERS", numbers([2, 9, 4, 0], size: 2))
            tag("MDSZ", numbers([bitcode.count], size: 8))
            tags.append(contentsOf: "ENDT".utf8)
            entries.append(tags.count + 4, size: 4)
            entries.append(contentsOf: tags)
            code.append(contentsOf: bitcode)
        }
        var out: [UInt8] = Array("MTLB".utf8)
        let (kind, system): (UInt8, UInt8) = switch platform { case .macOS: (0x80, 0x81); case .iOS: (0, 0x82); case .iOSSimulator: (0, 0x87); case .tvOS: (0, 0x83); case .visionOS: (0, 0x8B) }
        out += [1, kind, 2, 0, 9, 0, 0, system, 27, 0, 0, 0]
        // Behind the list the header may go on; here it only says which library it is.
        let header = Array("UUID".utf8) + [16, 0] + fingerprint(code).prefix(16) + Array("ENDT".utf8)
        let list = 88, info = list + 4 + entries.count + header.count, more = info + 8 * programs.count, start = more + 8 * programs.count
        for x in [start + code.count, list, entries.count, info, more - info, more, start - more, start, code.count] { out.append(x, size: 8) }
        out.append(programs.count, size: 4)
        out += entries + header
        for _ in 0..<2 * programs.count { out.append(8, size: 4); out.append(contentsOf: "ENDT".utf8) }
        return out + code
    }

    /// One program as a module of LLVM, in the wrapper that Apple's tools put around it.
    static func bitcode(_ p: Program, for platform: Platform, _ isBound: Bool) -> [UInt8] {
        var m = Module()
        let u = m.type(.uint)
        // The parameters: what the GPU gives, then the struct of all arguments.
        var parameters = p.inputs.map { m.type($0.1) }
        if !p.fields.isEmpty {
            var fields = p.fields.map { f in let t = m.type(isBound && f.isHandle ? ValueType(.uint64) : f.type); return f.count == 1 ? t : m.array(of: t, f.count) }
            if p.bufferCount > 0 { fields.append(p.bufferCount == 1 ? u : m.array(of: u, p.bufferCount)) }
            if p.reports { fields.append(m.type(.pointer(to: .uint, in: .device))) }
            let all = m.structure(fields, packed: false)
            parameters.append(m.pointer(to: all, .constant))
            if isBound { for f in p.fields where f.isHandle { let t = m.type(f.type); parameters.append(f.count == 1 ? t : m.copied(m.array(of: t, f.count), parameter: parameters.count)) } }
        }
        if p.stage == .mesh || p.stage == .object {
            parameters.append(p.stage == .mesh ? m.meshHandle() : m.gridHandle())
            if p.payloadBytes > 0 { parameters.append(m.pointer(to: m.structure([m.array(of: m.type(ValueType(.uint32, 4)), (p.payloadBytes + 15) / 16)], packed: false), .payload)) }
        }
        let type = m.function(Lowering.resultType(p, &m), parameters), function = m.define(p.name, type: type)
        var lowering = Lowering(p, isBound: isBound)
        let body = lowering.lower(into: &m)
        describe(p, .value(m.pointer(to: type, .thread), function), isBound, &m)

        let pair = m.array(of: u, 2)
        let flags: [(Int, String, Int)] = [(1, "wchar_size", 4), (7, "frame-pointer", 2), (7, "air.max_device_buffers", 31), (7, "air.max_constant_buffers", 31), (7, "air.max_threadgroup_buffers", 31), (7, "air.max_textures", 128), (7, "air.max_read_write_textures", 8), (7, "air.max_samplers", 16)]
        let sdk = m.node([.number(2), .text("SDK Version"), .value(pair, m.pair(of: pair, 27, 0))])
        m.name("llvm.module.flags", [sdk] + flags.map { m.node([.number($0.0), .text($0.1), .number($0.2)]) })
        m.name("air.compile_options", ["air.compile.denorms_disable", p.isPrecise ? "air.compile.fast_math_disable" : "air.compile.fast_math_enable", "air.compile.framebuffer_fetch_enable"].map { m.node([.text($0)]) })
        m.name("llvm.ident", [m.node([.text("swift-shaders")])])
        m.name("air.version", [m.node([.number(2), .number(9), .number(0)])])
        m.name("air.language_version", [m.node([.text("Metal"), .number(4), .number(0), .number(0)])])

        let written = m.written([body], triple: platform.triple)
        var out: [UInt8] = []
        for x in [0x0B17_C0DE, 0, 20, written.count, 0xFFFF_FFFF] { out.append(x, size: 4) }
        out += written
        while out.count & 15 != 0 { out.append(0) }
        return out
    }

    /// Says what the parameters and results of a program are.
    static func describe(_ p: Program, _ function: Part, _ isBound: Bool, _ m: inout Module) {
        let results = p.outputs.map { output, type -> Int in
            let rest: [Part] = [.text("air.arg_type_name"), .text(name(type)), .text("air.arg_name"), .text("")]
            switch output {
            case .position: return m.node([.text("air.position")] + rest)
            case .pointSize: return m.node([.text("air.point_size")] + rest)
            case .varying(let n): return m.node([.text("air.vertex_output"), .text("user(v\(n))")] + rest)
            case .target(let n): return m.node([.text("air.render_target"), .number(n), .number(0)] + rest)
            case .depth: return m.node([.text("air.depth"), .text("air.depth_qualifier"), .text("air.any")] + rest)
            }
        }
        var inputs: [Int] = []
        for (i, (input, type)) in p.inputs.enumerated() {
            let what: [String] = switch input {
            case .threadPosition: ["thread_position_in_grid"]
            case .groupPosition: ["threadgroup_position_in_grid"]
            case .positionInGroup: ["thread_position_in_threadgroup"]
            case .indexInGroup: ["thread_index_in_threadgroup"]
            case .gridSize: ["threads_per_grid"]
            case .groupSize: ["threads_per_threadgroup"]
            case .simdLane: ["thread_index_in_simdgroup"]
            case .simdIndex: ["simdgroup_index_in_threadgroup"]
            case .simdWidth: ["threads_per_simdgroup"]
            case .vertex: ["vertex_id"]
            case .instance: ["instance_id"]
            case .position: ["position", "center", "no_perspective"]
            case .frontFacing: ["front_facing"]
            case .pointCoordinate: ["point_coord"]
            case .sampleIndex: ["sample_id"]
            case .varying(let n, let blend): ["fragment_input", "user(v\(n))"] + (blend == .flat ? ["flat"] : blend == .smooth ? ["center", "perspective"] : ["center", "no_perspective"])
            case .ofTriangle(let n): ["fragment_input", "user(p\(n))", "flat"]
            case .target: ["render_target"]
            }
            var parts: [Part] = [.number(i)] + what.map { .text($0.utf8.last == 0x29 ? $0 : "air." + $0) }
            if case .target(let n) = input { parts.append(.number(n)) }
            inputs.append(m.node(parts + [.text("air.arg_type_name"), .text(name(type)), .text("air.arg_name"), .text("")]))
        }
        if !p.fields.isEmpty {
            // The struct, field by field; behind it how much is in each buffer.
            var parts: [Part] = [], place = 0
            func field(_ f: Field) {
                let what: [Part] = switch f.kind {
                case .reads, .writes: [.text("air.buffer")]
                case .texture: [.text("air.texture")]
                case .sampler: [.text("air.sampler")]
                case .value: [.text("air.indirect_constant")]
                }
                var info = [.number(parts.count / 7)] + what + [.text("air.location_index"), .number(place), .number(1)]
                let type = name(f.type)
                switch f.kind {
                case .reads, .writes: info += [.text(f.kind == .reads ? "air.read" : "air.read_write"), .text("air.address_space"), .number(1), .text("air.arg_type_size"), .number(f.stride), .text("air.arg_type_align_size"), .number(f.type.pointee.byteCount)]
                case .texture: info.append(.text(access(f.type)))
                default: break
                }
                info += [.text("air.arg_type_name"), .text(type), .text("air.arg_name"), .text("")]
                parts += [.number(f.offset), .number(f.type.byteCount), .number(f.count == 1 ? 0 : f.count), .text(type), .text(""), .text("air.indirect_argument"), .node(m.node(info))]
                place += f.count
            }
            for f in p.fields { field(isBound && f.isHandle ? Field(kind: .value, type: ValueType(.uint64), offset: f.offset, count: f.count) : f) }
            if p.bufferCount > 0 { field(Field(kind: .value, type: .uint, offset: p.countsOffset, count: p.bufferCount)) }
            if p.reports { field(Field(kind: .writes, type: .pointer(to: .uint, in: .device), offset: p.reportOffset, stride: 4)) }
            let size = p.hostBytes
            inputs.append(m.node([.number(p.inputs.count), .text("air.indirect_buffer"), .text("air.buffer_size"), .number(size), .text("air.location_index"), .number(0), .number(1), .text("air.read"), .text("air.address_space"), .number(2), .text("air.struct_type_info"), .node(m.node(parts)), .text("air.arg_type_size"), .number(size), .text("air.arg_type_align_size"), .number(16), .text("air.arg_type_name"), .text("Arguments"), .text("air.arg_name"), .text("arguments")]))
            var textures = 0, samplers = 0
            if isBound {
                for f in p.fields where f.isHandle {
                    let isTexture = f.kind == .texture
                    let what: [Part] = [.number(inputs.count), .text(isTexture ? "air.texture" : "air.sampler"), .text("air.location_index"), .number(isTexture ? textures : samplers), .number(f.count)]
                    inputs.append(m.node(what + (isTexture ? [.text(access(f.type))] : []) + [.text("air.arg_type_name"), .text(f.count == 1 ? name(f.type) : "array<\(name(f.type)), \(f.count)>"), .text("air.arg_name"), .text("")]))
                    if isTexture { textures += f.count } else { samplers += f.count }
                }
            }
        }
        if p.stage == .mesh || p.stage == .object {
            if let mesh = p.mesh {
                func data(_ all: [ValueType], _ what: String, _ letter: String) -> [Part] {
                    all.enumerated().map { i, t in .node(m.node([.text(what), .number(i), .text("user(\(letter)\(i))"), .text("air.arg_type_name"), .text(name(t)), .text("air.arg_name"), .text("")])) }
                }
                let place = m.node([.text("air.position"), .text("air.arg_type_name"), .text("float4"), .text("air.arg_name"), .text("")])
                let corner = m.node([.node(place)] + data(mesh.cornerData, "air.mesh_vertex_data", "v")), triangle = m.node(data(mesh.triangleData, "air.mesh_primitive_data", "p"))
                let info = m.node([.text("air.mesh_type_info"), .node(corner), .node(triangle), .number(mesh.corners), .number(mesh.triangles), .text("air.triangle")])
                inputs.append(m.node([.number(inputs.count), .text("air.mesh"), .node(info), .text("air.arg_type_name"), .text("mesh<Corner, \(mesh.triangleData.isEmpty ? "void" : "Triangle"), \(mesh.corners), \(mesh.triangles), triangle>"), .text("air.arg_name"), .text("mesh")]))
            } else { inputs.append(m.node([.number(inputs.count), .text("air.mesh_grid_properties"), .text("air.arg_type_name"), .text("mesh_grid_properties"), .text("air.arg_name"), .text("grid")])) }
            if p.payloadBytes > 0 {
                let n = (p.payloadBytes + 15) / 16, info = m.node([.number(0), .number(16), .number(n), .text("uint4"), .text("all")])
                inputs.append(m.node([.number(inputs.count), .text("air.payload"), .text("air.struct_type_info"), .node(info), .text("air.arg_type_size"), .number(n * 16), .text("air.arg_type_align_size"), .number(16), .text("air.arg_type_name"), .text("Payload"), .text("air.arg_name"), .text("payload")]))
            }
        }
        let list = switch p.stage { case .kernel: "air.kernel"; case .vertex: "air.vertex"; case .fragment: "air.fragment"; case .object: "air.object"; case .mesh: "air.mesh" }
        m.name(list, [m.node([function, .node(m.node(results.map { .node($0) })), .node(m.node(inputs.map { .node($0) }))])])
    }

    static func access(_ t: ValueType) -> String { ["air.sample", "air.read", "air.write", "air.read_write"][Int(t.access.rawValue)] }
    /// What Metal calls a type.
    static func name(_ t: ValueType) -> String {
        let number = switch t.scalar { case .bool: "bool"; case .int8: "char"; case .uint8: "uchar"; case .int16: "short"; case .uint16: "ushort"; case .int32: "int"; case .uint32: "uint"; case .int64: "long"; case .uint64: "ulong"; case .half: "half"; case .float: "float" }
        switch t.form {
        case .texture:
            let shape = switch t.shape { case .flat: "texture2d"; case .layers: "texture2d_array"; case .cube: "texturecube"; case .volume: "texture3d"; case .depth: "depth2d" }
            return shape + "<" + number + ", " + ["sample", "read", "write", "read_write"][Int(t.access.rawValue)] + ">"
        case .sampler: return "sampler"
        default: return t.lanes == 1 ? number : number + "\(t.lanes)"
        }
    }

    /// 32 bytes that are another for another program: the driver remembers what it compiled by them.
    static func fingerprint(_ bytes: [UInt8]) -> [UInt8] {
        var h: SIMD4<UInt64> = [0x9E37_79B9_7F4A_7C15, 0xBF58_476D_1CE4_E5B9, 0x94D0_49BB_1331_11EB, UInt64(bytes.count)], i = 0
        while i < bytes.count {
            var w: UInt64 = 0
            for k in 0..<min(8, bytes.count - i) { w |= UInt64(bytes[i + k]) << (8 * UInt64(k)) }
            i += 8
            let (high, low) = (h[0] ^ w).multipliedFullWidth(by: 0xD6E8_FEB8_6659_FD93)
            let (up, down) = (h[1] &+ w).multipliedFullWidth(by: 0xA076_1D64_78BD_642F)
            h = [h[1] ^ high, h[2] &+ low, h[3] ^ up, h[0] &+ (down ^ w)]
        }
        var out: [UInt8] = []
        for _ in 0..<4 { for k in 0..<4 { let (a, b) = (h[k] ^ h[(k + 1) & 3]).multipliedFullWidth(by: 0xE703_7ED1_A0B4_28DB); h[k] = a ^ b &+ h[(k + 2) & 3] } }
        for k in 0..<4 { out.append(Int(truncatingIfNeeded: h[k]), size: 8) }
        return out
    }
}

extension [UInt8] {
    /// A number, the lowest byte first.
    mutating func append(_ x: Int, size: Int) { for k in 0..<size { append(UInt8(truncatingIfNeeded: x >> (8 * k))) } }
}
