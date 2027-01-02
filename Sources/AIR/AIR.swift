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

    /// A library with these programs, as Metal reads it from a file. What a program needs besides itself is in there too: see `Program.split`.
    /// - Parameter bindsTextures: Whether textures and samplers are bound one by one, in the order of the arguments, instead of being found by their numbers. Simulators
    ///   can't do it in another way.
    public static func library(_ programs: [Program], for platform: Platform = .current, bindsTextures: Bool? = nil) -> [UInt8] {
        let isBound = bindsTextures ?? (platform == .iOSSimulator), programs = programs.flatMap { $0.split() }
        var entries: [UInt8] = [], code: [UInt8] = []
        for (i, p) in programs.enumerated() {
            let bitcode = bitcode(p, for: platform, isBound)
            var tags: [UInt8] = []
            func tag(_ name: String, _ bytes: [UInt8]) { tags.append(contentsOf: name.utf8); tags.append(bytes.count, size: 2); tags.append(contentsOf: bytes) }
            func numbers(_ xs: [Int], size: Int) -> [UInt8] { var b: [UInt8] = []; for x in xs { b.append(x, size: size) }; return b }
            tag("NAME", Array(p.name.utf8) + [0])
            let stage: UInt8 = switch p.stage { case .vertex: 0; case .fragment: 1; case .kernel: 2; case .function: 4; case .meeting: 6; case .mesh: 7; case .object: 8 }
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
        let signature = Signature(p, isBound: isBound), type = signature.type(of: p, isBound: isBound, &m), function = m.define(p.name, type: type)
        var lowering = Lowering(p, signature, isBound: isBound)
        let body = lowering.lower(into: &m)
        m.describe(p, signature, .value(m.pointer(to: type, .thread), function))

        let pair = m.array(of: u, 2)
        let flags: [(Int, String, Int)] = [(1, "wchar_size", 4), (7, "frame-pointer", 2), (7, "air.max_device_buffers", 31), (7, "air.max_constant_buffers", 31), (7, "air.max_threadgroup_buffers", 31), (7, "air.max_textures", 128), (7, "air.max_read_write_textures", 8), (7, "air.max_samplers", 16)]
        let sdk = m.node([.number(2), .text("SDK Version"), .value(pair, m.pair(of: pair, 27, 0))])
        m.name("llvm.module.flags", [sdk] + flags.map { m.node([.number($0.0), .text($0.1), .number($0.2)]) })
        m.name("air.compile_options", ["air.compile.denorms_disable", "air.compile.fast_math_disable", "air.compile.framebuffer_fetch_enable"].map { m.node([.text($0)]) })
        m.name("llvm.ident", [m.node([.text("swift-shaders")])])
        m.name("air.version", [m.node([.number(2), .number(9), .number(0)])])
        m.name("air.language_version", [m.node([.text("Metal"), .number(4), .number(0), .number(0)])])

        let written = m.written([body] + lowering.sizes, triple: platform.triple)
        var out: [UInt8] = []
        for x in [0x0B17_C0DE, 0, 20, written.count, 0xFFFF_FFFF] { out.append(x, size: 4) }
        out += written
        while out.count & 15 != 0 { out.append(0) }
        return out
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
