// ShaderDialectPlugin/Plugin.swift
// The program that the compiler asks about `@OnGPU`, `@Kernel`, `@Drawing` and `@Storable`. It runs on the machine that compiles, and is no part of an app.
//
// The compiler writes a request to its input, and it writes an answer to its output: eight bytes with the length, and then JSON. That is all there is to it, so nobody needs the
// whole of swift-syntax, which takes longer to compile than everything else together.

import Foundation

@main enum Plugin {
    static func main() throws {
        while let request = try receive() { try send(answer(to: request)) }
    }
    private static func receive() throws -> Request? {
        guard let head = try FileHandle.standardInput.read(upToCount: 8), head.count == 8 else { return nil }
        let count = head.enumerated().reduce(0) { $0 | Int($1.element) << (8 * $1.offset) }
        guard let body = try FileHandle.standardInput.read(upToCount: count), body.count == count else { return nil }
        return try JSONDecoder().decode(Request.self, from: body)
    }
    private static func send(_ a: Answer) throws {
        let body = try JSONEncoder().encode(a)
        try FileHandle.standardOutput.write(contentsOf: Data((0..<8).map { UInt8(truncatingIfNeeded: body.count >> (8 * $0)) }) + body)
    }

    private static func answer(to r: Request) -> Answer {
        if r.getCapability != nil { return Answer(getCapabilityResult: .init()) }
        guard let e = r.expandAttachedMacro else { return Answer(expandMacroResult: .init(diagnostics: [.init(message: "this belongs in front of a declaration", position: .init(fileName: "", offset: 0))])) }
        let all = e.declSyntax.source, place = e.declSyntax.location
        do throws(Mistake) { return Answer(expandMacroResult: .init(expandedSource: try text(of: e, all))) } catch {
            // It is the same mistake in each role, and one message is enough.
            return Answer(expandMacroResult: .init(diagnostics: e.macroRole == "extension" ? [] : [.init(message: error.message, position: .init(fileName: place.fileName, offset: place.offset + error.place))]))
        }
    }
    private static func text(of e: Request.Expansion, _ all: String) throws(Mistake) -> String {
        switch (e.macro.typeName, e.macroRole) {
        case ("Kernel", "member"): try Interface.kernel(all, attribute: e.attributeSyntax.source)
        case ("Drawing", "member"): try Interface.drawing(all)
        case ("Kernel", _): "extension \(e.extendedTypeSyntax?.source ?? ""): GPUShaderOfKernel {}"
        case ("Drawing", _): "extension \(e.extendedTypeSyntax?.source ?? ""): GPUShadersOfDrawing {}"
        case ("Storable", _): try Fields.storable(all, of: e.extendedTypeSyntax?.source ?? "")
        default: try Rewriter.body(of: all)
        }
    }

    /// What is needed of the requests of the compiler, see `PluginMessages.swift` of swift-syntax.
    struct Request: Decodable {
        struct Capability: Decodable {}
        struct Syntax: Decodable { struct Location: Decodable { var fileName: String, offset: Int }; var source: String, location: Location }
        struct Macro: Decodable { var typeName: String }
        struct Expansion: Decodable { var macro: Macro, macroRole: String, attributeSyntax: Syntax, declSyntax: Syntax, extendedTypeSyntax: Syntax? }
        var getCapability: Capability?, expandAttachedMacro: Expansion?
    }
    struct Answer: Encodable {
        struct Capability: Encodable { struct Version: Encodable { var protocolVersion = 7 }; var capability = Version() }
        struct Position: Encodable { var fileName: String, offset: Int }
        struct Range: Encodable {}
        struct Diagnostic: Encodable { var message: String, severity = "error", position: Position, highlights: [Range] = [], notes: [Range] = [], fixIts: [Range] = [] }
        struct Expansion: Encodable { var expandedSource: String?, diagnostics: [Diagnostic] = [] }
        var getCapabilityResult: Capability?, expandMacroResult: Expansion?
    }
}
