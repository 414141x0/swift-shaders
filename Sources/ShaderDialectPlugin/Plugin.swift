// ShaderDialectPlugin/Plugin.swift
// The program that the compiler asks about `@OnGPU`. It runs on the machine that compiles, and is no part of an app.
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
        guard let function = r.expandAttachedMacro?.declSyntax else { return Answer(expandMacroResult: .init(diagnostics: [.init(message: "@OnGPU belongs in front of a function", position: .init(fileName: "", offset: 0))])) }
        do throws(Mistake) { return Answer(expandMacroResult: .init(expandedSource: try Rewriter.body(of: function.source))) } catch {
            return Answer(expandMacroResult: .init(diagnostics: [.init(message: error.message, position: .init(fileName: function.location.fileName, offset: function.location.offset + error.place))]))
        }
    }

    /// What is needed of the requests of the compiler, see `PluginMessages.swift` of swift-syntax.
    struct Request: Decodable {
        struct Capability: Decodable {}
        struct Syntax: Decodable { struct Location: Decodable { var fileName: String, offset: Int }; var source: String, location: Location }
        struct Expansion: Decodable { var declSyntax: Syntax }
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
