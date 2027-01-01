// ShaderDialectPlugin/Fields.swift
// What a struct keeps in memory.

enum Fields {
    /// The names of all that a struct stores, in order.
    private static func names(_ source: String) throws(Mistake) -> [String] {
        let pieces = try Reader.pieces(source)
        guard pieces.contains(where: { $0.isWord("struct") }), let braces = pieces.firstIndex(where: { $0.isBraces }) else { throw Mistake(message: "@Storable belongs in front of a struct", place: 0) }
        let all = pieces[braces].inside
        var names: [String] = [], i = 0
        while i < all.count {
            let isShared = i > 0 && all[i - 1].isWord("static")
            guard all[i].isWord("var") || all[i].isWord("let") else { i += 1; continue }
            if all[i].isWord("let"), !isShared { throw Mistake(message: "what is read from memory has to be a `var`", place: all[i].first.place) }
            i += 1
            // Names with commas between them, up to the end of the line.
            var depth = 0, expectsName = true
            while i < all.count {
                let p = all[i]
                if expectsName { if !isShared { names.append(p.text) }; expectsName = false; i += 1; continue }
                if depth == 0, p.first.beginsLine && !p.isSign(",") && !all[i - 1].isSign(",") && !all[i - 1].isSign("=") && !all[i - 1].isSign(":") || p.isSign(";") { break }
                // What is worked out has braces behind its type, and isn't kept.
                if depth == 0, p.isBraces, !isShared { names.removeLast(); i += 1; break }
                if case .token(let t) = p, t.kind == .sign { depth += t.text.reduce(0) { $0 + ($1 == "<" ? 1 : $1 == ">" ? -1 : 0) } }
                if depth == 0, p.isSign(",") { expectsName = true }
                i += 1
            }
        }
        return names
    }
    static func storable(_ source: String, of type: String) throws(Mistake) -> String {
        let all = try names(source), isPublic = try Reader.pieces(source).prefix { !$0.isWord("struct") }.contains { $0.isWord("public") || $0.isWord("package") }, a = isPublic ? "public " : ""
        func place(_ n: String) -> String { "place + (MemoryLayout<Self>.offset(of: \\.\(n)) ?? 0)" }
        return """
        extension \(type): Storable {
            \(a)func store(into bytes: inout MutableRawSpan, at place: Int) {
        \(all.map { "        self.\($0).store(into: &bytes, at: \(place($0)))\n" }.joined())    }
            \(a)init(from bytes: RawSpan, at place: Int) {
        \(all.map { "        self.\($0) = .init(from: bytes, at: \(place($0)))\n" }.joined())    }
        }
        """
    }
}
