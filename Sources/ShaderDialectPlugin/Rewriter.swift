// ShaderDialectPlugin/Rewriter.swift
// Turns what Swift does into what the GPU does: `if` into `If`, `var` into `@Local var`, and so on. Everything else stays as it is, space and comments too.

struct Rewriter {
    /// What `return` is where one is: that of Swift, a mistake in a closure, something that changes how the whole body is written, or a call of `give` or `leave`.
    private enum Return { case plain, impossible, early, gives, leaves }
    /// What `break` leaves: a loop, a `switch` of Swift, or one of the GPU, which can't be left from inside.
    private enum Break { case loop, ofSwift, impossible }
    /// What is around a place.
    private struct Around { var returns = Return.plain, breaks = Break.loop, isClosure = false, isValue = false }

    /// The new body of a function, with its braces.
    static func body(of function: String) throws(Mistake) -> String {
        let all = try Reader.pieces(function)
        guard let braces = all.lastIndex(where: { $0.isBraces }) else { throw Mistake(message: "@OnGPU is for functions with a body", place: 0) }
        return "{" + (try Rewriter().body(all[braces].inside[...], result: result(all[..<braces]))) + "\n}"
    }
    /// The type behind the arrow, if there is one.
    private static func result(_ signature: ArraySlice<Piece>) -> String? {
        guard let arrow = signature.lastIndex(where: { $0.isSign("->") }) else { return nil }
        let end = signature[arrow...].firstIndex { $0.isWord("where") } ?? signature.endIndex, type = text(signature[(arrow + 1)..<end]).trimmed
        return type == "Void" || type == "()" ? nil : type
    }
    private func body(_ all: ArraySlice<Piece>, result: String?) throws(Mistake) -> String {
        // One `if` or `switch` and nothing else is what the function gives.
        if result != nil, let first = all.first, first.isWord("if") || first.isWord("switch"), !all.contains(where: { $0.contains("return") }) {
            var i = all.startIndex, around = Around()
            around.isValue = true
            let value = first.isWord("if") ? try choice(all, &i, around, isValue: true) : try cases(all, &i, around, isValue: true)
            if let value, i == all.endIndex { return first.first.space + value }
        }
        do throws(Mistake) { return try statements(all, Around()) } catch { guard error.isEarly else { throw error } }
        if let result { return " return Function { (give: Give<\(result)>) in" + (try statements(all, Around(returns: .gives))) + "\n}" }
        return " Scope { leave in" + (try statements(all, Around(returns: .leaves))) + "\n}"
    }

    // MARK: Statements

    private func statements(_ all: ArraySlice<Piece>, _ around: Around) throws(Mistake) -> String {
        var out = "", i = all.startIndex
        while i < all.endIndex {
            if all[i].isSign(";") { out += Self.text(all[i]); i += 1; continue }
            let space = all[i].first.space, here = all[i].first.place
            func block(_ k: Int) throws(Mistake) -> String { Self.open(all[k]) + (try statements(all[k].inside[...], around)) + Self.close(all[k]) }
            switch all[i].isKeyword && !isName(all, i) ? all[i].text : "" {
            case "if":
                out += space + (try choice(all, &i, around, isValue: around.isValue && i == all.startIndex))
            case "guard":
                let braces = try braces(all, after: i), condition = all[(i + 1)..<braces]
                guard let word = condition.last, word.isWord("else") else { throw Mistake(message: "`else` is missing", place: here) }
                // What it finds is there for all that comes then, so this has to stay one of Swift.
                if isOfSwift(condition) { out += space + "guard" + Self.text(condition) + (try block(braces)) }
                else { out += space + "If(!(" + (try conditions(condition.dropLast(), around)) + "))" + (try branch(all[braces], around)) }
                i = braces + 1
            case "while":
                let braces = try braces(all, after: i)
                out += space + "While(" + (try conditions(all[(i + 1)..<braces], around)) + ")" + (try branch(all[braces], around, isLoop: true))
                i = braces + 1
            case "repeat":
                guard i + 2 < all.endIndex, all[i + 1].isBraces, all[i + 2].isWord("while") else { throw Mistake(message: "`while` is missing", place: here) }
                let end = self.end(all, i + 3)
                out += space + "Repeat(" + (try branch(all[i + 1], around, isLoop: true)).trimmed + ", while: " + (try expression(all[(i + 3)..<end], around)).trimmed + ")"
                i = end
            case "for":
                let braces = try braces(all, after: i), range = all[(i + 1)..<braces], condition = range.firstIndex { $0.isWord("where") }
                guard let word = range.firstIndex(where: { $0.isWord("in") }), !range.contains(where: { $0.isWord("case") }) else { throw Mistake(message: "the GPU only knows `for x in all`", place: here) }
                let inside = try statements(all[braces].inside[...], within(around, isLoop: true)) + Self.end, end = Self.close(all[braces])
                out += space + "For(" + (try expression(range[(word + 1)..<(condition ?? range.endIndex)], around)).trimmed + ") { \(Self.text(range[..<word]).trimmed) in"
                if let condition { out += " If(" + (try expression(range[(condition + 1)...], around)).trimmed + ") {" + inside + "}" + end } else { out += inside + end }
                i = braces + 1
            case "break" where around.breaks == .ofSwift, "fallthrough" where around.breaks == .ofSwift:
                out += space + all[i].text
                i += 1
            case "break" where around.breaks == .impossible && !isLabelled(all, i):
                throw Mistake(message: "a `switch` of the GPU can't be left from inside: turn the condition around", place: here)
            case "fallthrough": throw Mistake(message: "the GPU has no `fallthrough`: put both numbers into one `case`", place: here)
            case "break", "continue":
                if isLabelled(all, i) { throw Mistake(message: "only the innermost loop can be left like this. Use `Scope { leave in … }` for others", place: here) }
                out += space + (all[i].text == "break" ? "Break()" : "Continue()")
                i += 1
            case "return":
                let end = self.end(all, i + 1), value = try expression(all[(i + 1)..<end], around)
                switch around.returns {
                case .plain: out += space + "return" + value
                case .gives: out += space + "give(" + value.trimmed + ")"
                case .leaves: out += space + "leave()"
                case .early: throw Mistake(message: "", place: here, isEarly: true)
                case .impossible: throw Mistake(message: "a closure can't be left from inside of a branch or a loop: make it a function inside of this one", place: here)
                }
                i = end
            case "var", "let":
                let end = self.end(all, i + 1)
                out += space + (try variables(all[(i + 1)..<end], all[i].text, around))
                i = end
            case "func":
                let braces = try braces(all, after: i)
                out += Self.text(all[i..<braces]) + Self.open(all[braces]) + (try body(all[braces].inside[...], result: Self.result(all[i..<braces]))) + Self.close(all[braces])
                i = braces + 1
            case "switch":
                if let choice = try cases(all, &i, around, isValue: around.isValue && i == all.startIndex) { out += space + choice; continue }
                let braces = try braces(all, after: i)
                var inner = around
                inner.breaks = .ofSwift
                out += space + "switch" + (try expression(all[(i + 1)..<braces], around)) + Self.open(all[braces]) + (try statements(all[braces].inside[...], inner)) + Self.close(all[braces])
                i = braces + 1
            case "case", "default":
                // What is asked for stays as it is.
                let end = all[i...].firstIndex { $0.isSign(":") } ?? i
                out += Self.text(all[i...end])
                i = end + 1
            case "do", "defer", "catch", "else":
                out += space + all[i].text
                i += 1
                if i < all.endIndex, all[i].isBraces { out += try block(i); i += 1 }
            default:
                let end = self.end(all, i + 1)
                out += try expression(all[i..<end], around)
                i = max(end, i + 1)
            }
        }
        return out
    }

    /// `if`, with all that hangs on it. It can also give a value.
    private func choice(_ all: ArraySlice<Piece>, _ i: inout Int, _ around: Around, isValue: Bool) throws(Mistake) -> String {
        let braces = try braces(all, after: i), condition = all[(i + 1)..<braces], isOfSwift = isOfSwift(condition)
        func block(_ p: Piece) throws(Mistake) -> String { isOfSwift ? Self.open(p) + (try statements(p.inside[...], around)) + Self.close(p) : try branch(p, around, isValue: isValue) }
        var out = (isOfSwift ? "if" + Self.text(condition) : "If(" + (try conditions(condition, around)) + ")") + (try block(all[braces]))
        i = braces + 1
        guard i < all.endIndex, all[i].isWord("else") else { return out }
        out += all[i].first.space + (isOfSwift ? "else" : "else:")
        i += 1
        guard i < all.endIndex, all[i].isBraces || all[i].isWord("if") else { throw Mistake(message: "`{` is missing", place: all[i - 1].first.place) }
        if all[i].isBraces { out += try block(all[i]); i += 1; return out }
        let next = all[i].first.space + (try choice(all, &i, around, isValue: isValue))
        return out + (isOfSwift ? next : " {" + next + (isValue ? "" : Self.end) + " }")
    }
    /// A `switch` that asks for numbers, which may be one of the GPU. It becomes one `If` after the other, which the compiler puts together again. Gives nothing if it is one of Swift.
    private func cases(_ all: ArraySlice<Piece>, _ i: inout Int, _ around: Around, isValue: Bool) throws(Mistake) -> String? {
        let braces = try braces(all, after: i), inside = all[braces].inside[...], subject = all[(i + 1)..<braces]
        let starts = inside.indices.filter { inside[$0].isKeyword && (inside[$0].isWord("case") || inside[$0].isWord("default")) && !isName(inside, $0) }
        var parts: [(answers: [String], body: ArraySlice<Piece>)] = []
        for (n, s) in starts.enumerated() {
            let colon = inside[s...].firstIndex { $0.isSign(":") } ?? s, answers = inside[(s + 1)..<colon]
            guard !isOfSwift(answers), !answers.contains(where: { p in ["is", "as", "where", "_"].contains { p.isWord($0) } }) else { return nil }
            let each = answers.split { $0.isSign(",") }
            guard each.allSatisfy({ !$0[$0.startIndex].isSign(".") && !$0[$0.startIndex].text.hasPrefix("\"") }) else { return nil }
            parts.append((try each.map { a throws(Mistake) in try expression(a, around).trimmed }, inside[(colon + 1)..<(n + 1 < starts.count ? starts[n + 1] : inside.endIndex)]))
        }
        guard parts.count > 1, parts[parts.count - 1].answers.isEmpty else { return nil }
        var inner = within(around)
        inner.breaks = .impossible; inner.isValue = isValue
        let what = (try expression(subject, around)).trimmed, isSimple = subject.allSatisfy { $0.isKeyword || $0.isSign(".") }, name = isSimple ? what : "__what"
        var out = "", closing = ""
        for p in parts {
            // A `break` at the end says only that there is nothing more.
            let body = p.body.last?.isWord("break") == true ? p.body.dropLast() : p.body, text = body.isEmpty ? " return" : (try statements(body, inner)) + (isValue ? "" : Self.end)
            if p.answers.isEmpty { out += text } else {
                out += " If(" + p.answers.map { "Is(\(name), \($0))" }.joined(separator: " || ") + ") {" + text + " } else: {"
                closing += (isValue || closing.isEmpty ? "" : Self.end) + " }"
            }
        }
        out += closing + Self.close(all[braces]).dropLast()
        i = braces + 1
        if isSimple { return out.trimmed }
        return isValue ? "({ let __what = \(what); return\(out) })()" : "do { let __what = \(what);\(out) }"
    }
    private func branch(_ p: Piece, _ around: Around, isValue: Bool = false, isLoop: Bool = false) throws(Mistake) -> String {
        var inner = within(around, isLoop: isLoop)
        inner.isValue = isValue
        return Self.open(p) + (try statements(p.inside[...], inner)) + (isValue ? "" : Self.end) + Self.close(p)
    }
    /// Makes a closure one of several statements. Swift looks at those one by one, and at one that is a single expression together with everything around it, which can take forever.
    private static let end = "; return"
    /// What is around something in a block that the GPU may leave out.
    private func within(_ around: Around, isLoop: Bool = false) -> Around {
        var a = around
        a.isValue = false
        if isLoop { a.breaks = .loop } else if a.breaks == .ofSwift { a.breaks = .impossible }
        if case .plain = a.returns { a.returns = a.isClosure ? .impossible : .early }
        return a
    }
    private func braces(_ all: ArraySlice<Piece>, after i: Int) throws(Mistake) -> Int {
        guard let braces = all[i...].firstIndex(where: { $0.isBraces }) else { throw Mistake(message: "`{` is missing", place: all[i].first.place) }
        return braces
    }
    /// Whether it also gives a name to something, or asks for what only Swift knows.
    private func isOfSwift(_ condition: ArraySlice<Piece>) -> Bool { condition.contains { p in ["let", "var", "case", "#available", "#unavailable"].contains { p.isWord($0) } } }
    /// Several conditions all have to be so.
    private func conditions(_ c: ArraySlice<Piece>, _ around: Around) throws(Mistake) -> String {
        var out: [String] = []
        for p in c.split(whereSeparator: { $0.isSign(",") }) { out.append((try expression(p, around)).trimmed) }
        return out.count == 1 ? out[0] : out.map { "(" + $0 + ")" }.joined(separator: " && ")
    }

    /// What is behind `var` or `let`: names, types and values.
    private func variables(_ all: ArraySlice<Piece>, _ word: String, _ around: Around) throws(Mistake) -> String {
        let parts = all.split { $0.isSign(",") }
        var out: [String] = []
        for p in parts {
            let colon = p.firstIndex { $0.isSign(":") }, value = p.firstIndex { $0.isSign("=") }
            // One without a value gets one, as others expect it to be there.
            if let colon, value == nil, !isHost(p, colon) { out.append("@Local var" + Self.text(p[..<colon]) + " = " + Self.text(p[(colon + 1)...]).trimmed + "()"); continue }
            let isHost = word == "let" || colon.map { isHost(p, $0) } ?? value.map { isHost(p, $0) } ?? true
            if !isHost, p.first?.isKeyword == false { throw Mistake(message: "variables of the GPU have one name each", place: p.first?.first.place ?? 0) }
            out.append((isHost ? word : "@Local var") + (try expression(p, around)))
        }
        return out.joined(separator: ";")
    }
    /// Whether the type or the value behind a sign is one of Swift: an array, a tuple, or something with a capital letter.
    private func isHost(_ p: ArraySlice<Piece>, _ sign: Int) -> Bool {
        guard sign + 1 < p.endIndex, let c = p[sign + 1].text.utf8.first else { return true }
        return c == 0x5B || (c == 0x28 && p[sign].isSign(":")) || (c >= 0x41 && c <= 0x5A && !(p[sign].isSign("=") && p.contains { $0.isSign(".") }))
    }

    // MARK: Expressions

    private func expression(_ all: ArraySlice<Piece>, _ around: Around) throws(Mistake) -> String {
        func isBetween(_ p: Piece) -> Bool {
            p.isWord("return") || p.isWord("in") || [",", ";", "=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>=", "&+=", "&-=", "&*="].contains { p.isSign($0) }
        }
        var out = "", i = all.startIndex
        while i < all.endIndex {
            if isBetween(all[i]) { out += Self.text(all[i]); i += 1; continue }
            // The name of an argument.
            if all[i].isKeyword, i + 1 < all.endIndex, all[i + 1].isSign(":") { out += Self.text(all[i...(i + 1)]); i += 2; continue }
            let end = all[i...].firstIndex(where: isBetween) ?? all.endIndex
            out += try part(all[i..<end], around)
            i = end
        }
        return out
    }
    /// A part without anything that separates: `a ? b : c` becomes `select(a, b, c)`.
    private func part(_ all: ArraySlice<Piece>, _ around: Around) throws(Mistake) -> String {
        func isQuestion(_ p: Piece) -> Bool { p.isSign("?") && !p.first.space.isEmpty }
        if let question = all.firstIndex(where: isQuestion) {
            var depth = 0
            let colon = all[(question + 1)...].firstIndex { p in
                if isQuestion(p) { depth += 1 } else if p.isSign(":") { depth -= 1 }
                return depth < 0
            }
            guard let colon else { throw Mistake(message: "`:` is missing", place: all[question].first.place) }
            let parts = (try part(all[..<question], around), try part(all[(question + 1)..<colon], around), try part(all[(colon + 1)...], around))
            return (all.first?.first.space ?? "") + "select(\(parts.0.trimmed), \(parts.1.trimmed), \(parts.2.trimmed))"
        }
        var out = "", i = all.startIndex
        while i < all.endIndex {
            if all[i].isWord("if"), !isName(all, i) { out += all[i].first.space + (try choice(all, &i, around, isValue: true)); continue }
            if all[i].isWord("switch"), !isName(all, i) {
                let space = all[i].first.space
                if let choice = try cases(all, &i, around, isValue: true) { out += space + choice; continue }
            }
            if case .group(let open, let inside, let close) = all[i] {
                out += open.space + open.text + (try all[i].isBraces ? closure(inside[...]) : expression(inside[...], around)) + close.space + close.text
            } else { out += Self.text(all[i]) }
            i += 1
        }
        return out
    }
    private func closure(_ all: ArraySlice<Piece>) throws(Mistake) -> String {
        // The names of what it gets stay as they are.
        let word = all.prefix { !$0.isWord("for") }.firstIndex { $0.isWord("in") }, start = word.map { $0 + 1 } ?? all.startIndex
        return Self.text(all[..<start]) + (try statements(all[start...], Around(isClosure: true)))
    }

    // MARK: Where things end

    private func isLabelled(_ all: ArraySlice<Piece>, _ i: Int) -> Bool { i + 1 < all.endIndex && all[i + 1].isKeyword && !all[i + 1].first.beginsLine }

    /// Whether the word there is a name, as in `f(for: x)` or `.in`.
    private func isName(_ all: ArraySlice<Piece>, _ i: Int) -> Bool {
        (i > all.startIndex && all[i - 1].isSign(".")) || (i + 1 < all.endIndex && all[i + 1].isSign(":") && !all[i].isWord("default"))
    }
    /// Where a statement ends. It goes on in the next line if that begins with a sign, or if something has to come behind the last one.
    private func end(_ all: ArraySlice<Piece>, _ from: Int) -> Int {
        var i = from
        while i < all.endIndex {
            let t = all[i].first
            if all[i].isSign(";") { return i }
            if t.beginsLine {
                let isBinary = i + 1 < all.endIndex && !all[i + 1].first.space.isEmpty
                let goesOn = t.kind == .sign && !["{", "(", "["].contains(t.text) && (isBinary || !["!", "-", "~", "&"].contains(t.text))
                let isOpen = i > all.startIndex && all[i - 1].isOpen
                if !goesOn && !isOpen { return i }
            }
            i += 1
        }
        return i
    }

    // MARK: Text

    static func text(_ all: ArraySlice<Piece>) -> String { all.map(text).joined() }
    private static func text(_ p: Piece) -> String {
        switch p { case .token(let t): t.space + t.text; case .group(let open, let inside, let close): open.space + open.text + text(inside[...]) + close.space + close.text }
    }
    private static func open(_ p: Piece) -> String { if case .group(let t, _, _) = p { (t.space.isEmpty ? " " : t.space) + t.text } else { "" } }
    private static func close(_ p: Piece) -> String { if case .group(_, _, let t) = p { t.space + t.text } else { "" } }
}

private extension Piece {
    /// Whether it is a word, which may mean something.
    var isKeyword: Bool { if case .token(let t) = self { t.kind == .word } else { false } }
    /// Whether something has to come behind it.
    var isOpen: Bool { if case .token(let t) = self { t.kind == .sign && !["!", "?", ";"].contains(t.text) } else { false } }
}
extension String {
    var trimmed: String {
        let isSpace: (UInt8) -> Bool = { $0 == 0x20 || ($0 >= 0x09 && $0 <= 0x0D) }, all = Array(utf8)
        guard let a = all.firstIndex(where: { !isSpace($0) }), let b = all.lastIndex(where: { !isSpace($0) }) else { return "" }
        return String(decoding: all[a...b], as: UTF8.self)
    }
}
