// ShaderDialectPlugin/Tokens.swift
// The words of a piece of Swift, and what is in which brackets.

/// A word, a number, a text or a sign, with the space and the comments before it.
struct Token {
    enum Kind { case word, literal, sign }
    var kind: Kind, text: String, space: String
    /// Where it is, in bytes.
    var place: Int
    /// Whether it is on a line of its own, or the first of several.
    var beginsLine: Bool { space.utf8.contains(0x0A) }
}

/// One thing in a piece of program: a token, or brackets with what is in them.
indirect enum Piece {
    case token(Token), group(Token, [Piece], Token)

    var first: Token { switch self { case .token(let t), .group(let t, _, _): t } }
    var text: String { first.text }
    var isBraces: Bool { if case .group(let open, _, _) = self { open.text == "{" } else { false } }
    func isWord(_ w: String) -> Bool { if case .token(let t) = self { t.kind == .word && t.text == w } else { false } }
    func isSign(_ s: String) -> Bool { if case .token(let t) = self { t.kind == .sign && t.text == s } else { false } }
    /// Whether the word is somewhere in it.
    func contains(_ w: String) -> Bool { if case .group(_, let all, _) = self { all.contains { $0.contains(w) } } else { isWord(w) } }
    var inside: [Piece] { if case .group(_, let all, _) = self { all } else { [] } }
}

/// Something that can't be for the GPU. `isEarly` is no mistake yet: the body has a `return` in a block, and has to be written in another way.
struct Mistake: Error { var message: String, place: Int, isEarly = false }

struct Reader {
    private let bytes: [UInt8]
    private var i = 0
    init(_ source: String) { bytes = Array(source.utf8) }

    static func pieces(_ source: String) throws(Mistake) -> [Piece] { var r = Reader(source); return try r.pieces(until: nil).0 }

    private mutating func pieces(until close: String?) throws(Mistake) -> ([Piece], Token) {
        var all: [Piece] = []
        while let t = try next() {
            switch t.kind == .sign ? t.text : "" {
            case "(": let (inside, end) = try pieces(until: ")"); all.append(.group(t, inside, end))
            case "[": let (inside, end) = try pieces(until: "]"); all.append(.group(t, inside, end))
            case "{": let (inside, end) = try pieces(until: "}"); all.append(.group(t, inside, end))
            case ")", "]", "}": if t.text == close { return (all, t) }; throw Mistake(message: "there is no beginning for this", place: t.place)
            default: all.append(.token(t))
            }
        }
        // What is behind the last token is kept with an empty one.
        let end = Token(kind: .sign, text: "", space: rest, place: bytes.count)
        if close != nil { throw Mistake(message: "the end is missing", place: bytes.count) }
        return (all, end)
    }

    private var rest = ""
    private func at(_ k: Int) -> UInt8 { k < bytes.count ? bytes[k] : 0 }
    private func text(_ from: Int, _ to: Int) -> String { String(decoding: bytes[from..<to], as: UTF8.self) }

    private mutating func next() throws(Mistake) -> Token? {
        let start = i
        skipSpace()
        let space = text(start, i), begin = i, c = at(i)
        guard i < bytes.count else { rest = space; return nil }
        func isPartOfWord(_ c: UInt8) -> Bool { c == 0x5F || c == 0x24 || c >= 0x80 || (c | 0x20 >= 0x61 && c | 0x20 <= 0x7A) || isDigit(c) }
        func isDigit(_ c: UInt8) -> Bool { c >= 0x30 && c <= 0x39 }
        var kind = Token.Kind.sign
        if isDigit(c) {
            kind = .literal
            // 1.5e-3 and 0xFF, but neither 0..<3 nor 1.max.
            while isPartOfWord(at(i)) || (at(i) == 0x2E && isDigit(at(i + 1))) || ((at(i) == 0x2D || at(i) == 0x2B) && at(i - 1) | 0x20 == 0x65 && at(begin + 1) != 0x78) { i += 1 }
        } else if isPartOfWord(c) {
            kind = .word
            while isPartOfWord(at(i)) { i += 1 }
        } else if c == 0x60 {
            kind = .word; i += 1
            while i < bytes.count, at(i) != 0x60 { i += 1 }
            i += 1
        } else if c == 0x22 || (c == 0x23 && (at(i + 1) == 0x22 || at(i + 1) == 0x23)) {
            kind = .literal
            try skipText()
        } else if c == 0x23 || c == 0x40 {
            // #if and @Local
            kind = .word; i += 1
            while isPartOfWord(at(i)) { i += 1 }
        } else {
            i += 1
            let signs = Array("/=-+!*%<>&|^~".utf8)
            if c == 0x3F { if at(i) == 0x3F { i += 1 } } else if c == 0x2E { while at(i) == 0x2E || (at(i) == 0x3C && at(i - 1) == 0x2E && i - begin > 1) { i += 1 } } else if signs.contains(c) { while signs.contains(at(i)) { i += 1 } }
        }
        return Token(kind: kind, text: text(begin, i), space: space, place: begin)
    }
    private mutating func skipSpace() {
        while i < bytes.count {
            if at(i) == 0x20 || (at(i) >= 0x09 && at(i) <= 0x0D) { i += 1 } else if at(i) == 0x2F, at(i + 1) == 0x2F { while i < bytes.count, at(i) != 0x0A { i += 1 } } else if at(i) == 0x2F, at(i + 1) == 0x2A {
                var depth = 0
                repeat {
                    if at(i) == 0x2F, at(i + 1) == 0x2A { depth += 1; i += 2 } else if at(i) == 0x2A, at(i + 1) == 0x2F { depth -= 1; i += 2 } else { i += 1 }
                } while depth > 0 && i < bytes.count
            } else { return }
        }
    }
    /// A text, with everything that is inserted into it. That stays as it is.
    private mutating func skipText() throws(Mistake) {
        let begin = i
        var hashes = 0
        while at(i) == 0x23 { hashes += 1; i += 1 }
        let isLong = at(i + 1) == 0x22 && at(i + 2) == 0x22
        i += isLong ? 3 : 1
        while i < bytes.count {
            let isMarked = (0..<hashes).allSatisfy { at(i + 1 + $0) == 0x23 }
            if at(i) == 0x5C, isMarked {
                i += 1 + hashes
                guard at(i) == 0x28 else { i += 1; continue }
                i += 1
                _ = try pieces(until: ")")
            } else if at(i) == 0x22, !isLong || (at(i + 1) == 0x22 && at(i + 2) == 0x22), (0..<hashes).allSatisfy({ at(i + (isLong ? 3 : 1) + $0) == 0x23 }) {
                i += (isLong ? 3 : 1) + hashes
                return
            } else { i += 1 }
        }
        throw Mistake(message: "the text has no end", place: begin)
    }
}
