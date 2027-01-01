// Shaders/Notes.swift
// Lines that a shader writes for whoever looks for a mistake.

import ShaderIR

/// A line with values of the GPU in it.
public struct Note: ExpressibleByStringInterpolation, Sendable {
    fileprivate var text = "", values: [Node] = []
    public init(stringLiteral s: String) { text = Note.plain(s) }
    public init(stringInterpolation s: Parts) { text = s.note.text; values = s.note.values }
    /// The bits of the same number as C hands it on, with 64 bits.
    private static func long(_ x: float) -> uint2 {
        let bits = uint(bitsOf: x), e = bits >> 23 & 0xFF, fraction = select(e == 0, 0, bits & 0x7F_FFFF)
        let exponent = select(e == 0, 0, select(e == 0xFF, 0x7FF, e + 896))
        return uint2(fraction << 29, (bits >> 31) << 31 | exponent << 20 | fraction >> 3)
    }
    /// A % would begin a value.
    private static func plain(_ s: String) -> String { var t = ""; for c in s.unicodeScalars { t.unicodeScalars.append(c); if c == "%" { t.unicodeScalars.append(c) } }; return t }

    public struct Parts: StringInterpolationProtocol, Sendable {
        fileprivate var note = Note(stringLiteral: "")
        public init(literalCapacity: Int, interpolationCount: Int) {}
        public mutating func appendLiteral(_ s: String) { note.text += Note.plain(s) }
        /// A number of the GPU, or several.
        public mutating func appendInterpolation<V: ShaderValue>(_ x: V) {
            // Small numbers go as larger ones, as C has it.
            let t = V.shaderType, isFraction = t.scalar.isFloat, isWide = t.scalar.byteCount == 8
            let wide = t.with(isFraction ? .float : isWide ? t.scalar : t.scalar.isSigned ? .int32 : .uint32)
            let x = t == wide ? x.node : Recording.add(.convert, wide, x.node)
            note.values.append(wide == ValueType(.float) ? Note.long(float(node: x)).node : x)
            let kind = isFraction ? "f" : t.scalar.isSigned ? "d" : "u"
            note.text += "%" + (t.lanes == 1 ? (isWide ? "l" : "") : "v" + String(t.lanes) + (isWide ? "l" : "hl")) + kind
        }
        /// Something that is known while the shader is written down.
        @_disfavoredOverload public mutating func appendInterpolation(_ x: some CustomStringConvertible) { note.text += Note.plain(x.description) }
    }
    fileprivate func write() { let n = Recording.with { $0.program.texts.append(text); return $0.program.texts.count - 1 }; Recording.add(.note, .nothing, .none, .none, uint(UInt32(n)).node, many: values) }
}

/// Writes a line into the log of the host: `note("light \(i) is at \(place)")`. That is for finding mistakes. It takes time, and if there are too many lines, some get lost.
public func note(_ line: Note) { line.write() }
