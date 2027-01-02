// ShaderIR/Text.swift
// A program as people read it: one line for each instruction. For looking at what became of a shader, and for comparing two of them.

extension Program {
    /// All of it, so that two programs are the same if their texts are. What nobody needs isn't there any more.
    ///
    ///     print(Shader.kernel("twice") { p in … }.program.text)
    ///
    ///     kernel twice
    ///       0: reads float, stride 4
    ///     block 0
    ///       %5 = load float %4
    ///       %6 = multiply float %5, 2.0
    public var text: String {
        var out = "\(caseName(stage)) \(name)"
        if group > 0 { out += ", \(group) threads" }
        for (isSo, what) in [(isPrecise, "precise"), (isInvariant, "invariant"), (testsFirst, "tests first"), (isOrdered, "ordered")] where isSo { out += ", " + what }
        out += "\n"
        for (n, f) in fields.enumerated() {
            out += "  \(n): \(caseName(f.kind)) \(f.type.text) at \(f.offset)"
            for (x, what) in [(f.stride, "stride"), (f.count == 1 ? 0 : f.count, "count"), (f.each, "each")] where x != 0 { out += ", \(what) \(x)" }
            out += "\n"
        }
        for (n, t) in tables.enumerated() {
            let lanes = max(Int(t.type.lanes), 1), all = stride(from: 0, to: t.bits.count, by: lanes).map { k in Constant(t.type, SIMD4(k: k, lanes, t.bits)).text }
            out += "  table \(n): \(t.type.text) \(all.joined(separator: ", "))\n"
        }
        for (n, t) in texts.enumerated() { out += "  text \(n): \(t)\n" }
        for (n, i) in instructions.enumerated() where i.type != .nothing || i.hasEffect { out += line(n, i) + "\n" }
        return out
    }
    private func line(_ n: Int, _ i: Instruction) -> String {
        if i.op == .block { return "block \(i.x)" }
        var out = i.type == .nothing ? "  " : "  %\(n) = "
        out += i.op == .call ? caseName(i.function) : caseName(i.op)
        if i.math != .relaxed { out += " " + caseName(i.math) }
        if i.type != .nothing { out += " " + i.type.text }
        var parts: [String] = []
        switch i.op {
        case .jump: parts = ["block \(i.x)"]
        case .branch: parts = [text(i.a), "block \(i.x)", "block \(i.y)"]
        case .phi: parts = stride(from: Int(i.x), to: Int(i.x + i.y), by: 2).map { "\(text(operands[$0])) from block \(operands[$0 + 1].rawValue)" }
        case .choose: parts = [text(i.a), "block \(operands[Int(i.x)].rawValue)"] + stride(from: Int(i.x) + 1, to: Int(i.x + i.y), by: 2).map { "\(text(operands[$0])) to block \(operands[$0 + 1].rawValue)" }
        case .input: parts = inputs.indices.contains(Int(i.x)) ? [caseName(inputs[Int(i.x)].0)] : []
        default:
            let given = [i.a, i.b, i.c], last = given.lastIndex { $0 != .none } ?? -1
            parts = given[..<(last + 1)].map(text)
            if i.op.takesMany { parts.append("(" + operands[Int(i.x)..<Int(i.x + i.y)].map(text).joined(separator: ", ") + ")") } else if i.x != 0 || i.y != 0 { parts.append(i.y == 0 ? "[\(i.x)]" : "[\(i.x), \(i.y)]") }
        }
        return parts.isEmpty ? out : out + " " + parts.joined(separator: ", ")
    }
    private func text(_ r: Ref) -> String { r == .none ? "–" : r.isConstant ? constants[r.index].text : "%\(r.index)" }
}
/// What a case is called. Embedded Swift doesn't know that, and its number has to do.
private func caseName<T: RawRepresentable>(_ x: T) -> String where T.RawValue: FixedWidthInteger {
    #if hasFeature(Embedded)
    "#\(x.rawValue)"
    #else
    "\(x)"
    #endif
}
private func caseName(_ input: Input) -> String {
    #if hasFeature(Embedded)
    "input"
    #else
    "\(input)"
    #endif
}
extension SIMD4<UInt64> { fileprivate init(k: Int, _ lanes: Int, _ all: [UInt64]) { self = .zero; for l in 0..<lanes where k + l < all.count { self[l] = all[k + l] } } }

extension ValueType {
    /// Its name in a shader: `float4`, or `float* device`.
    public var text: String {
        switch form {
        case .number: return lanes == 1 ? scalar.text : "\(scalar.text)\(lanes)"
        case .pointer: return "\(pointee.text)* \(caseName(space))"
        default: return self == .nothing ? "nothing" : "\(caseName(form)) of \(scalar.text)\(lanes), \(detail)"
        }
    }
}
extension Scalar {
    fileprivate var text: String {
        switch self {
        case .bool: "bool"; case .int8: "char"; case .uint8: "uchar"; case .int16: "short"; case .uint16: "ushort"; case .int32: "int"; case .uint32: "uint"; case .int64: "long"; case .uint64: "ulong"
        case .half: "half"; case .bfloat: "bfloat"; case .float: "float"
        }
    }
}
extension Constant {
    fileprivate var text: String {
        guard type.form == .number else { return "\(type.text) \(bits.x)" }
        let all = (0..<max(Int(type.lanes), 1)).map { k -> String in
            let b = bits[k]
            return switch type.scalar {
            case .bool: b & 1 != 0 ? "true" : "false"
            case .float: "\(Float(bitPattern: UInt32(truncatingIfNeeded: b)))"
            case .half: "\(Float(Float16(bitPattern: UInt16(truncatingIfNeeded: b))))h"
            case .bfloat: "\(Float(bitPattern: UInt32(truncatingIfNeeded: b) << 16))b"
            case .int8: "\(Int8(truncatingIfNeeded: b))"; case .int16: "\(Int16(truncatingIfNeeded: b))"; case .int32: "\(Int32(truncatingIfNeeded: b))"; case .int64: "\(Int64(bitPattern: b))"
            default: "\(b)"
            }
        }
        return all.count == 1 ? all[0] : all.allSatisfy { $0 == all[0] } ? "\(all.count) × \(all[0])" : "(" + all.joined(separator: ", ") + ")"
    }
}
