// Shaders/Folding.swift
// What can be worked out while a shader is written down isn't left to the GPU. So a function that is given numbers of the host becomes one for exactly these: what its
// conditions leave out is never written.

import ShaderIR

/// What an operation gives, if that is known already.
func folded(_ op: Op, _ type: ValueType, _ a: Node, _ b: Node, _ c: Node) -> Node? {
    func number(_ x: Float) -> Node { Node(known: type, [x.bitPattern, 0, 0, 0]) }
    func truth(_ x: Bool) -> Node { Node(known: type, [x ? 1 : 0, 0, 0, 0]) }
    switch op {
    case .select:
        // One condition for all lanes, or the same for each.
        guard c.isKnown, (0..<Int(c.type.lanes)).allSatisfy({ c.bits[$0] == c.bits.x }) else { return nil }
        return c.bits.x != 0 ? a : b
    case .and where type == .bool, .or where type == .bool:
        // One of them may say it all, and then the other doesn't matter.
        guard let (known, other) = a.isKnown ? (a, b) : b.isKnown ? (b, a) : nil else { return nil }
        return (known.bits.x != 0) == (op == .and) ? other : known
    case .reinterpret:
        return a.isKnown && a.type.lanes == 1 && type.lanes == 1 && type.scalar.byteCount == 4 ? Node(known: type, a.bits) : nil
    default: break
    }
    guard a.isKnown, b.isKnown, a.type == b.type, a.type.lanes == 1 else { return nil }
    let (x, y) = (a.bits.x, b.bits.x)
    switch a.type.scalar {
    case .float:
        let (x, y) = (Float(bitPattern: x), Float(bitPattern: y))
        return switch op {
        case .equal: truth(x == y); case .notEqual: truth(x != y); case .less: truth(x < y); case .lessEqual: truth(x <= y)
        case .add: number(x + y); case .subtract: number(x - y); case .multiply: number(x * y); case .divide: number(x / y)
        default: nil
        }
    case .uint32, .bool:
        switch op {
        case .equal: return truth(x == y); case .notEqual: return truth(x != y); case .less: return truth(x < y); case .lessEqual: return truth(x <= y)
        case .xor: return Node(known: type, [x ^ y, 0, 0, 0])
        case .add where type == .uint: return Node(known: type, [x &+ y, 0, 0, 0]); case .multiply where type == .uint: return Node(known: type, [x &* y, 0, 0, 0])
        default: return nil
        }
    default: return nil
    }
}
