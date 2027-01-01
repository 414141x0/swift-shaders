// Shaders/Folding.swift
// What can be worked out while a shader is written down isn't left to the GPU. So a function that is given numbers of the host becomes one for exactly these: what its
// conditions leave out is never written.

import ShaderIR

/// What an operation gives, if that is known already.
func folded(_ op: Op, _ type: ValueType, _ a: Node, _ b: Node, _ c: Node, _ function: Function) -> Node? {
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
        return a.isKnown && a.type.lanes == type.lanes && type.form == .number && a.type.scalar.byteCount == type.scalar.byteCount ? Node(known: type, a.bits) : nil
    case .convert:
        guard a.isKnown, a.type.form == .number else { return nil }
        return Node(known: type, lanes: a.type.lanes) { bits(a.bits[$0], a.type.scalar, as: type.scalar) }
    default: break
    }
    guard a.type == b.type, a.type.form == .number, a.type.scalar != .half, a.type.scalar != .bfloat else { return nil }
    let scalar = a.type.scalar
    if a.isKnown, b.isKnown {
        if scalar == .float {
            guard a.type.lanes == 1 else { return nil }
            let (x, y) = (Float(bitPattern: UInt32(truncatingIfNeeded: a.bits.x)), Float(bitPattern: UInt32(truncatingIfNeeded: b.bits.x)))
            func number(_ x: Float) -> Node { Node(known: type, [UInt64(x.bitPattern), 0, 0, 0]) }
            func truth(_ x: Bool) -> Node { Node(known: type, [x ? 1 : 0, 0, 0, 0]) }
            return switch op {
            case .equal: truth(x == y); case .notEqual: truth(x != y); case .less: truth(x < y); case .lessEqual: truth(x <= y)
            case .add: number(x + y); case .subtract: number(x - y); case .multiply: number(x * y); case .divide: number(x / y)
            default: nil
            }
        }
        guard let f = whole(op, scalar, function) else { return nil }
        return Node(known: type, lanes: a.type.lanes) { f(a.bits[$0], b.bits[$0]) & type.scalar.mask }
    }
    // A number that changes nothing, or that leaves nothing of the other.
    guard scalar.isInteger, let (known, other) = b.isKnown ? (b, a) : a.isKnown ? (a, b) : nil, (0..<Int(known.type.lanes)).allSatisfy({ known.bits[$0] == known.bits.x }) else { return nil }
    let x = known.bits.x, isSecond = b.isKnown
    return switch op {
    case .add, .or, .xor: x == 0 ? other : nil
    case .subtract, .shiftLeft, .shiftRight: x == 0 && isSecond ? other : nil
    case .multiply: x == 1 ? other : x == 0 ? known : nil
    case .divide: x == 1 && isSecond ? other : nil
    case .and: x == 0 ? known : x == scalar.mask ? other : nil
    default: nil
    }
}

/// What an operation does with two whole numbers.
private func whole(_ op: Op, _ scalar: Scalar, _ function: Function) -> ((UInt64, UInt64) -> UInt64)? {
    func signed(_ x: UInt64) -> Int64 { widened(x, scalar) }
    func number(_ x: Int64) -> UInt64 { UInt64(bitPattern: x) }
    let isSigned = scalar.isSigned
    return switch op {
    case .equal: { $0 == $1 ? 1 : 0 }
    case .notEqual: { $0 != $1 ? 1 : 0 }
    case .less: isSigned ? { signed($0) < signed($1) ? 1 : 0 } : { $0 < $1 ? 1 : 0 }
    case .lessEqual: isSigned ? { signed($0) <= signed($1) ? 1 : 0 } : { $0 <= $1 ? 1 : 0 }
    case .add: { $0 &+ $1 }
    case .subtract: { $0 &- $1 }
    case .multiply: { $0 &* $1 }
    case .and: { $0 & $1 }
    case .or: { $0 | $1 }
    case .xor: { $0 ^ $1 }
    case .shiftLeft: { $0 &<< $1 }
    case .shiftRight: isSigned ? { number(signed($0) &>> Int64(truncatingIfNeeded: $1)) } : { $0 &>> $1 }
    // Nothing is ever divided by zero, and −1 is left to the GPU.
    case .divide where !isSigned: { $1 == 0 ? $0 : $0 / $1 }
    case .remainder where !isSigned: { $1 == 0 ? 0 : $0 % $1 }
    case .call where function == .min: isSigned ? { signed($0) < signed($1) ? $0 : $1 } : { $0 < $1 ? $0 : $1 }
    case .call where function == .max: isSigned ? { signed($0) > signed($1) ? $0 : $1 } : { $0 > $1 ? $0 : $1 }
    default: nil
    }
}
private func widened(_ x: UInt64, _ scalar: Scalar) -> Int64 {
    let room = Int64(64 - 8 * scalar.byteCount)
    return scalar.isSigned ? (Int64(bitPattern: x) << room) >> room : Int64(bitPattern: x)
}
/// The same number as another type.
private func bits(_ x: UInt64, _ from: Scalar, as to: Scalar) -> UInt64 {
    if from == to { return x }
    if to == .bool { return from.isFloat ? (x & (from.mask >> 1) != 0 ? 1 : 0) : x != 0 ? 1 : 0 }
    if from.isFloat {
        let number: Float = switch from { case .half: Float(Float16(bitPattern: UInt16(truncatingIfNeeded: x))); case .bfloat: Float(BFloat16(bitPattern: UInt16(truncatingIfNeeded: x))); default: Float(bitPattern: UInt32(truncatingIfNeeded: x)) }
        return switch to {
        case .half: UInt64(Float16(number).bitPattern)
        case .bfloat: UInt64(BFloat16(number).bitPattern)
        case .float: UInt64(number.bitPattern)
        // What doesn't fit becomes the nearest that does.
        case .uint64: number.isNaN || number <= 0 ? 0 : UInt64(exactly: number.rounded(.towardZero)) ?? .max
        default: UInt64(bitPattern: number.isNaN ? 0 : min(max(Int64(exactly: number.rounded(.towardZero)) ?? (number < 0 ? .min : .max), least(to)), most(to))) & to.mask
        }
    }
    let number = Double(from == .uint64 ? Double(x) : Double(widened(x, from)))
    return switch to {
    case .half: UInt64(Float16(number).bitPattern)
    case .bfloat: UInt64(BFloat16(Float(number)).bitPattern)
    case .float: UInt64((from == .uint64 ? Float(x) : Float(widened(x, from))).bitPattern)
    default: UInt64(bitPattern: widened(x, from)) & to.mask
    }
}
private func most(_ s: Scalar) -> Int64 { Int64(bitPattern: (s.isSigned ? s.mask >> 1 : s.mask) & UInt64(Int64.max)) }
private func least(_ s: Scalar) -> Int64 { s.isSigned ? -most(s) - 1 : 0 }

extension Node {
    fileprivate init(known type: ValueType, lanes: UInt8, _ bits: (Int) -> UInt64) {
        var all = SIMD4<UInt64>.zero
        for i in 0..<Int(lanes) { all[i] = bits(i) }
        self.init(known: type, all)
    }
}
