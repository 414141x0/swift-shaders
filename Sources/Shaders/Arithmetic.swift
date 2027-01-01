// Shaders/Arithmetic.swift
// What can be done with numbers. It reads as in Swift, with a few differences, since the GPU can't stop a program:
// whole numbers wrap around, dividing by zero gives the number itself, and shifts take their distance modulo the width.

import ShaderIR

extension NumberValue {
    public static func + (a: Self, b: Self) -> Self { Self(.add, a.node, b.node) }
    public static func - (a: Self, b: Self) -> Self { Self(.subtract, a.node, b.node) }
    public static func * (a: Self, b: Self) -> Self { Self(.multiply, a.node, b.node) }
    public static func / (a: Self, b: Self) -> Self { Self(.divide, a.node, b.divisor.node) }
    public static func % (a: Self, b: Self) -> Self { Self(.remainder, a.node, b.divisor.node) }
    public static prefix func - (a: Self) -> Self {
        if a.node.isKnown { return Self(negated: a.node) }
        return shaderType.scalar.isFloat ? a * Self(number: -1) : Self() - a
    }
    public static func += (a: inout Self, b: Self) { a = a + b }
    public static func -= (a: inout Self, b: Self) { a = a - b }
    public static func *= (a: inout Self, b: Self) { a = a * b }
    public static func /= (a: inout Self, b: Self) { a = a / b }

    public static func == (a: Self, b: Self) -> Truth { Truth(.equal, a.node, b.node) }
    public static func != (a: Self, b: Self) -> Truth { Truth(.notEqual, a.node, b.node) }
    public static func < (a: Self, b: Self) -> Truth { Truth(.less, a.node, b.node) }
    public static func <= (a: Self, b: Self) -> Truth { Truth(.lessEqual, a.node, b.node) }
    public static func > (a: Self, b: Self) -> Truth { b < a }
    public static func >= (a: Self, b: Self) -> Truth { b <= a }

    /// Itself, or 1 where a whole number is zero.
    private var divisor: Self {
        if Self.shaderType.scalar.isFloat || node.isKnown && (0..<Int(Self.shaderType.lanes)).allSatisfy({ node.bits[$0] != 0 }) { return self }
        return Self(.select, Self(number: 1).node, node, (self == Self()).node)
    }
    private init(negated n: Node) {
        var bits = n.bits
        for i in 0..<Int(n.type.lanes) { bits[i] = n.type.scalar == .float ? bits[i] ^ 0x8000_0000 : n.type.scalar.isFloat ? bits[i] ^ 0x8000 : (0 &- bits[i]) & n.type.scalar.mask }
        self.init(node: Node(known: n.type, bits))
    }
}

/// A vector, and one number for all of its lanes.
extension VectorValue {
    public static func + (a: Self, b: Single) -> Self { a + Self(repeating: b) }
    public static func - (a: Self, b: Single) -> Self { a - Self(repeating: b) }
    public static func * (a: Self, b: Single) -> Self { a * Self(repeating: b) }
    public static func / (a: Self, b: Single) -> Self { a / Self(repeating: b) }
    public static func + (a: Single, b: Self) -> Self { Self(repeating: a) + b }
    public static func - (a: Single, b: Self) -> Self { Self(repeating: a) - b }
    public static func * (a: Single, b: Self) -> Self { Self(repeating: a) * b }
    public static func / (a: Single, b: Self) -> Self { Self(repeating: a) / b }
    public static func += (a: inout Self, b: Single) { a = a + b }
    public static func -= (a: inout Self, b: Single) { a = a - b }
    public static func *= (a: inout Self, b: Single) { a = a * b }
    public static func /= (a: inout Self, b: Single) { a = a / b }

    public static func == (a: Self, b: Single) -> Truth { a == Self(repeating: b) }
    public static func != (a: Self, b: Single) -> Truth { a != Self(repeating: b) }
    public static func < (a: Self, b: Single) -> Truth { a < Self(repeating: b) }
    public static func <= (a: Self, b: Single) -> Truth { a <= Self(repeating: b) }
    public static func > (a: Self, b: Single) -> Truth { a > Self(repeating: b) }
    public static func >= (a: Self, b: Single) -> Truth { a >= Self(repeating: b) }
}

extension IntegerValue {
    public static func & (a: Self, b: Self) -> Self { Self(.and, a.node, b.node) }
    public static func | (a: Self, b: Self) -> Self { Self(.or, a.node, b.node) }
    public static func ^ (a: Self, b: Self) -> Self { Self(.xor, a.node, b.node) }
    public static func << (a: Self, b: Self) -> Self { Self(.shiftLeft, a.node, b.distance.node) }
    public static func >> (a: Self, b: Self) -> Self { Self(.shiftRight, a.node, b.distance.node) }
    public static prefix func ~ (a: Self) -> Self { a ^ Self(node: Node(known: shaderType, SIMD4(repeating: shaderType.scalar.mask))) }
    public static func &= (a: inout Self, b: Self) { a = a & b }
    public static func |= (a: inout Self, b: Self) { a = a | b }
    public static func ^= (a: inout Self, b: Self) { a = a ^ b }
    public static func <<= (a: inout Self, b: Self) { a = a << b }
    public static func >>= (a: inout Self, b: Self) { a = a >> b }
    private var distance: Self {
        let width = Self.shaderType.scalar.byteCount * 8
        return node.isKnown && (0..<4).allSatisfy({ node.bits[$0] < UInt64(width) }) ? self : self & Self(whole: width - 1)
    }
}

extension VectorValue where Self: IntegerValue {
    public static func % (a: Self, b: Single) -> Self { a % Self(repeating: b) }
    public static func & (a: Self, b: Single) -> Self { a & Self(repeating: b) }
    public static func | (a: Self, b: Single) -> Self { a | Self(repeating: b) }
    public static func ^ (a: Self, b: Single) -> Self { a ^ Self(repeating: b) }
    public static func << (a: Self, b: Single) -> Self { a << Self(repeating: b) }
    public static func >> (a: Self, b: Single) -> Self { a >> Self(repeating: b) }
}

/// Lane by lane. `any` and `all` make one answer of them.
extension Flags {
    public static func & (a: Self, b: Self) -> Self { Self(.and, a.node, b.node) }
    public static func | (a: Self, b: Self) -> Self { Self(.or, a.node, b.node) }
    public static func ^ (a: Self, b: Self) -> Self { Self(.xor, a.node, b.node) }
    public static prefix func ! (a: Self) -> Self { Self(.xor, a.node, Node(every: shaderType, 1)) }
}

extension bool {
    public static func && (a: bool, b: bool) -> bool { bool(.and, a.node, b.node) }
    public static func || (a: bool, b: bool) -> bool { bool(.or, a.node, b.node) }
    public static prefix func ! (a: bool) -> bool { a != true }
    public static func == (a: bool, b: bool) -> bool { bool(.equal, a.node, b.node) }
    public static func != (a: bool, b: bool) -> bool { bool(.xor, a.node, b.node) }
}

/// The same for what is known while the shader is written down: only one of both is there. It is for `a ? b : c` in functions with `@OnGPU`.
public func select<T>(_ condition: Bool, _ yes: @autoclosure () -> T, _ no: @autoclosure () -> T) -> T { condition ? yes() : no() }
/// `yes` where the condition is so, else `no`. Both are computed.
public func select<V: ShaderValue>(_ condition: bool, _ yes: V, _ no: V) -> V { V(.select, yes.node, no.node, condition.node) }
public func select<V: VectorValue>(_ condition: V.Truth, _ yes: V, _ no: V) -> V { V(.select, yes.node, no.node, condition.node) }
