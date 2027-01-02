// Shaders/Integers.swift
// The functions for whole numbers and for bits.

import ShaderIR

public func popcount<V: IntegerValue>(_ x: V) -> V { V(.popcount, x.node) }
/// How many zeros there are above the highest one, and below the lowest.
public func leadingZeros<V: IntegerValue>(_ x: V) -> V { V(.clz, x.node) }
public func trailingZeros<V: IntegerValue>(_ x: V) -> V { V(.ctz, x.node) }
public func reverseBits<V: IntegerValue>(_ x: V) -> V { V(.reverseBits, x.node) }
/// Bits that leave at the top come back at the bottom.
public func rotate<V: IntegerValue>(_ x: V, _ n: V) -> V { V(.rotate, x.node, n.node) }

/// The upper half of a product, and the same with something added to it.
public func multiplyHigh<V: IntegerValue>(_ a: V, _ b: V) -> V { V(.multiplyHigh, a.node, b.node) }
public func multiplyHigh<V: IntegerValue>(_ a: V, _ b: V, adding c: V) -> V { V(.multiplyHighAdd, a.node, b.node, c.node) }
/// How far apart two numbers are, which always fits into the same bits without a sign.
public func absDifference<V: IntegerValue>(_ a: V, _ b: V) -> V { V(.absDifference, a.node, b.node) }
/// Sums, differences and products that stop at the largest or the smallest number instead of wrapping around.
public func addSaturated<V: IntegerValue>(_ a: V, _ b: V) -> V { V(.addSaturated, a.node, b.node) }
public func subtractSaturated<V: IntegerValue>(_ a: V, _ b: V) -> V { V(.subtractSaturated, a.node, b.node) }
public func multiplySaturated<V: IntegerValue>(_ a: V, _ b: V, adding c: V) -> V { V(.multiplyAddSaturated, a.node, b.node, c.node) }
/// The middle between two numbers, rounded down or up. It can't be too large.
public func halfSum<V: IntegerValue>(_ a: V, _ b: V, up: Bool = false) -> V { V(up ? .halfSumUp : .halfSum, a.node, b.node) }
/// The product of two numbers that fit into 24 bits, which older GPUs work out faster.
public func multiply24<V: IntegerValue>(_ a: V, _ b: V, adding c: V? = nil) -> V { c.map { V(.multiplyAdd24, a.node, b.node, $0.node) } ?? V(.multiply24, a.node, b.node) }

/// `count` bits of `x` from bit `first` on, moved to the bottom. Of a number with a sign, the highest of them is the sign.
public func bits<V: IntegerValue>(_ x: V, from first: uint, count: uint) -> V { V(.extractBits, x.node, first.node, count.node) }
/// `x` with the lowest `count` bits of `y` in the place of its own from bit `first` on.
public func setBits<V: IntegerValue>(_ x: V, to y: V, from first: uint, count: uint) -> V {
    let width = V(whole: V.shaderType.scalar.byteCount * 8), ones = V(every: .max), first = V(inEach: first), count = V(inEach: count)
    let mask = V(.select, ones.node, ((V(whole: 1) << count) - V(whole: 1)).node, (count >= width).node) << first
    return x & ~mask | (y << first) & mask
}
extension NumberValue {
    init(every bits: UInt64) { self.init(node: Node(every: Self.shaderType, bits & Self.shaderType.scalar.mask)) }
    /// The same number in each lane, if there is more than one.
    package init<N: NumberValue>(inEach x: N) {
        let one = x.node.type == Self.shaderType.lane ? x.node : Recording.add(.convert, Self.shaderType.lane, x.node)
        self.init(node: one.isKnown ? Node(every: Self.shaderType, one.bits.x) : Self.shaderType.lanes == 1 ? one : Recording.add(.splat, Self.shaderType, one))
    }
}

/// The bits of two or three numbers of 16 or 10 bits, one of each after the other: places that are near each other get numbers that are near each other.
public func interleave(_ x: uint, _ y: uint) -> uint {
    func apart(_ x: uint) -> uint {
        var x = x & 0xFFFF
        x = (x | x << 8) & 0x00FF_00FF; x = (x | x << 4) & 0x0F0F_0F0F; x = (x | x << 2) & 0x3333_3333
        return (x | x << 1) & 0x5555_5555
    }
    return apart(x) | apart(y) << 1
}
public func interleave(_ x: uint, _ y: uint, _ z: uint) -> uint {
    func apart(_ x: uint) -> uint {
        var x = x & 0x3FF
        x = (x | x << 16) & 0x0300_00FF; x = (x | x << 8) & 0x0300_F00F; x = (x | x << 4) & 0x030C_30C3
        return (x | x << 2) & 0x0924_9249
    }
    return apart(x) | apart(y) << 1 | apart(z) << 2
}
/// What `interleave` made one number of.
public func deinterleave(_ n: uint) -> uint2 {
    func together(_ x: uint) -> uint {
        var x = x & 0x5555_5555
        x = (x | x >> 1) & 0x3333_3333; x = (x | x >> 2) & 0x0F0F_0F0F; x = (x | x >> 4) & 0x00FF_00FF
        return (x | x >> 8) & 0xFFFF
    }
    return uint2(together(n), together(n >> 1))
}

// MARK: Several numbers in few bits

/// A way to keep two to four numbers in 16 or 32 bits: `pack(colour, .srgb4x8)` and `unpack(bits, .srgb4x8)`.
public struct PackedForm<Count: FlagCount, Bits: HostInteger>: Sendable { let packing: Packing }
extension PackedForm where Count == Lanes4, Bits == UInt32 {
    /// From 0 to 1, or from −1 to 1, in eight bits each.
    public static var unorm4x8: Self { Self(packing: .unorm4x8) }
    public static var snorm4x8: Self { Self(packing: .snorm4x8) }
    /// The same for light, which is kept as a screen shows it.
    public static var srgb4x8: Self { Self(packing: .srgb4x8) }
    /// Three times ten bits, and two for the last.
    public static var unorm10a2: Self { Self(packing: .unorm10a2) }
    public static var snorm10a2: Self { Self(packing: .snorm10a2) }
}
extension PackedForm where Count == Lanes2, Bits == UInt32 {
    public static var unorm2x16: Self { Self(packing: .unorm2x16) }
    public static var snorm2x16: Self { Self(packing: .snorm2x16) }
}
extension PackedForm where Count == Lanes3, Bits == UInt16 {
    /// Five, six and five bits.
    public static var unorm565: Self { Self(packing: .unorm565) }
}
public func pack<V: HostVector, B>(_ v: Vector<V>, _ form: PackedForm<V.Truth, B>) -> Value<B> where V.Scalar: HostFraction { Value<B>(.call, v.node, x: Int(form.packing.rawValue), function: .pack) }
/// The result has to say whether it is made of `float` or `half`.
public func unpack<V: HostVector, B>(_ bits: Value<B>, _ form: PackedForm<V.Truth, B>, as type: Vector<V>.Type = Vector<V>.self) -> Vector<V> where V.Scalar: HostFraction {
    Vector<V>(.call, bits.node, x: Int(form.packing.rawValue), function: .unpack)
}

/// Four numbers with an exponent in 32 bits: with a sign, five bits for the exponent and two behind the point, or with four and three.
///
/// The first reaches as far as a `half` and knows ∞; the second is finer, and ends at 448.
public struct SmallFloats: Sendable {
    let packing: Packing
    public static var e4m3x4: Self { Self(packing: .e4m3x4) }
    public static var e5m2x4: Self { Self(packing: .e5m2x4) }
}
/// Eight numbers with an exponent in 32 bits: 0, 0.5, 1, 1.5, 2, 3, 4 or 6, and the same below zero. What matters is what they are multiplied by.
public struct TinyFloats: Sendable { public static var e2m1x8: Self { Self() } }

/// Which way a number goes that lies between two others.
public enum PackedRounding: Int, Sendable { case nearest = 0, towardZero, up, down, nearestAway }

/// - Parameter isLimited: Whether what is too large becomes the largest. Otherwise it is ∞; `e4m3x4` has none and always does it.
public func pack<T: HostFraction>(_ v: Vector<SIMD4<T>>, _ form: SmallFloats, _ rounding: PackedRounding = .nearest, isLimited: Bool = false) -> uint {
    uint(.call, v.node, x: Int(form.packing.rawValue), y: rounding.rawValue | (isLimited || form.packing == .e4m3x4 ? 1 << 8 : 0), function: .pack)
}
public func unpack<T: HostFraction>(_ bits: uint, _ form: SmallFloats, as type: Vector<SIMD4<T>>.Type = Vector<SIMD4<T>>.self) -> Vector<SIMD4<T>> { Vector(.call, bits.node, x: Int(form.packing.rawValue), function: .unpack) }
public func pack<T: HostFraction>(_ first: Vector<SIMD4<T>>, _ last: Vector<SIMD4<T>>, _ form: TinyFloats, _ rounding: PackedRounding = .nearest) -> uint {
    uint(.call, first.node, last.node, x: Int(Packing.e2m1x8.rawValue), y: rounding.rawValue | 1 << 8, function: .pack)
}
public func unpack<T: HostFraction>(_ bits: uint, _ form: TinyFloats, as type: Vector<SIMD4<T>>.Type = Vector<SIMD4<T>>.self) -> (first: Vector<SIMD4<T>>, last: Vector<SIMD4<T>>) {
    func part(_ n: Int) -> Vector<SIMD4<T>> { Vector(.call, bits.node, x: Int(Packing.e2m1x8.rawValue), y: n, function: .unpack) }
    return (part(0), part(1))
}
public func packUnorm(_ v: float4) -> uint { pack(v, .unorm4x8) }
public func unpackUnorm(_ x: uint) -> float4 { unpack(x, .unorm4x8) }
