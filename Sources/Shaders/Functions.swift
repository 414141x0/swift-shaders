// Shaders/Functions.swift
// The functions that every GPU has.

import ShaderIR

extension ShaderValue {
    fileprivate init(_ f: Function, _ a: Node, _ b: Node = .none, _ c: Node = .none) { self.init(.call, a, b, c, function: f) }
}

// MARK: Numbers with a fraction

public func sin<V: FractionValue>(_ x: V) -> V { V(.sin, x.node) }
public func cos<V: FractionValue>(_ x: V) -> V { V(.cos, x.node) }
public func tan<V: FractionValue>(_ x: V) -> V { V(.tan, x.node) }
public func asin<V: FractionValue>(_ x: V) -> V { V(.asin, x.node) }
public func acos<V: FractionValue>(_ x: V) -> V { V(.acos, x.node) }
public func atan<V: FractionValue>(_ x: V) -> V { V(.atan, x.node) }
public func atan2<V: FractionValue>(_ y: V, _ x: V) -> V { V(.atan2, y.node, x.node) }
public func sinh<V: FractionValue>(_ x: V) -> V { V(.sinh, x.node) }
public func cosh<V: FractionValue>(_ x: V) -> V { V(.cosh, x.node) }
/// Beyond 9 it is 1; the GPU's own function gives nothing for large numbers.
public func tanh<V: FractionValue>(_ x: V) -> V { V(.tanh, clamp(x, V(number: -9), V(number: 9)).node) }
public func exp<V: FractionValue>(_ x: V) -> V { V(.exp, x.node) }
public func exp2<V: FractionValue>(_ x: V) -> V { V(.exp2, x.node) }
public func exp10<V: FractionValue>(_ x: V) -> V { V(.exp10, x.node) }
public func log<V: FractionValue>(_ x: V) -> V { V(.log, x.node) }
public func log2<V: FractionValue>(_ x: V) -> V { V(.log2, x.node) }
public func log10<V: FractionValue>(_ x: V) -> V { V(.log10, x.node) }
public func pow<V: FractionValue>(_ x: V, _ y: V) -> V { V(.pow, x.node, y.node) }
public func sqrt<V: FractionValue>(_ x: V) -> V { V(.sqrt, x.node) }
/// 1 / √x.
public func rsqrt<V: FractionValue>(_ x: V) -> V { V(.rsqrt, x.node) }
public func floor<V: FractionValue>(_ x: V) -> V { V(.floor, x.node) }
public func ceil<V: FractionValue>(_ x: V) -> V { V(.ceil, x.node) }
/// The nearest whole number; of two that are as near, the one farther from zero, or with `rint` the even one.
public func round<V: FractionValue>(_ x: V) -> V { V(.round, x.node) }
public func rint<V: FractionValue>(_ x: V) -> V { V(.rint, x.node) }
public func trunc<V: FractionValue>(_ x: V) -> V { V(.trunc, x.node) }
/// What is left above the whole number below it.
public func fract<V: FractionValue>(_ x: V) -> V { V(.fract, x.node) }
public func fmod<V: FractionValue>(_ x: V, _ y: V) -> V { V(.fmod, x.node, y.node) }
public func saturate<V: FractionValue>(_ x: V) -> V { V(.saturate, x.node) }
public func sign<V: FractionValue>(_ x: V) -> V { V(.sign, x.node) }
/// a · b + c, rounded once.
public func fma<V: FractionValue>(_ a: V, _ b: V, _ c: V) -> V { V(.fma, a.node, b.node, c.node) }
/// `a` where `t` is 0, `b` where it is 1, and what is in between elsewhere.
public func mix<V: FractionValue>(_ a: V, _ b: V, _ t: V) -> V { V(.mix, a.node, b.node, t.node) }
public func mix<V: FractionValue & VectorValue>(_ a: V, _ b: V, _ t: V.Single) -> V { mix(a, b, V(repeating: t)) }
/// 0 before the edge, 1 from it on.
public func step<V: FractionValue>(_ edge: V, _ x: V) -> V { V(.select, V().node, V(number: 1).node, (x < edge).node) }
/// From 0 at `a` to 1 at `b`, without corners.
public func smoothstep<V: FractionValue>(_ a: V, _ b: V, _ x: V) -> V { let t = saturate((x - a) / (b - a)); return t * t * (V(number: 3) - V(number: 2) * t) }

// MARK: All numbers

public func abs<V: NumberValue>(_ x: V) -> V { V.shaderType.scalar.isSigned ? V(.abs, x.node) : x }
public func min<V: NumberValue>(_ a: V, _ b: V) -> V { V(.min, a.node, b.node) }
public func max<V: NumberValue>(_ a: V, _ b: V) -> V { V(.max, a.node, b.node) }
public func clamp<V: NumberValue>(_ x: V, _ low: V, _ high: V) -> V { V(.clamp, x.node, low.node, high.node) }
/// The smallest and the largest number in a vector.
public func least<V: VectorValue>(_ v: V) -> V.Single { (1..<Int(V.shaderType.lanes)).reduce(v[0]) { min($0, v[$1]) } }
public func most<V: VectorValue>(_ v: V) -> V.Single { (1..<Int(V.shaderType.lanes)).reduce(v[0]) { max($0, v[$1]) } }

// The same with one number for all lanes.
public func pow<V: FractionValue & VectorValue>(_ v: V, _ y: V.Single) -> V { pow(v, V(repeating: y)) }
public func min<V: VectorValue>(_ v: V, _ x: V.Single) -> V { min(v, V(repeating: x)) }
public func max<V: VectorValue>(_ v: V, _ x: V.Single) -> V { max(v, V(repeating: x)) }
public func clamp<V: VectorValue>(_ v: V, _ low: V.Single, _ high: V.Single) -> V { clamp(v, V(repeating: low), V(repeating: high)) }
public func smoothstep<V: FractionValue & VectorValue>(_ a: V.Single, _ b: V.Single, _ v: V) -> V { smoothstep(V(repeating: a), V(repeating: b), v) }

// MARK: Vectors

public func dot<V: FractionValue & VectorValue>(_ a: V, _ b: V) -> V.Single { V.Single(.dot, a.node, b.node) }
public func length<V: FractionValue & VectorValue>(_ v: V) -> V.Single where V.Single: FractionValue { sqrt(dot(v, v)) }
public func distance<V: FractionValue & VectorValue>(_ a: V, _ b: V) -> V.Single where V.Single: FractionValue { length(a - b) }
public func normalize<V: FractionValue & VectorValue>(_ v: V) -> V where V.Single: FractionValue { v * rsqrt(dot(v, v)) }
public func reflect<V: FractionValue & VectorValue>(_ v: V, _ n: V) -> V where V.Single: FractionValue { v - n * (V.Single(number: 2) * dot(n, v)) }
public func cross<S: HostFraction>(_ a: Vector<SIMD3<S>>, _ b: Vector<SIMD3<S>>) -> Vector<SIMD3<S>> {
    Vector<SIMD3<S>>(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)
}
public func any<Count>(_ v: Flags<Count>) -> bool { bool(.any, v.node) }
public func all<Count>(_ v: Flags<Count>) -> bool { bool(.all, v.node) }

// MARK: Bits

public func popcount<V: IntegerValue>(_ x: V) -> V { V(.popcount, x.node) }
/// How many zeros there are above the highest one, and below the lowest.
public func leadingZeros<V: IntegerValue>(_ x: V) -> V { V(.clz, x.node) }
public func trailingZeros<V: IntegerValue>(_ x: V) -> V { V(.ctz, x.node) }
public func reverseBits<V: IntegerValue>(_ x: V) -> V { V(.reverseBits, x.node) }
/// The upper half of a product.
public func multiplyHigh<V: IntegerValue>(_ a: V, _ b: V) -> V { V(.multiplyHigh, a.node, b.node) }
/// Bits that leave at the top come back at the bottom.
public func rotate<V: IntegerValue>(_ x: V, _ n: V) -> V { V(.rotate, x.node, n.node) }
/// Four numbers from 0 to 1, or from −1 to 1, in eight bits each.
public func packUnorm(_ v: float4) -> uint { uint(.packUnorm4x8, v.node) }
public func packSnorm(_ v: float4) -> uint { uint(.packSnorm4x8, v.node) }
public func unpackUnorm(_ x: uint) -> float4 { float4(.unpackUnorm4x8, x.node) }
public func unpackSnorm(_ x: uint) -> float4 { float4(.unpackSnorm4x8, x.node) }

// MARK: From pixel to pixel

/// How much a value changes to the next pixel on the right, to the next one below, and both together.
public func dfdx<V: FractionValue>(_ x: V) -> V { V(.dfdx, x.node) }
public func dfdy<V: FractionValue>(_ x: V) -> V { V(.dfdy, x.node) }
public func fwidth<V: FractionValue>(_ x: V) -> V { V(.fwidth, x.node) }

// MARK: Threads that go together

/// What the threads of a SIMD group have together. All of them have to come there.
public enum SIMDGroup {
    public static func sum<V: NumberValue>(_ x: V) -> V { V(.simdSum, x.node) }
    public static func product<V: NumberValue>(_ x: V) -> V { V(.simdProduct, x.node) }
    public static func min<V: NumberValue>(_ x: V) -> V { V(.simdMin, x.node) }
    public static func max<V: NumberValue>(_ x: V) -> V { V(.simdMax, x.node) }
    public static func and<V: IntegerValue>(_ x: V) -> V { V(.simdAnd, x.node) }
    public static func or<V: IntegerValue>(_ x: V) -> V { V(.simdOr, x.node) }
    /// The sum of those before this one, and with this one.
    public static func sumBefore<V: NumberValue>(_ x: V) -> V { V(.simdPrefixSum, x.node) }
    public static func sumUpTo<V: NumberValue>(_ x: V) -> V { V(.simdPrefixSumInclusive, x.node) }
    public static func first<V: NumberValue>(_ x: V) -> V { V(.simdBroadcastFirst, x.node) }
    /// What the thread on another lane has. There have to be as many lanes.
    public static func value<V: NumberValue>(of x: V, onLane lane: ushort) -> V { V(.simdShuffle, x.node, lane.node) }
    public static func any(_ x: bool) -> bool { bool(.simdAny, x.node) }
    public static func all(_ x: bool) -> bool { bool(.simdAll, x.node) }
}
