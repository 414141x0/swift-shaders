// Shaders/Functions.swift
// The functions for numbers with a fraction. Those for whole numbers are in Integers.swift, those of several threads in Groups.swift.

import ShaderIR

extension ShaderValue {
    init(_ f: Function, _ a: Node, _ b: Node = .none, _ c: Node = .none) { self.init(.call, a, b, c, function: f) }
}

// MARK: Numbers with a fraction

/// The quick one, as all of these are. It is right to seven digits on newer GPUs, and to four on those before M3 and A17 Pro, or three with 16 bits. Where that isn't enough, write `precisely { sin(x) }`.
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
public func asinh<V: FractionValue>(_ x: V) -> V { V(.asinh, x.node) }
public func acosh<V: FractionValue>(_ x: V) -> V { V(.acosh, x.node) }
public func atanh<V: FractionValue>(_ x: V) -> V { V(.atanh, x.node) }
/// The same of x · π, which stays exact for large numbers.
public func sinpi<V: FractionValue>(_ x: V) -> V { V(.sinpi, x.node) }
public func cospi<V: FractionValue>(_ x: V) -> V { V(.cospi, x.node) }
public func tanpi<V: FractionValue>(_ x: V) -> V { V(.tanpi, x.node) }
/// The sine and the cosine, which cost little more together than one of them.
public func sincos<V: FractionValue>(_ x: V) -> (sin: V, cos: V) {
    let room = aside(V.shaderType), sine = V(.sincos, x.node, room)
    return (sine, V(.load, room, sine.node))
}
/// x to the power of y for an x that isn't below zero, which is quicker than `pow`.
public func powr<V: FractionValue>(_ x: V, _ y: V) -> V { V(.powr, x.node, y.node) }
/// How much more `x` is than `y`, if it is.
public func fdim<V: FractionValue>(_ x: V, _ y: V) -> V { max(x - y, V()) }
/// The whole part, and what is behind the point. Both have the sign of `x`.
public func modf<V: FractionValue>(_ x: V) -> (whole: V, fraction: V) { let w = trunc(x); return (w, x - w) }
/// A number from 0.5 to 1, and the power of two that makes `x` of it. `ldexp` puts them together again.
public func frexp<V: FractionValue>(_ x: V) -> (fraction: V, exponent: V.Whole) {
    let room = aside(V.Whole.shaderType), f = V(.frexp, x.node, room)
    return (f, V.Whole(.load, room, f.node))
}
public func ldexp<V: FractionValue>(_ x: V, _ exponent: V.Whole) -> V { V(.ldexp, x.node, exponent.node) }
/// The whole part of the logarithm to the base of two.
public func ilogb<V: FractionValue>(_ x: V) -> V.Whole { V.Whole(.ilogb, x.node) }
/// The next number that there is, on the way from `x` to `y`.
public func nextafter<V: FractionValue>(_ x: V, _ y: V) -> V { V(.nextafter, x.node, y.node) }
private func aside(_ type: ValueType) -> Node { Recording.add(.room, .pointer(to: type, in: .thread), x: 1) }

/// Whether it isn't a number, whether it is ∞ or −∞, and whether it is neither.
public func isNaN<V: FractionValue>(_ x: V) -> V.Truth { precisely { x != x } }
public func isInfinite<V: FractionValue>(_ x: V) -> V.Truth { precisely { abs(x) == V(number: .infinity) } }
public func isFinite<V: FractionValue>(_ x: V) -> V.Truth { precisely { abs(x) < V(number: .infinity) } }
/// The number `x` with the sign of `y`. It looks at the bits, so it also tells −0 from 0.
public func copysign<V: FractionValue>(_ x: V, _ y: V) -> V { V(node: bits(V.shaderType) { t, top in
    Recording.add(.or, t, Recording.add(.and, t, Recording.add(.reinterpret, t, x.node), Node(every: t, top - 1)), Recording.add(.and, t, Recording.add(.reinterpret, t, y.node), Node(every: t, top)))
}) }
/// Whether the sign is a minus, even that of −0.
public func signbit<V: FractionValue>(_ x: V) -> V.Truth {
    let t = whole(V.shaderType)
    return V.Truth(.notEqual, Recording.add(.and, t, Recording.add(.reinterpret, t, x.node), Node(every: t, top(t))), Node(every: t, 0))
}
private func whole(_ t: ValueType) -> ValueType { ValueType(t.scalar.byteCount == 2 ? .uint16 : .uint32, Int(t.lanes)) }
private func top(_ t: ValueType) -> UInt64 { t.scalar.mask / 2 + 1 }
/// Does something with the bits of numbers of type `t`, and gives them back as such. The second argument is the bit of the sign.
private func bits(_ t: ValueType, _ body: (ValueType, UInt64) -> Node) -> Node { let w = whole(t); return Recording.add(.reinterpret, t, body(w, top(w))) }
extension Node { init(every type: ValueType, _ bits: UInt64) { self.init(known: type, SIMD4(repeating: bits)) } }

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
/// The least, the one in the middle and the largest of three.
public func min<V: NumberValue>(_ a: V, _ b: V, _ c: V) -> V { V(.min3, a.node, b.node, c.node) }
public func median<V: NumberValue>(_ a: V, _ b: V, _ c: V) -> V { V(.median3, a.node, b.node, c.node) }
public func max<V: NumberValue>(_ a: V, _ b: V, _ c: V) -> V { V(.max3, a.node, b.node, c.node) }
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
/// The square of a length, which needs no root.
public func lengthSquared<V: FractionValue & VectorValue>(_ v: V) -> V.Single { dot(v, v) }
public func distanceSquared<V: FractionValue & VectorValue>(_ a: V, _ b: V) -> V.Single { lengthSquared(a - b) }
/// How light goes on behind a surface. `eta` is how dense the side is that it comes from, divided by how dense the other is. It is zero if none goes through.
public func refract<V: FractionValue & VectorValue>(_ v: V, _ n: V, eta: V.Single) -> V where V.Single: FractionValue, V.Single.Truth == bool {
    let c = dot(n, v), one = V.Single(number: 1), k = one - eta * eta * (one - c * c)
    return select(k < V.Single(), V(), v * eta - n * (eta * c + sqrt(max(k, V.Single()))))
}
/// `n`, turned to the side that `v` comes from, as `reference` says.
public func faceforward<V: FractionValue & VectorValue>(_ n: V, _ v: V, _ reference: V) -> V where V.Single.Truth == bool { select(dot(v, reference) < V.Single(), n, -n) }
public func cross<S: HostFraction>(_ a: Vector<SIMD3<S>>, _ b: Vector<SIMD3<S>>) -> Vector<SIMD3<S>> {
    Vector<SIMD3<S>>(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)
}
public func any<Count>(_ v: Flags<Count>) -> bool { bool(.any, v.node) }
public func all<Count>(_ v: Flags<Count>) -> bool { bool(.all, v.node) }

// MARK: From pixel to pixel

/// How much a value changes to the next pixel on the right, to the next one below, and both together.
public func dfdx<V: FractionValue>(_ x: V) -> V { V(.dfdx, x.node) }
public func dfdy<V: FractionValue>(_ x: V) -> V { V(.dfdy, x.node) }
public func fwidth<V: FractionValue>(_ x: V) -> V { V(.fwidth, x.node) }
