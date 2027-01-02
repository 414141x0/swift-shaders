// Shaders/Special.swift
// Functions that a GPU doesn't have: of normal distributions, and of numbers that are close to one. They are made of steps like everything else, so they have slopes too.
// All are right to within four steps of the last digit of a `float`, and that is also what they are worked out in.

import ShaderIR

/// exp(x) - 1, which is still exact if x is small and the exponential is almost one.
public func expm1<V: FractionValue>(_ x: V) -> V { inFloats(x) { x in
    // The series, which is short where the difference would lose digits.
    typealias S = V.Slope
    let few = (2...9).reversed().reduce(S(number: 1)) { S(number: 1) + $0 * (x * S(number: 1 / Double($1))) }
    return choose(abs(x) < S(number: 0.5), x + x * (few - S(number: 1)), exp(x) - S(number: 1))
} }
/// log(1 + x), which is still exact if x is small.
public func log1p<V: FractionValue>(_ x: V) -> V { inFloats(x) { x in
    // 2 · atanh(x / (2 + x)), whose series gets small quickly.
    typealias S = V.Slope
    let s = x / (S(number: 2) + x), z = s * s, few = stride(from: 9.0, through: 3, by: -2).reduce(S()) { ($0 + S(number: 2 / $1)) * z }
    return choose(abs(x) < S(number: 0.4), s * (S(number: 2) + few), log(S(number: 1) + x))
} }
/// The logarithm of exp(a) + exp(b), without making either of them. So it is how probabilities are added of which one has the logarithms.
public func logAddExp<V: FractionValue>(_ a: V, _ b: V) -> V {
    // Two that are ∞ have no difference, and of two that are the same each has a half of the slope.
    choose(a == b, (a + b) * V(number: 0.5) + V(number: 0.6931471805599453), max(a, b) + log1p(exp(-abs(a - b))))
}
/// How much of a normal distribution is nearer to its middle than x · √2 of its width: from -1 to 1.
public func erf<V: FractionValue>(_ x: V) -> V { inFloats(x) { x in let y = abs(x); return choose(y < V.Slope(number: 1), nearMiddle(x), withSign(V.Slope(number: 1) - far(y), of: x)) } }
/// 1 - erf(x), which is still exact where erf(x) is almost one: up to 9, where it gets too small for a `float`.
public func erfc<V: FractionValue>(_ x: V) -> V { inFloats(x) { x in
    let y = abs(x), tail = far(y)
    return choose(y < V.Slope(number: 1), V.Slope(number: 1) - nearMiddle(x), choose(x < V.Slope(), V.Slope(number: 2) - tail, tail))
} }
/// The x whose ``erf(_:)`` is `y`: ∞ for 1, and no number beyond that.
///
///     let normal = inverseErf(2 * uniform - 1) * 1.4142135         // a number between 0 and 1 becomes one of a normal distribution
public func inverseErf<V: FractionValue>(_ y: V) -> V { inFloats(y) { y in
    typealias S = V.Slope
    let w = -log((S(number: 1) - y) * (S(number: 1) + y))
    let middle = polynomial(w - S(number: 2.5), [1.5014094, 0.24664028, -0.004177387, -0.0012527419, 0.00021834444, -4.9633513e-06, -3.462705e-06, 4.661714e-07, 2.3232673e-08, -8.791109e-09])
    let edge = polynomial(sqrt(w) - S(number: 3), [2.832977, 1.0016742, 0.009435037, -0.0076262457, 0.005765547, -0.0036565347, 0.0012922351, 8.2512364e-05, -0.00015977037])
    return choose(abs(y) == S(number: 1), withSign(S(number: .infinity), of: y), y * choose(w < S(number: 5), middle, edge))
} }

/// The error function up to one, and what is missing to one from there on.
private func nearMiddle<S: FractionValue>(_ x: S) -> S { x * polynomial(x * x, [1.1283791, -0.37612325, 0.1128018, -0.02671131, 0.0049175494, -0.0005631415]) }
private func far<S: FractionValue>(_ x: S) -> S {
    // A square is exact if it has few digits. What is missing of it is small, and comes as a factor.
    let x = min(x, S(number: 10)), y = rint(x * S(number: 16)) * S(number: 0.0625), two = S(number: 2)
    let slow = polynomial((x - two) / (x + two), [1.2769784, -0.09276381, -0.16603017, 0.1640503, -0.054225955, -0.008012982, 0.0087676635, 0.0011003218, -0.0015099406])
    return exp(-(y * y)) * exp((y - x) * (y + x)) * slow / (S(number: 1) + two * x)
}
private func polynomial<S: FractionValue>(_ x: S, _ c: [Double]) -> S { c.dropLast().reversed().reduce(S(number: c[c.count - 1])) { fma($0, x, S(number: $1)) } }
private func choose<V: FractionValue>(_ condition: V.Truth, _ yes: V, _ no: V) -> V { V(.select, yes.node, no.node, condition.node) }
/// Where `copysign` looks at the bits, which have no slope.
private func withSign<S: FractionValue>(_ x: S, of y: S) -> S { choose(y < S(), -x, x) }
/// Works something out in `float`, in the order in which it is written.
private func inFloats<V: FractionValue>(_ x: V, _ body: (V.Slope) -> V.Slope) -> V {
    func cast<A: ShaderValue, B: ShaderValue>(_ a: A) -> B { B(node: A.shaderType == B.shaderType ? a.node : Recording.add(.convert, B.shaderType, a.node)) }
    return cast(precisely { body(cast(x)) })
}
