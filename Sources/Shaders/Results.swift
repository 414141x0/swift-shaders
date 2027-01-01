// Shaders/Results.swift
// What a shader gives: the colours of pixels, and what the corners of a triangle say to them.

public import ShaderIR

/// What a shader for pixels can give.
public protocol FragmentResult: Sendable { var outputs: [(Output, Node)] { get } }
extension Value: FragmentResult { public var outputs: [(Output, Node)] { [(.target(0), colour(node))] } }
extension Vector: FragmentResult { public var outputs: [(Output, Node)] { [(.target(0), colour(node))] } }
/// A colour with fewer than four numbers is opaque. Without that, nobody knows what becomes of it where colours are blended.
private func colour(_ n: Node) -> Node {
    let scalar = n.type.scalar, lanes = Int(n.type.lanes)
    guard scalar.isFloat, lanes < 4 else { return n }
    let one: UInt64 = switch scalar { case .half: UInt64(Float16(1).bitPattern); case .bfloat: UInt64(BFloat16(1).bitPattern); default: UInt64(Float(1).bitPattern) }
    var all = Node(known: ValueType(scalar, 4), [0, 0, 0, one])
    for i in 0..<lanes { all = Recording.add(.insert, all.type, all, lanes == 1 ? n : Recording.add(.extract, n.type.lane, n, x: i), x: i) }
    return all
}
/// Colours for several textures. What else a pixel can give is said behind them: `Targets(colour).depth(z, .farther).stencil(1)`.
public struct Targets: FragmentResult {
    public private(set) var outputs: [(Output, Node)]
    private init(_ colors: [Node], _ depth: float?) { outputs = colors.enumerated().map { (.target($0), Shaders.colour($1)) } + (depth.map { [(.depth(.any), $0.node)] } ?? []) }
    /// No colour at all: for shadows, or for what only stays on the tile.
    public init() { outputs = [] }
    public init<A: NumberValue>(_ a: A, depth: float? = nil) { self.init([a.node], depth) }
    public init<A: NumberValue, B: NumberValue>(_ a: A, _ b: B, depth: float? = nil) { self.init([a.node, b.node], depth) }
    public init<A: NumberValue, B: NumberValue, C: NumberValue>(_ a: A, _ b: B, _ c: C, depth: float? = nil) { self.init([a.node, b.node, c.node], depth) }
    public init<A: NumberValue, B: NumberValue, C: NumberValue, D: NumberValue>(_ a: A, _ b: B, _ c: C, _ d: D, depth: float? = nil) { self.init([a.node, b.node, c.node, d.node], depth) }

    private func with(_ o: Output, _ n: Node) -> Targets { precondition(!outputs.contains { $0.0 == o }, "a shader gives this once"); var t = self; t.outputs.append((o, n)); return t }
    /// One more colour, for target `n`.
    public func colour<C: NumberValue>(_ c: C, target n: Int) -> Targets { with(.target(n), Shaders.colour(c.node)) }
    /// A second colour for the first target, by which its blending can go.
    public func blending<C: NumberValue>(by c: C) -> Targets { with(.blend, Shaders.colour(c.node)) }
    /// How far away the pixel is. If it is never nearer, or never farther, than the triangle is there, the GPU can leave out more.
    public func depth(_ z: float, _ hint: DepthHint = .any) -> Targets { with(.depth(hint), z.node) }
    /// Which samples of the pixel are painted, one bit each.
    public func covering(_ samples: uint) -> Targets { with(.coverage, samples.node) }
    public func stencil(_ x: uint) -> Targets { with(.stencil, x.node) }
    /// Keeps something in the memory of the pixel, where shaders that come later find it (`kept`). It never leaves the tile.
    public func keeping<P: Parts>(_ p: P) -> Targets {
        Recording.setTile(of: P.self)
        var t = self
        for (n, x) in p.nodes.enumerated() { t.outputs.append((.ofTile(n), x)) }
        return t
    }
}

// MARK: From the corners to the pixels

/// What the corners of a triangle say to its pixels. Both shaders go through it in the same way, so they can't misunderstand each other.
public protocol Varyings: Sendable {
    init()
    mutating func visit(_ v: inout VaryingVisitor)
}
public struct VaryingVisitor {
    fileprivate let isReading: Bool, isOfTriangle: Bool
    fileprivate var number = 0, written: [Node] = [], others: [(Output, Node)] = [], clips = 0

    private mutating func next<V: ShaderValue>(_ x: inout V, _ blend: Blend) {
        if isReading { let n = number, isOfTriangle = isOfTriangle; x = V(node: Recording.node(V.shaderType) { $0.input(isOfTriangle ? .ofTriangle(n) : .varying(n, blend), V.shaderType) }) } else { written.append(x.node) }
        number += 1
    }
    /// Goes smoothly from one corner to the next, as it would be seen in space.
    /// - Parameter spot: Where in the pixel: in its middle, at its centroid, which is never outside of the triangle, or at each sample, for which the shader runs then.
    public mutating func smooth<V: FractionValue>(_ x: inout V, at spot: Spot = .center) { next(&x, Blend(.smooth, spot)) }
    /// The same on the screen, which is quicker to compute where nothing is near or far.
    public mutating func straight<V: FractionValue>(_ x: inout V, at spot: Spot = .center) { next(&x, Blend(.straight, spot)) }
    /// The shader for the pixels says by itself where in the pixel it wants it, or takes that of a corner.
    public mutating func open<V: FractionValue>(_ x: inout Between<V>) {
        if isReading { let n = number, t = between(V.shaderType, 0); x = Between(given: Recording.node(t) { $0.input(.varying(n, Blend(.smooth, isOpen: true)), t) }) } else { written.append(x.value.node) }
        number += 1
    }
    public mutating func corners<V: NumberValue>(_ x: inout OfCorners<V>) {
        if isReading { let n = number, t = between(V.shaderType, 1); x = OfCorners(given: Recording.node(t) { $0.input(.varying(n, Blend(.flat, isOpen: true)), t) }) } else { written.append(x.value.node) }
        number += 1
    }
    /// That of the first corner, for the whole triangle.
    public mutating func flat<V: NumberValue>(_ x: inout V) { next(&x, .flat) }
    /// How many pixels wide a point is, if points are drawn. Pixels don't get to know it: for them it is what it is at first.
    public mutating func pointSize(_ x: inout float) { other(.pointSize, x.node) }
    /// How far the corner is on the side that is seen: what is below zero is cut off. Up to eight of them.
    public mutating func clip(_ x: inout float) { other(.clip(clips), x.node); clips += 1 }
    /// Into which layer of the texture, and into which viewport, it is drawn. Pixels ask `FragmentInputs` for them.
    public mutating func layer(_ x: inout uint) { other(.layer, x.node) }
    public mutating func viewport(_ x: inout uint) { other(.viewport, x.node) }
    /// For the triangles of a mesh shader: whether one is left out, and the number that pixels get to know it by.
    public mutating func hidden(_ x: inout bool) { other(.isHidden, x.node) }
    public mutating func number(_ x: inout uint) { other(.number, x.node) }
    private mutating func other(_ o: Output, _ n: Node) { if !isReading { others.append((o, n)) } }
}
private func between(_ t: ValueType, _ detail: UInt8) -> ValueType { ValueType(form: .between, scalar: t.scalar, lanes: Int(t.lanes), detail: detail) }
/// A value of the corners that a shader for pixels can ask for anywhere in the pixel.
public struct Between<V: FractionValue>: Sendable {
    fileprivate let value: V, given: Node
    public init(_ x: V = V()) { value = x; given = .none }
    fileprivate init(given n: Node) { value = V(); given = n }
    private func at(_ s: Spot, _ more: Node = .none) -> V { V(.interpolate, given, more, x: Int(s.rawValue)) }
    public var center: V { at(.center) }
    public var centroid: V { at(.centroid) }
    /// So much beside the middle, from −0.5 to 0.5, and at one of the samples.
    public func beside(_ offset: float2) -> V { at(.offset, (offset + 0.5).node) }
    public func sample(_ n: uint) -> V { at(.sample, n.node) }
}
/// What each of the three corners has, without anything in between: with `nearness` a shader can mix them as it likes.
/// Only GPUs of the Apple 10 family and later can do it. For others, a shader reads the corners from memory by itself: it knows `triangle`.
public struct OfCorners<V: NumberValue>: Sendable {
    fileprivate let value: V, given: Node
    public init(_ x: V = V()) { value = x; given = .none }
    fileprivate init(given n: Node) { value = V(); given = n }
    public subscript(corner: Int) -> V { precondition(0..<3 ~= corner, "a triangle has three corners"); return V(.interpolate, given, x: 4 + corner) }
}
extension Varyings {
    /// What it is for the pixel that the shader is at.
    static func read(isOfTriangle: Bool = false) -> Self {
        var visitor = VaryingVisitor(isReading: true, isOfTriangle: isOfTriangle), v = Self()
        v.visit(&visitor)
        return v
    }
    /// Its values, one after the other, and what else it says.
    func written() -> (values: [Node], others: [(Output, Node)]) {
        var visitor = VaryingVisitor(isReading: false, isOfTriangle: false), v = self
        v.visit(&visitor)
        return (visitor.written, visitor.others)
    }
}
