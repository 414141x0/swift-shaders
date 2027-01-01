// Shaders/Lanes.swift
// Vectors, and the numbers in them.

import ShaderIR

extension ShaderValue {
    /// Lanes of `a`, and from 8 on of `b`, in an order of four bits each.
    fileprivate init(_ order: Int, of a: Node, _ b: Node? = nil) {
        if a.isKnown, b?.isKnown ?? true {
            var bits = SIMD4<UInt64>.zero
            for i in 0..<Int(Self.shaderType.lanes) { let n = order >> (4 * i) & 15; bits[i] = n < 8 ? a.bits[n] : (b ?? a).bits[n - 8] }
            self.init(node: Node(known: Self.shaderType, bits))
        } else { self.init(.shuffle, a, b ?? .none, x: order) }
    }
}

extension VectorValue {
    fileprivate static var count: Int { Int(shaderType.lanes) }

    /// The same number in every lane.
    public init(repeating x: Single) {
        if x.node.isKnown { self.init(node: Node(known: Self.shaderType, SIMD4(repeating: x.node.bits.x))) } else { self.init(.splat, x.node) }
    }
    init(lanes: [Single]) {
        precondition(lanes.count == Self.count, "a vector has as many lanes as its type says")
        var bits = SIMD4<UInt64>.zero
        for i in lanes.indices where lanes[i].node.isKnown { bits[i] = lanes[i].node.bits.x }
        self.init(node: Node(known: Self.shaderType, bits))
        for i in lanes.indices where !lanes[i].node.isKnown { self = Self(.insert, node, lanes[i].node, x: i) }
    }
    public subscript(i: Int) -> Single {
        get {
            precondition(i >= 0 && i < Self.count, "there is no such lane")
            return node.isKnown ? Single(node: Node(known: Single.shaderType, [node.bits[i], 0, 0, 0])) : Single(.extract, node, x: i)
        }
        set { precondition(i >= 0 && i < Self.count, "there is no such lane"); self = Self(.insert, node, newValue.node, x: i) }
    }
    /// The lane that the GPU says. If there is no such lane, it is the last one.
    public subscript(i: uint) -> Single {
        get { Single(.extract, node, min(i, uint(Self.count - 1)).node) }
        set { self = Self(.insert, node, newValue.node, min(i, uint(Self.count - 1)).node) }
    }
    public var x: Single { get { self[0] } set { self[0] = newValue } }
    public var y: Single { get { self[1] } set { self[1] = newValue } }
    public var r: Single { get { self[0] } set { self[0] = newValue } }
    public var g: Single { get { self[1] } set { self[1] = newValue } }
}
extension ThreeLanes {
    public var z: Single { get { self[2] } set { self[2] = newValue } }
    public var b: Single { get { self[2] } set { self[2] = newValue } }
}
extension FourLanes {
    public var w: Single { get { self[3] } set { self[3] = newValue } }
    public var a: Single { get { self[3] } set { self[3] = newValue } }
}
extension Vector: ThreeLanes where T: HostThree {}
extension Vector: FourLanes where T: HostFour {}
public protocol HostThree: HostVector {}
public protocol HostFour: HostThree {}
extension SIMD3: HostThree where Scalar: HostNumber {}
extension SIMD4: HostThree, HostFour where Scalar: HostNumber {}

// MARK: Several lanes

extension Vector {
    public typealias Two = Vector<SIMD2<T.Scalar>>
    public typealias Three = Vector<SIMD3<T.Scalar>>

    /// Itself with other numbers from lane `first` on.
    private func with(_ v: Node, from first: Int) -> Vector { with(v, at: Array(first..<first + Int(v.lanes))) }
    /// Itself with other numbers in some lanes, in the order of these.
    private func with(_ v: Node, at lanes: [Int]) -> Vector {
        var order = 0x3210 & (1 << (4 * Self.count) - 1)
        for (k, i) in lanes.enumerated() {
            precondition(i >= 0 && i < Self.count && !lanes[..<k].contains(i), "each of the lanes is there, and is said once")
            order = order & ~(15 << (4 * i)) | (8 + k) << (4 * i)
        }
        // A shuffle takes two of the same width.
        return Vector(order, of: node, Vector(lanes.count == 2 ? 0x1010 : 0x3210, of: v).node)
    }
    private static func order(_ lanes: [Int]) -> Int {
        lanes.indices.reduce(0) { o, i in precondition(lanes[i] >= 0 && lanes[i] < count, "there is no such lane"); return o | lanes[i] << (4 * i) }
    }
    /// Any lanes in any order: `v[1, 2, 3, 0]`. The usual ones have names.
    public subscript(a: Int, b: Int) -> Two { get { Two(Self.order([a, b]), of: node) } set { self = with(newValue.node, at: [a, b]) } }
    public subscript(a: Int, b: Int, c: Int) -> Three { get { Three(Self.order([a, b, c]), of: node) } set { self = with(newValue.node, at: [a, b, c]) } }
    public subscript(a: Int, b: Int, c: Int, d: Int) -> Vector<SIMD4<T.Scalar>> { get { Vector<SIMD4<T.Scalar>>(Self.order([a, b, c, d]), of: node) } set { self = with(newValue.node, at: [a, b, c, d]) } }

    public var xy: Two { get { Two(0x10, of: node) } set { self = with(newValue.node, from: 0) } }
    public var yx: Two { Two(0x01, of: node) }
    public var xx: Two { Two(0x00, of: node) }
    public var yy: Two { Two(0x11, of: node) }
    public var xyy: Three { Three(0x110, of: node) }
}
extension Vector where T: HostThree {
    public var yz: Two { get { Two(0x21, of: node) } set { self = with(newValue.node, from: 1) } }
    public var xz: Two { Two(0x20, of: node) }
    public var xyz: Three { get { Three(0x210, of: node) } set { self = with(newValue.node, from: 0) } }
    public var rgb: Three { get { xyz } set { xyz = newValue } }
}
extension Vector where T: HostFour {
    public var zw: Two { get { Two(0x32, of: node) } set { self = with(newValue.node, from: 2) } }
    public var xw: Two { Two(0x30, of: node) }
}
extension Node { fileprivate var lanes: UInt8 { type.lanes } }

// MARK: Put together

extension Vector {
    public init(_ x: Single) { self.init(repeating: x) }
    public init<S>(_ x: Value<S>, _ y: Value<S>) where T == SIMD2<S> { self.init(lanes: [x, y]) }
    public init<S>(_ x: Value<S>, _ y: Value<S>, _ z: Value<S>) where T == SIMD3<S> { self.init(lanes: [x, y, z]) }
    public init<S>(_ xy: Vector<SIMD2<S>>, _ z: Value<S>) where T == SIMD3<S> { self.init(lanes: [xy.x, xy.y, z]) }
    public init<S>(_ x: Value<S>, _ yz: Vector<SIMD2<S>>) where T == SIMD3<S> { self.init(lanes: [x, yz.x, yz.y]) }
    public init<S>(_ x: Value<S>, _ y: Value<S>, _ z: Value<S>, _ w: Value<S>) where T == SIMD4<S> { self.init(lanes: [x, y, z, w]) }
    public init<S>(_ x: Value<S>, _ yz: Vector<SIMD2<S>>, _ w: Value<S>) where T == SIMD4<S> { self.init(lanes: [x, yz.x, yz.y, w]) }
    public init<S>(_ x: Value<S>, _ y: Value<S>, _ zw: Vector<SIMD2<S>>) where T == SIMD4<S> { self.init(lanes: [x, y, zw.x, zw.y]) }
    public init<S>(_ x: Value<S>, _ yzw: Vector<SIMD3<S>>) where T == SIMD4<S> { self.init(lanes: [x, yzw.x, yzw.y, yzw.z]) }
    public init<S>(_ xy: Vector<SIMD2<S>>, _ zw: Vector<SIMD2<S>>) where T == SIMD4<S> { self.init(0x9810, of: xy.node, zw.node) }
    public init<S>(_ xy: Vector<SIMD2<S>>, _ z: Value<S>, _ w: Value<S>) where T == SIMD4<S> { self.init(lanes: [xy.x, xy.y, z, w]) }
    public init<S>(_ xyz: Vector<SIMD3<S>>, _ w: Value<S>) where T == SIMD4<S> { self.init(0x2210, of: xyz.node); self[3] = w }
}

// MARK: The same number as another type

extension Value where T: HostNumber {
    public init<U: HostNumber>(_ x: Value<U>) { self.init(.convert, x.node) }
    /// 1 if it is so, else 0.
    public init(_ x: bool) { self.init(.convert, x.node) }
}
extension Vector {
    public init<S, U>(_ v: Vector<SIMD2<U>>) where T == SIMD2<S> { self.init(.convert, v.node) }
    public init<S, U>(_ v: Vector<SIMD3<U>>) where T == SIMD3<S> { self.init(.convert, v.node) }
    public init<S, U>(_ v: Vector<SIMD4<U>>) where T == SIMD4<S> { self.init(.convert, v.node) }
    /// 1 in each lane where it is so, else 0.
    public init(_ f: Flags<T.Truth>) { self.init(.convert, f.node) }
}
extension NumberValue {
    /// The same bits as another type.
    public init<V: NumberValue>(bitsOf v: V) {
        precondition(Self.shaderType.byteCount == V.shaderType.byteCount, "only types of the same size have the same bits")
        self.init(.reinterpret, v.node)
    }
}
