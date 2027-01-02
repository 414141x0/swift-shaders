// ShaderRays/Rays.swift
// Rays that find out what they hit. Only what is asked about a hit is worked out: nobody has to say beforehand what that will be.

public import ShaderIR
public import Shaders

/// Something that goes from a place in a direction.
///
///     let hit = scene.nearest(Ray(from: eye, along: direction))
///     If(hit.isHit) { colour = shaded(hit.place, scene.isBlocked(Ray(from: at, to: sun))) }
public struct Ray: Sendable {
    public var origin: float3, direction: float3
    /// Nothing that is nearer or farther away counts. Distances are in steps of `direction`, which can have any length.
    public var near: float, far: float
    private(set) var mask: uint = 0xFF, time: float?
    var rules = RayRules()

    public init(from origin: float3, along direction: float3, near: float = 0, far: float = .infinity) { self.origin = origin; self.direction = direction; self.near = near; self.far = far }
    /// From one place to another. What is at the end doesn't count, so that a light isn't in its own way.
    public init(from a: float3, to b: float3, near: float = 0) { self.init(from: a, along: b - a, near: near, far: 0.9999) }

    public func at(_ distance: float) -> float3 { origin + direction * distance }

    /// Only sees instances whose mask has a bit in common with this one.
    public func seeing(_ mask: uint) -> Ray { var r = self; r.mask = mask; return r }
    /// Sees everything as it is at this time, if it was built with motion.
    public func at(time: float) -> Ray { var r = self; r.time = time; r.rules.hasTime = true; return r }
    /// Goes through triangles that are seen from this side.
    public func ignoring(_ side: RayRules.Side) -> Ray { var r = self; r.rules.unseenSide = side; return r }
    /// Goes through all of these.
    public func ignoring(_ kinds: RayRules.Kinds) -> Ray { var r = self; r.rules.unseen.formUnion(kinds); return r }
    /// Goes through what was built as opaque, or as open.
    public func ignoring(_ opacity: RayRules.Opacity) -> Ray { var r = self; r.rules.unseenOpacity = opacity; return r }
}

/// Whether rays go through one shape or through many, each at a place of its own.
public protocol RayLevel: Sendable { static var detail: UInt8 { get }; static var levels: Int { get } }
public enum OneShape: RayLevel { public static var detail: UInt8 { 0 }; public static var levels: Int { 1 } }
/// What only a scene has.
public protocol SceneLevel: RayLevel {}
public enum ManyShapes: SceneLevel { public static var detail: UInt8 { 1 }; public static var levels: Int { 1 } }
public enum Nested<let most: Int>: SceneLevel { public static var detail: UInt8 { 1 }; public static var levels: Int { most } }

/// Triangles, boxes or curves that the GPU has put in order, so that a ray finds them quickly.
public typealias RayShape = RayTarget<OneShape>
/// Many shapes, each at a place of its own, and some of them many times.
public typealias RayScene = RayTarget<ManyShapes>
/// A scene that is made of scenes: a town of houses of rooms. `levels` is how many instances there are at most on the way to a shape, from 2 to 15.
public typealias RaySceneOfScenes<let levels: Int> = RayTarget<Nested<levels>>

/// What rays can hit: a `RayShape` or a `RayScene`.
public struct RayTarget<Level: RayLevel>: ShaderHandle {
    let node: Node
    private var rules = RayRules()
    public static var handleType: ValueType { ValueType(form: .scene, detail: Level.detail) }
    public init(handle: Node) { node = handle; precondition(1...15 ~= Level.levels, "a way has up to 15 instances"); rules.levels = UInt32(Level.levels) }

    // MARK: What is known about it

    /// Says what is in it, if it isn't triangles and boxes. Curves are only found if they are said, and it is quicker if there is nothing but triangles.
    public func made(of kinds: RayRules.Kinds) -> Self { var t = self; t.rules.has = kinds; return t }
    /// Takes everything as opaque, or as open, no matter how it was built. What is open is asked about: see `nearest(_:asking:)`.
    public func taken(as opacity: RayRules.Opacity) -> Self { var t = self; t.rules.opacity = opacity; return t }
    /// The front of a triangle is where its corners go against the clock. Without that, it is where they go with it.
    public var counterclockwise: Self { var t = self; t.rules.isFrontCounterclockwise = true; return t }

    // MARK: Questions

    /// What the ray hits first. Boxes aren't hit by themselves: what is in them has to be asked.
    public func nearest(_ ray: Ray) -> RayHit<Level> { RayHit(node: follow(.trace, ray, endsAnywhere: false), hasCurves: false, ray: ray) }
    /// Whether anything is in the way. That is quicker than to find the nearest.
    public func isBlocked(_ ray: Ray) -> bool { RayHit<Level>(node: follow(.trace, ray, endsAnywhere: true), hasCurves: false, ray: ray).isHit }

    /// The same, but the program decides about what is open and what is in a box. `candidate` is asked for each of them, in no order, and takes it or doesn't.
    /// It can use and change everything that is around it, except for memory of the thread or of its group if the ray sees things at a time (`Ray.at(time:)`).
    ///
    ///     let hit = scene.nearest(ray) { candidate in
    ///         If(leaves.sample(place(candidate)).a > 0.5) { candidate.accept() }
    ///     }
    public func nearest(_ ray: Ray, asking candidate: (RayCandidate<Level>) -> Void) -> RayHit<Level> { ask(ray, false, candidate) }
    public func isBlocked(_ ray: Ray, asking candidate: (RayCandidate<Level>) -> Void) -> bool { ask(ray, true, candidate).isHit }

    private func rules(_ ray: Ray, _ endsAnywhere: Bool) -> RayRules {
        var all = rules
        all.hasTime = ray.rules.hasTime; all.unseen = ray.rules.unseen; all.unseenSide = ray.rules.unseenSide; all.unseenOpacity = ray.rules.unseenOpacity; all.endsAnywhere = endsAnywhere
        return all
    }
    private func follow(_ op: Op, _ ray: Ray, endsAnywhere: Bool) -> Node {
        Recording.add(op, ValueType(form: op == .trace ? .hit : .search), node, uint(rules(ray, endsAnywhere).bits).node, many: [ray.origin.node, ray.direction.node, ray.near.node, ray.far.node, ray.mask.node, (ray.time ?? 0).node])
    }
    private func ask(_ ray: Ray, _ endsAnywhere: Bool, _ candidate: (RayCandidate<Level>) -> Void) -> RayHit<Level> {
        let search = follow(.search, ray, endsAnywhere: endsAnywhere), hasCurves = rules.has.contains(.curves)
        While(bool(.step, search)) { candidate(RayCandidate(node: search, hasCurves: hasCurves, ray: ray)) }
        return RayHit(node: search, hasCurves: hasCurves, ray: ray)
    }
}
extension RayTarget where Level: SceneLevel {
    /// How many shapes there are.
    public var count: uint { uint(.sceneCount, node) }
    /// One of them by itself, as it was built: not where the scene has it. If there is no such one, it is the last.
    public func shape(_ i: uint) -> RayShape where Level == ManyShapes { RayShape(handle: Recording.add(.sceneShape, RayShape.handleType, node, i.upTo(count - 1).node)) }
    /// None of them was moved or turned. That makes it quicker.
    public var inPlace: Self { var t = self; t.rules.isInPlace = true; return t }
}

// MARK: What was found

/// Whether something was hit in the end, or is asked about on the way.
public protocol RayRole: Sendable { static var isCandidate: Bool { get } }
public enum Taken: RayRole { public static var isCandidate: Bool { false } }
public enum Asked: RayRole { public static var isCandidate: Bool { true } }

/// What a ray has hit. If it has hit nothing, everything else about it means nothing.
public typealias RayHit<Level: RayLevel> = RayMeeting<Level, Taken>
/// Something open, or a box, that a ray meets on its way.
public typealias RayCandidate<Level: RayLevel> = RayMeeting<Level, Asked>

/// Where a ray and a thing meet: a `RayHit` or a `RayCandidate`.
public struct RayMeeting<Level: RayLevel, Role: RayRole>: Sendable {
    let node: Node, hasCurves: Bool
    public let ray: Ray
    fileprivate func fact<V: ShaderValue>(_ f: RayFact) -> V { V(.rayFact, node, x: Int(f.rawValue), y: Role.isCandidate ? 1 : 0) }

    /// What it is.
    public var isTriangle: bool { fact(.kind) as uint == 1 }
    public var isBox: bool { fact(.kind) as uint == 2 }
    public var isCurve: bool { fact(.kind) as uint == 3 }
    /// Which triangle, box or curve of its geometry it is, and which geometry of its shape.
    public var primitive: uint { fact(.primitive) }
    public var geometry: uint { fact(.geometry) }
    /// How near it is to each corner of the triangle: 1 is at the corner, 0 on the opposite side, and all three are 1 together.
    public var nearness: float3 { let c: float2 = fact(.place); return float3(1 - c.x - c.y, c) }
    /// Whether the front of the triangle is seen.
    public var isFront: bool { fact(.isFront) }
    /// Where on a curve it is, from 0 to 1.
    public var alongCurve: float { fact(.alongCurve) }
    /// What the host has given each triangle, box or curve along. It has to have done so, and something has to be hit.
    public func data<T>(of type: T.Type = T.self) -> Element<T> {
        let p = Recording.add(.rayFact, .pointer(to: ValueType(.uint8), in: .device), node, x: Int(RayFact.data.rawValue), y: Role.isCandidate ? 1 : 0)
        return Reads<T>(memory: Memory(pointer: p, count: 1, stride: MemoryLayout<T>.stride))[0 as uint] as Element<T>
    }
}
extension RayMeeting {
    fileprivate func number(_ f: RayFact, _ level: uint) -> uint { uint(.rayFact, node, level.node, x: Int(f.rawValue), y: Role.isCandidate ? 1 : 0) }
}
extension RayMeeting {
    /// On which way through the scenes the shape is: how many instances there are, which ones, and the numbers that the host gave them.
    public func depth<let most: Int>() -> uint where Level == Nested<most> { fact(.depth) }
    public func instance<let most: Int>(at level: uint) -> uint where Level == Nested<most> { number(.instance, level.upTo(uint(most - 1))) }
    public func label<let most: Int>(at level: uint) -> uint where Level == Nested<most> { number(.label, level.upTo(uint(most - 1))) }
}
extension RayMeeting where Level: SceneLevel {
    /// From the world to the shape as it was built, and back.
    public var toShape: float4x3 { matrix(.toObject0) }
    public var toWorld: float4x3 { matrix(.toWorld0) }
    private func matrix(_ first: RayFact) -> float4x3 { float4x3(columns: (0..<4).map { fact(RayFact(rawValue: first.rawValue + $0) ?? first) }) }
}
extension RayMeeting where Level == ManyShapes {
    /// Which of the shapes in the scene it is, and the number that the host gave it.
    public var instance: uint { fact(.instance) }
    public var label: uint { fact(.label) }
}
extension RayMeeting where Role == Taken {
    public var isHit: bool { fact(.kind) as uint != 0 }
    public var distance: float { fact(.distance) }
    /// Where in the world it is.
    public var place: float3 { ray.at(distance) }
}
extension RayMeeting where Role == Asked {
    /// How far away the triangle or the curve is. A box doesn't know that: it only is in the way.
    public var distance: float { hasCurves ? select(isCurve, fact(.curveDistance), fact(.distance)) : fact(.distance) }
    /// Whether a box was built as open.
    public var isOpen: bool { fact(.isOpen) }
    /// Where the ray begins and where it goes as the shape sees it, which may have been moved and turned.
    public var origin: float3 { fact(.origin) }
    public var direction: float3 { fact(.direction) }

    /// Takes the triangle or the curve. Nothing that is farther away is asked about then.
    public func accept() {
        If(isTriangle) { answer(.triangle) }
        if hasCurves { If(isCurve) { answer(.curve) } }
    }
    /// Takes what is in the box, at this distance. If that isn't on the ray, or if something nearer was taken already, it doesn't count.
    public func accept(at distance: float) {
        let taken = RayHit<Level>(node: node, hasCurves: hasCurves, ray: ray), far = select(taken.isHit, taken.distance, ray.far)
        If(isBox && distance >= ray.near && distance <= far) { answer(.box, distance.node) }
    }
    /// Asks about nothing else. What was taken so far is the result, and what is opaque and nearer, if something moves.
    public func stop() { answer(.stop) }
    private func answer(_ a: RayAnswer, _ b: Node = .none) { Recording.add(.answer, .nothing, node, b, x: Int(a.rawValue)) }
}
