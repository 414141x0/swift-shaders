// Shaders/Textures.swift
// Textures are put together from a few parts: how their pixels lie (`Flat`, `Cube` …), what there is of each (colours or a depth), and whether there are several of them (`Layers`).

public import ShaderIR

// MARK: Parts

/// How the pixels of a texture lie.
public protocol TextureForm: Sendable {
    /// Where one looks at it, which pixel one means, how far one is beside it, and how large it is.
    associatedtype Place: FractionValue
    associatedtype Pixel: PixelPlace
    associatedtype Size: IntegerValue
    static var form: TextureShape.Form { get }
}
public enum Line: TextureForm { public typealias Place = float; public typealias Pixel = uint; public typealias Size = uint; public static var form: TextureShape.Form { .line } }
public enum Flat: TextureForm { public typealias Place = float2; public typealias Pixel = uint2; public typealias Size = uint2; public static var form: TextureShape.Form { .flat } }
public enum Cube: TextureForm { public typealias Place = float3; public typealias Pixel = CubePixel; public typealias Size = uint2; public static var form: TextureShape.Form { .cube } }
public enum Volume: TextureForm { public typealias Place = float3; public typealias Pixel = uint3; public typealias Size = uint3; public static var form: TextureShape.Form { .volume } }

/// Which pixel one means.
public protocol PixelPlace: Sendable { var pixel: Node { get }; var side: Node? { get } }
extension PixelPlace where Self: ShaderValue { public var pixel: Node { node }; public var side: Node? { nil } }
extension Value: PixelPlace where T == UInt32 {}
extension Vector: PixelPlace where T.Scalar == UInt32 {}
/// A pixel on one of the six sides of a cube: right, left, above, below, before and behind.
public struct CubePixel: PixelPlace {
    public let pixel: Node, side: Node?
    public init(_ pixel: uint2, side: uint) { self.pixel = pixel.node; self.side = side.node }
}

/// What there is of each pixel: four numbers of a colour, or how far away something is.
public protocol Texel: Sendable {
    associatedtype Number: HostNumber
    associatedtype Value: ShaderValue
    static var isDepth: Bool { get }
}
public enum Colors<T: HostNumber>: Texel { public typealias Number = T; public typealias Value = Vector<SIMD4<T>>; public static var isDepth: Bool { false } }
public enum Depth: Texel { public typealias Number = Float; public typealias Value = float; public static var isDepth: Bool { true } }

/// A texture of any kind, to look at or to paint on.
public protocol TextureView: ShaderHandle {
    static var shape: TextureShape { get }
    static var number: Scalar { get }
    static var access: TextureAccess { get }
    init(_ look: Glance)
}
extension TextureView {
    public static var handleType: ValueType { .texture(shape, of: number, access) }
    public init(handle: Node) { self.init(Glance(node: handle)) }
}

// MARK: Layers

/// Several textures of one size, one on top of the other: `layers[2].sample(place)`.
public struct Layers<View: TextureView>: ShaderHandle {
    let glance: Glance
    public static var handleType: ValueType { .texture(View.shape.layered, of: View.number, View.access) }
    public init(handle: Node) { glance = Glance(node: handle) }
    public var count: uint { glance.fact(.layers) }
    /// If there is no such layer, looks take the last one. A single pixel of it is 0, as one beyond the edge is, and nothing is written.
    public subscript(i: uint) -> View { var g = glance; g.layer = i; return View(g) }
}
extension Layers { public subscript(i: Int) -> View { self[uint(i)] } }

/// A texture, and how one looks at it.
public struct Glance: Sendable {
    let node: Node
    var layer: uint?, offset: Node?, least: float?, isCoherent = false, isClamped = false, rounding = Rounding.usual
    init(node: Node) { self.node = node }
    private var shape: TextureShape { node.type.shape }

    func look<V: ShaderValue>(_ look: Look, _ s: Sampler, _ place: Node, _ more: [Node], against: Node = .none) -> V {
        let none = uint(0).node, beside = offset ?? none
        var look = look, more = more, least = least
        // Only pixels know how far it is to the next one, so elsewhere it is the largest level. Where a level is said, the least one is a part of it.
        if look == .fitting || look == .bias, Recording.with({ $0.program.stage != .fragment }) { look = .level }
        if look == .level, let l = least { more = [max(float(node: more[0]), l).node]; least = nil }
        return V(node: Recording.add(.sample, V.shaderType, node, uint(look.rawValue).node, against, many: [s.node, place, layer?.node ?? none, beside, (least ?? 0).node] + more))
    }
    func read<V: ShaderValue>(_ p: some PixelPlace, level: uint, _ pair: PixelPair? = nil) -> V {
        let none = uint(0).node, edge = isClamped ? Sampler(.nearest, .clamp, inPixels: true).node : none
        return V(node: Recording.add(.readTexture, V.shaderType, node, isCoherent ? uint(1).node : .none, pair.map { uint($0.rawValue).node } ?? .none, many: [p.pixel, p.side ?? none, layer?.node ?? none, level.node, offset ?? none, edge]))
    }
    func read<V: ShaderValue>(pair p: some PixelPlace, level: uint, _ pair: PixelPair) -> (V, V) { let first: V = read(p, level: level, pair); return (first, V(.otherPixel, first.node)) }
    func write<V: ShaderValue>(_ p: some PixelPlace, _ colour: V, level: uint) {
        Recording.add(.writeTexture, .nothing, node, isCoherent ? uint(1).node : .none, rounding == .usual ? .none : uint(rounding.rawValue).node, many: [p.pixel, p.side ?? uint(0).node, layer?.node ?? uint(0).node, level.node, colour.node])
    }
    func fact<V: ShaderValue>(_ f: TextureFact, _ b: Node = .none, _ c: Node = .none) -> V { V(.textureFact, node, b, c, x: Int(f.rawValue)) }
    func size<V: IntegerValue>(level: uint) -> V {
        let n = Int(V.shaderType.lanes), all = [TextureFact.width, .height, .depth].prefix(n).map { fact($0, level.node) as uint }
        return n == 1 ? V(node: all[0].node) : all.indices.reduce(V()) { V(.insert, $0.node, all[$1].node, x: $1) }
    }
}

// MARK: To look at

/// A texture to look at. Its parts say what it is: see `Texture`, `TextureCube`, `TextureDepth` and so on.
public struct TextureOf<Kind: Texel, Form: TextureForm>: TextureView {
    var glance: Glance
    public init(_ g: Glance) { glance = g }
    public static var shape: TextureShape { TextureShape(Form.form, isDepth: Kind.isDepth) }
    public static var number: Scalar { Kind.Number.shaderType.scalar }
    public static var access: TextureAccess { .sample }

    /// What is at a place between pixels. Without a level, the GPU takes the one that fits, which only works for pixels; elsewhere it is the largest.
    public func sample(_ place: Form.Place, _ s: Sampler = Sampler(), level: float? = nil) -> Kind.Value { glance.look(level == nil ? .fitting : .level, s, place.node, [(level ?? 0).node]) }
    /// The same for a texture of which only parts are in memory: whether everything was there that is needed for it. If it wasn't, a smaller level may be.
    public func sampleIfThere(_ place: Form.Place, _ s: Sampler = Sampler(), level: float? = nil) -> (value: Kind.Value, isThere: bool) { let v = sample(place, s, level: level); return (v, bool(.isThere, v.node)) }
    /// The level that fits, and `bias` more.
    public func sample(_ place: Form.Place, _ s: Sampler = Sampler(), bias: float) -> Kind.Value { glance.look(.bias, s, place.node, [bias.node]) }
    /// Says how far it is to the next pixels, for which the level has to fit. Kernels have no such pixels, and where only some of them come nobody knows.
    public func sample(_ place: Form.Place, _ s: Sampler = Sampler(), dx: Form.Place, dy: Form.Place) -> Kind.Value { glance.look(.steps, s, place.node, [dx.node, dy.node]) }
    /// What is in one pixel. Beyond the edge it is zero.
    public func read(_ pixel: Form.Pixel, level: uint = 0) -> Kind.Value { glance.read(pixel, level: level) }
    public subscript(pixel: Form.Pixel) -> Kind.Value { read(pixel) }
    /// Whether it is in memory, of a texture of which only parts are.
    public func readIfThere(_ pixel: Form.Pixel, level: uint = 0) -> (value: Kind.Value, isThere: bool) { let v = read(pixel, level: level); return (v, bool(.isThere, v.node)) }
    /// Two pixels at once: this one, and the one on its right or below it. The GPU asks the texture only once for them.
    ///
    ///     let (left, right) = picture.pair(p), (above, below) = picture.pair(p, .down)
    public func pair(_ pixel: Form.Pixel, _ other: PixelPair = .across, level: uint = 0) -> (Kind.Value, Kind.Value) {
        precondition(Form.form != .volume && (other == .across || Form.form != .line), "there is no such pair in this kind of texture")
        return glance.read(pair: pixel, level: level, other)
    }
    /// The same texture, but beyond its edge a single pixel is the one at the edge, as it is for `sample`, and not zero.
    public var clamped: Self { var t = self; t.glance.isClamped = true; return t }

    public var size: Form.Size { size(level: 0) }
    public func size(level: uint) -> Form.Size { glance.size(level: level) }
    public var levels: uint { glance.fact(.levels) }
    /// Whether the host gave none.
    public var isMissing: bool { glance.fact(.isMissing) }
    /// Which level fits at a place, for pixels; `isExact` also says how far it is beyond those that there are.
    public func level(at place: Form.Place, _ s: Sampler = Sampler(levels: .linear), isExact: Bool = false) -> float { glance.fact(isExact ? .levelUnclamped : .level, s.node, place.node) }
    /// The same texture, but no level below this one is looked at: larger ones may not be there yet.
    public func from(level: float) -> Self { var t = self; t.glance.least = level; return t }
}
extension TextureOf where Form == Flat {
    /// One number of each of the four pixels around a place: that below on the left, below on the right, above on the right, and above on the left.
    public func gather(_ place: float2, _ s: Sampler = Sampler(), lane: Int = 0) -> Vector<SIMD4<Kind.Number>> { precondition(0..<(Kind.isDepth ? 1 : 4) ~= lane, "there is no such lane"); return glance.look(.gather, s, place.node, [uint(lane).node]) }
    public var width: uint { glance.fact(.width, uint(0).node) }
    public var height: uint { glance.fact(.height, uint(0).node) }
    /// The same texture, seen so many pixels beside each place, from −8 to 7.
    public func beside(_ x: Int, _ y: Int) -> Self { precondition(-8...7 ~= x && -8...7 ~= y, "that is at most 8 pixels away"); var t = self; t.glance.offset = int2(SIMD2(Int32(x), Int32(y))).node; return t }
}
extension TextureOf where Form == Volume {
    public func beside(_ x: Int, _ y: Int, _ z: Int) -> Self { precondition(-8...7 ~= x && -8...7 ~= y && -8...7 ~= z, "that is at most 8 pixels away"); var t = self; t.glance.offset = int3(SIMD3(Int32(x), Int32(y), Int32(z))).node; return t }
}
extension TextureOf where Form == Cube {
    public func gather(_ direction: float3, _ s: Sampler = Sampler(), lane: Int = 0) -> Vector<SIMD4<Kind.Number>> { precondition(0..<(Kind.isDepth ? 1 : 4) ~= lane, "there is no such lane"); return glance.look(.gather, s, direction.node, [uint(lane).node]) }
    public func read(_ pixel: uint2, side: uint, level: uint = 0) -> Kind.Value { read(CubePixel(pixel, side: side), level: level) }
}
extension TextureOf where Kind == Depth {
    /// How much of what is there compares with `depth` as the sampler says, which has to be one with a comparison: 0 is nothing, 1 is all.
    public func compare(_ place: Form.Place, with depth: float, _ s: Sampler, level: float? = nil) -> float { glance.look(level == nil ? .fitting : .level, s, place.node, [(level ?? 0).node], against: depth.node) }
}
extension TextureOf where Kind == Depth, Form == Flat {
    /// Whether each of the four pixels around a place counts.
    public func gather(_ place: float2, comparing depth: float, _ s: Sampler) -> float4 { glance.look(.gather, s, place.node, [uint(0).node], against: depth.node) }
}
extension TextureOf where Kind == Depth, Form == Cube {
    public func gather(_ direction: float3, comparing depth: float, _ s: Sampler) -> float4 { glance.look(.gather, s, direction.node, [uint(0).node], against: depth.node) }
}

/// A flat picture. `T` is what its pixels are made of: `Float`, `Float16` or a whole number.
public typealias Texture<T: HostNumber> = TextureOf<Colors<T>, Flat>
/// Colours in a line, on the six sides of a cube as seen from its middle, and in space.
public typealias TextureLine<T: HostNumber> = TextureOf<Colors<T>, Line>
public typealias TextureCube<T: HostNumber> = TextureOf<Colors<T>, Cube>
public typealias TextureVolume<T: HostNumber> = TextureOf<Colors<T>, Volume>
/// How far away things are, for shadows: in one direction, or in all.
public typealias TextureDepth = TextureOf<Depth, Flat>
public typealias TextureDepthCube = TextureOf<Depth, Cube>

/// A picture that has several colours (or depths) for each pixel, as it is drawn for smooth edges. It can only be read, one of them at a time.
public struct SamplesOf<Kind: Texel>: TextureView {
    let glance: Glance
    public init(_ g: Glance) { glance = g }
    public static var shape: TextureShape { TextureShape(.flat, hasSamples: true, isDepth: Kind.isDepth) }
    public static var number: Scalar { Kind.Number.shaderType.scalar }
    public static var access: TextureAccess { .read }
    public func read(_ pixel: uint2, sample: uint) -> Kind.Value { glance.read(pixel, level: sample) }
    public subscript(pixel: uint2, sample sample: uint) -> Kind.Value { read(pixel, sample: sample) }
    public var size: uint2 { glance.size(level: 0) }
    /// How many there are for each pixel.
    public var samples: uint { glance.fact(.samples) }
}
public typealias TextureSamples<T: HostNumber> = SamplesOf<Colors<T>>
public typealias TextureDepthSamples = SamplesOf<Depth>

// MARK: To paint on

/// What may be done with a picture besides painting on it.
public protocol CanvasUse: Sendable { static var access: TextureAccess { get } }
public enum OnlyPaint: CanvasUse { public static var access: TextureAccess { .write } }
public enum PaintAndRead: CanvasUse { public static var access: TextureAccess { .readWrite } }

/// A picture that is painted on. See `Canvas` and `MutableTexture`.
public struct CanvasOf<T: HostNumber, Form: TextureForm, Use: CanvasUse>: TextureView {
    var glance: Glance
    public init(_ g: Glance) { glance = g }
    public static var shape: TextureShape { TextureShape(Form.form) }
    public static var number: Scalar { T.shaderType.scalar }
    public static var access: TextureAccess { Use.access }
    public typealias Color = Vector<SIMD4<T>>

    /// Paints a pixel. Beyond the edge nothing happens.
    public func write(_ colour: Color, at pixel: Form.Pixel, level: uint = 0) { glance.write(pixel, colour, level: level) }
    public var size: Form.Size { glance.size(level: 0) }
    /// The same picture, for numbers with a fraction that don't fit into its pixels just so: which of the two nearest is painted. Without that, the GPU does what it likes best.
    public func rounding(_ r: Rounding) -> Self { var c = self; c.glance.rounding = r; return c }
}
extension CanvasOf where Form == Flat {
    /// Takes over what every pixel of a tile keeps, all at once: `canvas.take(pixels, at: t.corner) { $0.colour }`. One thread of the tile does it, for all of them.
    ///
    /// That is for what an earlier shader has kept there. What is painted is in `TileColor`, and each thread can write that of its own pixel.
    public func take<P: Parts, V: HostVector>(_ tile: TileMemory<P>, at corner: uint2, _ part: (P) -> Vector<V>) where V.Scalar == T { takeAny(tile, corner, part) }
    public func take<P: Parts>(_ tile: TileMemory<P>, at corner: uint2, _ part: (P) -> Value<T>) { takeAny(tile, corner, part) }
    private func takeAny<P: Parts, V: NumberValue>(_ tile: TileMemory<P>, _ corner: uint2, _ part: (P) -> V) {
        Recording.add(.copyTile, .nothing, tile.place(of: part), glance.node, corner.node, x: Int(glance.rounding.rawValue))
    }
}
extension CanvasOf where Use == OnlyPaint {
    public subscript(pixel: Form.Pixel) -> Color {
        @available(*, unavailable, message: "a Canvas is only painted on; a MutableTexture can be read too") get { Color() }
        nonmutating set { write(newValue, at: pixel) }
    }
}
extension CanvasOf where Use == OnlyPaint, Form == Flat {
    /// The pixel that is this thread's own.
    public subscript(own: Own) -> Color {
        @available(*, unavailable, message: "a Canvas is only painted on; a MutableTexture can be read too") get { Color() }
        nonmutating set { write(newValue, at: own.position.xy) }
    }
}
extension CanvasOf where Use == PaintAndRead {
    public subscript(pixel: Form.Pixel) -> Color { get { glance.read(pixel, level: 0) } nonmutating set { write(newValue, at: pixel) } }
    /// The same picture for groups that look at each other's pixels while they run, as in ``Shares/coherent``.
    public var coherent: Self { var c = self; c.glance.isCoherent = true; return c }
    /// Says that this thread wants to read what it has painted.
    public func settle() { Recording.add(.textureFence, .nothing, glance.node) }
}
extension CanvasOf where Use == PaintAndRead, Form == Flat {
    public subscript(own: Own) -> Color { get { self[own.position.xy] } nonmutating set { self[own.position.xy] = newValue } }
}
extension CanvasOf where Use == PaintAndRead, T: HostAtomic & FixedWidthInteger {
    /// The first number of a pixel, as one that several threads can change at once without losing anything. The texture has one number of 32 or 64 bits for each pixel.
    public func atomic(_ pixel: Form.Pixel) -> Atomic<T> { Atomic(.pixel(glance.node, pixel.pixel, pixel.side ?? uint(0).node, glance.layer?.node ?? uint(0).node)) }
}

/// A picture that is painted on, and one that can be read as well, for which not every format will do.
public typealias Canvas<T: HostNumber> = CanvasOf<T, Flat, OnlyPaint>
public typealias MutableTexture<T: HostNumber> = CanvasOf<T, Flat, PaintAndRead>
public typealias CanvasLine<T: HostNumber> = CanvasOf<T, Line, OnlyPaint>
public typealias CanvasCube<T: HostNumber> = CanvasOf<T, Cube, OnlyPaint>
public typealias CanvasVolume<T: HostNumber> = CanvasOf<T, Volume, OnlyPaint>
public typealias MutableTextureVolume<T: HostNumber> = CanvasOf<T, Volume, PaintAndRead>
