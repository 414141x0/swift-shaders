// Shaders/Shader.swift
// A whole shader: what it gets, what it does, and what it gives.

public import ShaderIR

/// A program for the GPU, written in Swift.
public struct Shader: Sendable {
    public let program: Program
    private let record: @Sendable (_ tells: Bool) -> Program
    /// One that can't be written down again.
    init(known program: Program) { self.program = program; record = { _ in program } }
    /// The same program, but one that tells when it was given an index that there isn't, instead of silently taking the last one. That is for finding mistakes: it takes time, and
    /// it also tells of values that a `select` doesn't take in the end. The host gives it room for that, see `Input.report`.
    public var telling: Shader { Shader(program: record(true), record: record) }

    /// A program that many threads do at once.
    /// - Parameters:
    ///   - group: How many threads run together and share memory, up to 1024, for programs that count on it. All groups are whole then: threads also run for what is left of the
    ///     last one. 0 leaves it to the device.
    ///   - precise: Whether nothing may be computed in another order, and what isn't a number has to stay so.
    public static func kernel(_ name: String, group: Int = 0, precise: Bool = false, _ body: @escaping @Sendable (KernelInputs) -> Void) -> Shader {
        Shader(name, .kernel, precise, group: group) { body(KernelInputs()); return [] }
    }
    /// The same, written down right now. So the body can use what is only there while it runs, and take down what the shader asks for at the same time.
    /// - Parameter tells: Whether it tells of an index that there isn't, see `telling`. It can't be asked for later.
    public static func kernel(_ name: String, group: Int = 0, precise: Bool = false, tells: Bool, _ body: (KernelInputs) -> Void) -> Shader {
        precondition(0...1024 ~= group, "a group has up to 1024 threads")
        var p = Recording.record(name, .kernel, group: group, tells: tells) { body(KernelInputs()); return [] }
        p.isPrecise = precise
        return Shader(known: p)
    }
    /// Where a corner of a triangle is, and nothing else.
    public static func vertex(_ name: String, _ body: @escaping @Sendable (VertexInputs) -> float4) -> Shader {
        Shader(name, .vertex, false) { [(.position, body(VertexInputs()).node)] }
    }
    /// Where a corner of a triangle is, and what the pixels get to know from it.
    public static func vertex<V: Varyings>(_ name: String, _ body: @escaping @Sendable (VertexInputs) -> (float4, V)) -> Shader {
        Shader(name, .vertex, false) {
            let (position, v) = body(VertexInputs()), w = v.written()
            return [(.position, position.node)] + w.others + w.values.enumerated().map { (.varying($0), $1) }
        }
    }
    /// The colour of a pixel, or several for as many textures: `Targets`.
    public static func fragment<C: FragmentResult>(_ name: String, precise: Bool = false, _ body: @escaping @Sendable (FragmentInputs) -> C) -> Shader {
        Shader(name, .fragment, precise) { body(FragmentInputs()).outputs }
    }
    /// The same for a shader that gets something from the corners.
    public static func fragment<V: Varyings, C: FragmentResult>(_ name: String, of: V.Type = V.self, precise: Bool = false, _ body: @escaping @Sendable (FragmentInputs, V) -> C) -> Shader {
        Shader(name, .fragment, precise) { body(FragmentInputs(), V.read()).outputs }
    }
    /// The same for what a mesh shader makes: `T` is that of the whole triangle.
    public static func fragment<V: Varyings, T: Varyings, C: FragmentResult>(_ name: String, of: V.Type = V.self, _ triangle: T.Type, precise: Bool = false, _ body: @escaping @Sendable (FragmentInputs, V, T) -> C) -> Shader {
        Shader(name, .fragment, precise) { body(FragmentInputs(), V.read(), T.read(isOfTriangle: true)).outputs }
    }
    /// Makes triangles by itself, in groups of threads, instead of one corner after another.
    /// - Parameters:
    ///   - group: How many threads a group has.
    ///   - corners: How many corners a group makes at most, up to 256.
    ///   - made: What it makes of the corners: triangles, lines or points. `triangles` is how many of them.
    ///   - triangle: What is the same for a whole triangle.
    public static func mesh<V: Varyings, T: Varyings>(_ name: String, group: Int, corners: Int, triangles: Int, made: MeshKind = .triangles, of: V.Type, _ triangle: T.Type, _ body: @escaping @Sendable (MeshInputs, Mesh<V, T>) -> Void) -> Shader {
        Shader(name, .mesh, false, group: group) { body(MeshInputs(), Mesh(corners: corners, triangles: triangles, kind: made)); return [] }
    }
    public static func mesh<V: Varyings>(_ name: String, group: Int, corners: Int, triangles: Int, made: MeshKind = .triangles, of: V.Type, _ body: @escaping @Sendable (MeshInputs, Mesh<V, Nothing>) -> Void) -> Shader {
        mesh(name, group: group, corners: corners, triangles: triangles, made: made, of: of, Nothing.self, body)
    }
    /// Decides how many groups of a mesh shader there are, and hands something on to them.
    /// - Parameter most: How many groups it asks for at most, if that is known. Up to 1024 are always fine.
    public static func object(_ name: String, group: Int = 1, most: Int = 0, _ body: @escaping @Sendable (ObjectInputs) -> Void) -> Shader {
        Shader(name, .object, false, group: group) { Recording.with { $0.program.mostMeshGroups = most }; body(ObjectInputs()); return [] }
    }
    /// A function that other shaders call, and that the GPU chooses by its number: see `Functions`.
    public static func function<Given: Parts, Result: ShaderValue>(_ name: String, of: Given.Type = Given.self, _ body: @escaping @Sendable (Given) -> Result) -> ShaderFunction<Given, Result> {
        ShaderFunction(shader: Shader(name, .function, false) {
            var given = Given(), v = PartVisitor(.reading { n, type in Recording.node(type) { $0.input(.parameter(n), type) } })
            given.visit(&v)
            return [(.result, body(given).node)]
        })
    }

    private init(_ name: String, _ stage: Stage, _ isPrecise: Bool, group: Int = 0, _ body: @escaping @Sendable () -> [(Output, Node)]) {
        precondition(0...1024 ~= group, "a group has up to 1024 threads")
        let record: @Sendable (Bool) -> Program = { tells in
            var p = Recording.record(name, stage, group: group, tells: tells, body)
            p.isPrecise = isPrecise
            return p
        }
        self.init(program: record(false), record: record)
    }
    private init(program: Program, record: @escaping @Sendable (Bool) -> Program) { self.program = program; self.record = record }
}
