// Shaders/Handles.swift
// What a program only knows by a number: textures, samplers, what rays can hit, and functions. Such a number can be an argument, and it can be anywhere in memory.

public import ShaderIR

/// Something that isn't in memory as the program sees it, but that a number in memory stands for.
public protocol ShaderHandle: ShaderArgument {
    static var handleType: ValueType { get }
    init(handle: Node)
}
extension ShaderHandle {
    public init(from inputs: some ShaderInputs) { self.init(handle: Recording.add(.handle, Self.handleType, x: Recording.with { $0.handles(Self.handleType.fieldKind, Self.handleType, count: 1) })) }
}
extension ValueType { var fieldKind: Field.Kind { switch form { case .sampler: .sampler; case .scene: .scene; case .functions: .functions; case .commands: .commands; case .pipeline: .pipeline; default: .texture } } }

/// The number that stands for a texture, a sampler or a scene, as the host writes it into its own structs: `struct Material { var colour: Stored<Texture<Float16>>; … }`.
/// A shader finds the texture itself there: `materials[i].colour.sample(place)`.
@frozen public struct Stored<H: ShaderHandle>: BitwiseCopyable, Sendable {
    public var id: UInt64
    public init(id: UInt64) { self.id = id }
}

/// Several of them, of which the GPU chooses.
public struct Handles<H: ShaderHandle>: Sendable {
    /// They are in a field of the arguments, or their numbers are in a buffer.
    enum Source { case field(Int), memory(Memory) }
    let source: Source
    public let count: uint
    /// If there is no such one, it is the last.
    public subscript(i: uint) -> H {
        switch source {
        case .field(let n): H(handle: Recording.add(.handle, H.handleType, i.upTo(count - 1).node, x: n))
        case .memory(let m): H(handle: Recording.add(.load, H.handleType, m.address(i, ValueType(.uint64))))
        }
    }
}
/// As many as there are, whose numbers are in an array of the host.
extension Handles: ShaderArgument { public init(from inputs: some ShaderInputs) { let m = inputs.buffer(.reads, ValueType(.uint64), 8); self.init(source: .memory(m), count: m.count) } }
public typealias Textures<T: HostNumber> = Handles<Texture<T>>

extension Element {
    /// The texture, the sampler or the scene that a number in the struct stands for.
    public subscript<H: ShaderHandle>(dynamicMember field: KeyPath<T, Stored<H>>) -> H { @_transparent get { handle(at: MemoryLayout<T>.offset(of: field)) } }
    @usableFromInline func handle<H: ShaderHandle>(at n: Int?) -> H { H(handle: Recording.add(.load, H.handleType, memory.address(index, ValueType(.uint64), offset: offset + (n ?? 0)))) }
}
