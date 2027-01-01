// ShaderCommands/Commands.swift
// What the GPU decides to do next, without asking the host: a shader writes draws and dispatches down, and the GPU does them afterwards.

import ShaderIR
public import Shaders

/// Whether commands draw, or run kernels.
public protocol CommandKind: Sendable { static var detail: UInt8 { get } }
public enum Drawing: CommandKind { public static var detail: UInt8 { 0 } }
public enum Computing: CommandKind { public static var detail: UInt8 { 1 } }

/// A list of draws that the host has made room for. Each thread writes its own.
///
///     let draws = p.next(DrawList.self), look = p.next(DrawPipeline.self), things = p.reads(of: Thing.self)
///     let draw = draws[p.index]
///     If(isSeen(things[p.index])) {
///         draw.use(look); draw.give(things.from(p.index)); draw.corners(36)
///     } else: { draw.leave() }
public typealias DrawList = CommandList<Drawing>
public typealias DispatchList = CommandList<Computing>
public typealias DrawPipeline = Pipeline<Drawing>
public typealias KernelPipeline = Pipeline<Computing>

public struct CommandList<Kind: CommandKind>: ShaderHandle {
    let node: Node
    public static var handleType: ValueType { ValueType(form: .commands) }
    public init(handle: Node) { node = handle }
    /// The host has to have made room for as many.
    public subscript(i: uint) -> Command<Kind> { Command(list: node, number: i.node) }
}
/// What draws or computes: a pipeline that the host has made so that commands of the GPU can use it.
public struct Pipeline<Kind: CommandKind>: ShaderHandle {
    let node: Node
    public static var handleType: ValueType { ValueType(form: .pipeline, detail: Kind.detail) }
    public init(handle: Node) { node = handle }
}

/// One command of a list. It is told which pipeline it runs and what it gets, and in the end what to do.
public struct Command<Kind: CommandKind>: Sendable {
    let list: Node, number: Node
    func say(_ p: CommandPart, _ more: [Node] = []) { Recording.add(.command, .nothing, list, number, uint(p.rawValue).node, many: more) }
    func bytes<T>(_ r: Reads<T>) -> Node { let p = r.bytes; return p }
}
/// Which shaders of a draw get something.
public struct DrawStages: OptionSet, Sendable {
    public let rawValue: Int
    public init(rawValue: Int) { self.rawValue = rawValue }
    public static let corners = DrawStages(rawValue: 1), pixels = DrawStages(rawValue: 2), objects = DrawStages(rawValue: 4), meshes = DrawStages(rawValue: 8)
}
extension Command where Kind == Drawing {
    public func use(_ p: DrawPipeline) { say(.drawPipeline, [p.node]) }
    /// The struct of all arguments, as the host writes it, for these shaders.
    public func give<T>(_ arguments: Reads<T>, to stages: DrawStages = [.corners, .pixels]) {
        for (s, p) in [(DrawStages.corners, CommandPart.vertexMemory), (.pixels, .fragmentMemory), (.objects, .objectMemory), (.meshes, .meshMemory)] where stages.contains(s) { say(p, [bytes(arguments)]) }
    }
    /// Draws triangles, each of three corners that follow each other.
    public func corners(_ count: uint, from first: uint = 0, instances: uint = 1, firstInstance: uint = 0) { say(.draw, [uint(3).node, first.node, count.node, instances.node, firstInstance.node]) }
    /// Draws triangles whose corners are said by numbers in memory.
    public func corners<I: HostInteger>(_ count: uint, by indices: Reads<I>, instances: uint = 1, firstCorner: uint = 0, firstInstance: uint = 0) {
        precondition(I.shaderType.scalar == .uint16 || I.shaderType.scalar == .uint32, "corners are counted with 16 or 32 bits")
        say(.drawIndexed, [uint(3).node, count.node, indices.numbers, instances.node, firstCorner.node, firstInstance.node])
    }
    /// Starts groups of a mesh shader, or of an object shader.
    public func meshes(groups: uint3, objectGroup: uint3 = uint3(1, 1, 1), meshGroup: uint3) { say(.drawMeshes, [groups.node, objectGroup.node, meshGroup.node]) }
    /// Does nothing.
    public func leave() { say(.leaveDraw) }
}
extension Command where Kind == Computing {
    public func use(_ p: KernelPipeline) { say(.kernelPipeline, [p.node]) }
    public func give<T>(_ arguments: Reads<T>) { say(.kernelMemory, [bytes(arguments)]) }
    /// Waits until the commands before it are done.
    public func wait() { say(.wait) }
    public func threads(_ n: uint3, group: uint3) { say(.dispatchThreads, [n.node, group.node]) }
    public func groups(_ n: uint3, of group: uint3) { say(.dispatchGroups, [n.node, group.node]) }
    public func leave() { say(.leaveKernel) }
}
extension Reads {
    /// Where it is, as bytes of the host.
    fileprivate var bytes: Node {
        let p = memory.whole.pointer
        precondition(p.type.space == .device, "a command only takes what is in memory of the host")
        return p.type.pointee == ValueType(.uint8) ? p : Recording.add(.address, .pointer(to: ValueType(.uint8), in: .device), p, x: 1)
    }
}
extension Reads where T: HostValue { fileprivate var numbers: Node { memory.address(0, T.shaderType) } }
