// AIR/Lowering+Commands.swift
// What the GPU writes down for later: commands for itself, and lines for the host.

import ShaderIR

extension Lowering {
    /// The operands are those of the part, in the order in which the GPU's functions take them.
    mutating func command(_ i: Instruction, _ m: inout Module) -> Value {
        let part = CommandPart(rawValue: program.constants[i.c.index].uint) ?? .leaveDraw, u = m.type(.uint), given = (0..<Int(i.y)).map { operand(i, $0) }
        var types = [m.type(type(i.a)), u] + given.map { m.type(type($0)) }, values = [value(i.a, &m), value(i.b, &m)] + given.map { value($0, &m) }
        let name: String
        switch part {
        case .vertexMemory, .kernelMemory:
            // How far one is from the next is only for those that have a description of their vertices.
            types += [m.type(ValueType(.int64)), u]; values += [m.wide(-1), m.int(0)]
            name = part == .vertexMemory ? "set_vertex_buffer_render_command.p1i8" : "set_kernel_buffer_compute_command.p1i8"
        case .fragmentMemory, .objectMemory, .meshMemory:
            types.append(u); values.append(m.int(0))
            name = "set_" + (part == .fragmentMemory ? "fragment" : part == .objectMemory ? "object" : "mesh") + "_buffer_render_command.p1i8"
        case .leaveDraw: name = "reset_render_command"
        case .drawPipeline: name = "set_pipeline_state_render_command"
        case .draw: name = "draw_primitives_render_command"
        case .drawIndexed: name = "draw_indexed_primitives_render_command.p1i" + (type(given[2]).pointee.scalar == .uint16 ? "16" : "32")
        case .drawMeshes: name = "draw_mesh_threadgroups_render_command"
        case .leaveKernel: name = "reset_compute_command"
        case .kernelPipeline: name = "set_pipeline_state_compute_command"
        case .wait: name = "set_barrier_compute_command"
        case .dispatchThreads: name = "concurrent_dispatch_threads_compute_command"
        case .dispatchGroups: name = "concurrent_dispatch_threadgroups_compute_command"
        }
        let k = UInt64(i.op.rawValue) << 56 | UInt64(part.rawValue) << 48 | (part == .drawIndexed ? UInt64(type(given[2]).key) : 0)
        return call(m.declared(k, .changes, m.type(.nothing), types) { "air." + name }, values, makesValue: false)
    }

    /// Lays the values one after the other, as C does for functions that take any number of them.
    mutating func note(_ i: Instruction, _ m: inout Module) -> Value {
        var end = 0
        let all = (0..<Int(i.y)).map { k -> (Ref, ValueType, Int) in
            let r = operand(i, k), t = type(r), size = t.byteCount, place = (end + size - 1) / size * size
            end = place + size
            return (r, t, place)
        }
        let text = ValueType.pointer(to: ValueType(.uint8), in: .constant), bytes = ValueType.pointer(to: ValueType(.uint8), in: .thread), byte = m.type(ValueType(.uint8)), u = m.type(.uint), wide = m.type(ValueType(.uint64))
        let whole = m.array(of: byte, max(end, 1)), p = address(whole, room(whole, alignment: 16, &m), [m.wide(0), m.wide(0)])
        for (r, t, place) in all {
            let q = address(byte, p, [m.wide(place)])
            store(value(r, &m), t, at: cast(11, q, m.type(.pointer(to: t, in: .thread))))
        }
        let (author, pair) = m.author(program.name)
        func part(_ k: Int, _ m: inout Module) -> Value { load(text, address(pair, author, [m.wide(0), m.int(k)]), &m) }
        let f = m.declared(key(i, .nothing), .changes, m.type(.nothing), [m.type(text), m.type(text), u, m.type(text), m.type(bytes), wide]) { "air.os_log" }
        return call(f, [part(0, &m), part(1, &m), m.int(0), m.text(program.texts[Int(program.constants[i.c.index].uint)]), p, m.wide(end)], makesValue: false)
    }
}
