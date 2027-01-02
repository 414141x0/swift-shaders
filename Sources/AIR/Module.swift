// AIR/Module.swift
// The parts of a module of LLVM: types, constants, functions and metadata, and how they are written down.
// It is the form with typed pointers, which is the only one that Apple's drivers read.

import ShaderIR

/// A value, before anybody knows its number: that depends on how many there are of each kind.
struct Value: Equatable {
    enum Kind: UInt64 { case global, function, constant, parameter, result }
    var bits: UInt64
    init(_ k: Kind, _ n: Int) { bits = k.rawValue << 32 | UInt64(n) }
    var kind: Kind { Kind(rawValue: bits >> 32 & 7) ?? .global }
    var index: Int { Int(bits & 0xFFFF_FFFF) }
}

/// An operand of a record: a number, a value by its own number, or by how far back it is (or, of a `phi`, ahead).
enum Operand { case number(Int), value(Value), back(Value), away(Value) }

/// A part of a piece of metadata.
enum Part { case text(String), number(Int), node(Int), value(Int, Value) }

struct Record { var code: Int, makesValue = false, operands: [Operand] }

struct Module {
    // MARK: Types

    private var types: [(code: Int, operands: [Int], name: String)] = []
    private var known: [UInt64: Int] = [:]

    private mutating func type(_ code: Int, _ operands: [Int], name: String = "") -> Int {
        // Most types are asked for through `type(_: ValueType)`, which remembers.
        if name.isEmpty, let i = types.lastIndex(where: { $0.code == code && $0.operands == operands && $0.name.isEmpty }) { return i }
        types.append((code, operands, name))
        return types.count - 1
    }
    mutating func remembered(_ key: UInt64, _ make: (inout Module) -> Int) -> Int {
        if let i = known[key] { return i }
        let i = make(&self)
        known[key] = i
        return i
    }
    mutating func type(_ t: ValueType) -> Int {
        remembered(UInt64(t.key)) { m in
            switch t.form {
            case .nothing: return m.type(2, [])
            case .number:
                let one = switch t.scalar {
                case .bool: m.type(7, [1])
                case .int8, .uint8: m.type(7, [8])
                case .int16, .uint16: m.type(7, [16])
                case .int32, .uint32: m.type(7, [32])
                case .int64, .uint64: m.type(7, [64])
                case .half: m.type(10, [])
                case .bfloat: m.type(23, [])
                case .float: m.type(3, [])
                }
                return t.lanes == 1 ? one : m.type(12, [Int(t.lanes), one])
            case .pointer: return m.pointer(to: m.type(t.pointee), t.space)
            case .texture:
                return m.type(8, [m.opaque("struct._\(t.shape.name)_t", UInt64(t.shape.rawValue)), 1])
            case .scene: return m.type(8, [m.opaque(t.detail == 0 ? "struct._primitive_acceleration_structure_t" : "struct._instance_acceleration_structure_t", 64 + UInt64(t.detail)), 1])
            case .search: return m.type(8, [m.opaque("struct._intersection_query_t", 66), 0])
            case .functions: return m.type(8, [m.opaque("struct._visible_function_table_t", 67), 1])
            case .commands: return m.type(8, [m.opaque("struct._command_buffer_t", 74), 1])
            case .pipeline: return m.type(8, [t.detail == 0 ? m.opaque("struct._render_pipeline_state_t", 75) : m.opaque("struct._compute_pipeline_state_t", 76), 1])
            case .between: return m.type(8, [t.detail == 0 ? m.opaque("struct._interpolant_t", 68) : m.opaque("struct._vertex_value_t", 73), 1])
            case .sums: return m.pointer(to: m.type(7, [8]), .thread)
            case .hit: preconditionFailure("what a ray has hit has the type that the questions about it ask for")
            case .sampler: return m.type(8, [m.opaque("struct._sampler_t", 69), 2])
            case .matrix: return m.type(12, [64, m.type(t.lane)])
            }
        }
    }
    /// What a mesh shader makes, and how many of them an object shader wants.
    mutating func tableOfHits() -> Int { type(8, [opaque("struct._intersection_function_table_t", 72), 1]) }
    mutating func meshHandle() -> Int { type(8, [opaque("struct._mesh_t", 70), 7]) }
    mutating func gridHandle() -> Int { type(8, [opaque("struct._mesh_grid_properties_t", 71), 3]) }
    /// The pixels of a tile, which come wrapped in a struct.
    mutating func pixelHandle() -> Int { structure([type(8, [opaque("struct._imageblock_t", 77), 4])], packed: false) }
    /// A tensor that one thread describes for itself, and what a product of matrices is to do. The functions that take them know them by their names.
    mutating func tensorHandle() -> Int { type(8, [opaque("struct._tensor_t", 78), 0]) }
    mutating func productForm() -> Int {
        let (i, b) = (type(.uint), type(ValueType(.uint8)))
        return remembered(3 << 40) { $0.type(20, [0, i, i, i, b, b, b, i], name: "struct.mpp::tensor_ops::matmul2d_descriptor") }
    }
    private mutating func opaque(_ name: String, _ n: UInt64) -> Int { remembered(1 << 40 | n) { $0.type(6, [0], name: name) } }
    mutating func pointer(to t: Int, _ space: Space) -> Int { type(8, [t, space.number]) }
    mutating func array(of t: Int, _ count: Int) -> Int { type(11, [count, t]) }
    mutating func structure(_ fields: [Int], packed: Bool) -> Int { type(18, [packed ? 1 : 0] + fields) }
    mutating func function(_ result: Int, _ parameters: [Int]) -> Int { type(21, [0, result] + parameters) }

    // MARK: Constants

    private var constants: [(type: Int, code: Int, operands: [Operand])] = [], numbers: [NumberKey: Int] = [:]
    private struct NumberKey: Hashable { var type: UInt32, bits: SIMD4<UInt64> }

    private mutating func constant(_ type: Int, _ code: Int, _ operands: [Operand]) -> Value { constants.append((type, code, operands)); return Value(.constant, constants.count - 1) }
    mutating func constant(_ c: Constant) -> Value {
        let key = NumberKey(type: c.type.key, bits: c.bits)
        if let i = numbers[key] { return Value(.constant, i) }
        let t = type(c.type), scalar = c.type.scalar
        let v: Value
        if c.isZero { v = constant(t, 2, []) } else if c.type.lanes == 1 {
            v = scalar.isFloat ? constant(t, 6, [.number(Int(c.bits.x))]) : constant(t, 4, [.number(Int(truncatingIfNeeded: UInt64(signed: c.signed)))])
        } else if scalar == .bool {
            let lanes = (0..<Int(c.type.lanes)).map { Operand.value(constant(Constant(.bool, [c.bits[$0], 0, 0, 0]))) }
            v = constant(t, 7, lanes)
        } else { v = constant(t, 22, (0..<Int(c.type.lanes)).map { .number(Int(truncatingIfNeeded: c.bits[$0])) }) }
        numbers[key] = v.index
        return v
    }
    mutating func int(_ x: Int) -> Value { constant(.uint(UInt32(truncatingIfNeeded: x))) }
    mutating func wide(_ x: Int) -> Value { constant(Constant(ValueType(.int64), [UInt64(bitPattern: Int64(x)), 0, 0, 0])) }
    mutating func pair(_ x: Int, _ y: Int) -> Value { pair(of: type(ValueType(.int64, 2)), x, y) }
    mutating func pair(of t: Int, _ x: Int, _ y: Int) -> Value { constant(t, 22, [.number(x), .number(y)]) }
    /// 0, 1, 2 … as so many lanes.
    mutating func count(_ n: Int) -> Value { let t = type(ValueType(.uint32, n)); return constant(t, 22, (0..<n).map { .number($0) }) }
    mutating func flag(_ x: Bool) -> Value { constant(Constant(.bool, [x ? 1 : 0, 0, 0, 0])) }
    mutating func zero(_ t: ValueType) -> Value { constant(Constant(t, .zero)) }
    mutating func undefined(_ t: Int) -> Value { Value(.constant, remembered(2 << 40 | UInt64(t)) { $0.constant(t, 3, []).index }) }

    // MARK: Functions and what is outside of them

    /// What a function that the GPU brings with it does, so that calls can be moved or left out.
    /// The last one is for what only says how large something is.
    enum Effect: Int { case none, reads, samples, writes, threads, changes, sizes }
    private(set) var functions: [(name: String, type: Int, effect: Int, isOurs: Bool, isOutside: Bool)] = [], declared: [UInt64: (Value, Int)] = [:]
    private var globals: [(type: Int, space: Space, start: Value?, isConstant: Bool, alignment: Int, name: String)] = []

    mutating func define(_ name: String, type: Int) -> Value { functions.append((name, type, copies.isEmpty ? 0 : Effect.sizes.rawValue + 2, true, false)); return Value(.function, functions.count - 1) }
    /// A function of ours that says how many bytes something needs. The GPU works it out before the program runs, so that the room has a size that is known. Gives it with its type, as the others.
    mutating func defineSize() -> (Value, Int) {
        let t = function(type(ValueType(.uint64)), [])
        functions.append(("size.\(functions.count)", t, Effect.sizes.rawValue + 1, true, false))
        return (Value(.function, functions.count - 1), t)
    }
    /// A function of the GPU, with its type. `key` says which one is meant without making its name again. Those that are `outside` aren't instructions, but come with the system.
    mutating func declared(_ key: UInt64, _ effect: Effect, _ result: Int, _ parameters: [Int], outside isOutside: Bool = false, _ name: () -> String) -> (Value, Int) {
        if let f = declared[key] { return f }
        // Two instructions may want the same one, and it can only be declared once.
        let name = name(), n: Int
        if let known = functions.firstIndex(where: { $0.name.utf8.elementsEqual(name.utf8) }) { n = known } else { functions.append((name, function(result, parameters), effect.rawValue + 1, false, isOutside)); n = functions.count - 1 }
        let f = (Value(.function, n), functions[n].type)
        declared[key] = f
        return f
    }
    /// A parameter of our function that is a pointer to something of its own.
    mutating func copied(_ type: Int, parameter: Int) -> Int { copies.append((parameter, type)); return pointer(to: type, .thread) }
    private var copies: [(parameter: Int, type: Int)] = []
    /// Gives a pointer to it.
    mutating func global(_ type: Int, _ space: Space, start: Value?, isConstant: Bool, alignment: Int, name: String) -> Value {
        globals.append((type, space, start, isConstant, alignment, name))
        return Value(.global, globals.count - 1)
    }
    /// Numbers that the program brings along, one after the other. Gives a pointer to all of them.
    mutating func table(_ t: Program.Table, name: String) -> (Value, type: Int) {
        let lanes = Int(t.type.lanes), whole = array(of: type(t.type), t.bits.count / lanes)
        let numbers = lanes == 1 && t.type.scalar != .bool
        let start = numbers ? constant(whole, 22, t.bits.map { .number(Int(truncatingIfNeeded: $0)) }) : constant(whole, 7, stride(from: 0, to: t.bits.count, by: lanes).map { i in
            var bits = SIMD4<UInt64>.zero
            for k in 0..<lanes { bits[k] = t.bits[i + k] }
            return .value(constant(Constant(t.type, bits)))
        })
        return (global(whole, .constant, start: start, isConstant: true, alignment: t.type.byteCount, name: name), whole)
    }
    /// A text with a zero at its end, as a pointer to its first byte.
    mutating func text(_ s: String) -> Value {
        let (g, whole) = table(Program.Table(ValueType(.uint8), s.utf8.map { UInt64($0) } + [0]), name: "text.\(globals.count)")
        return constant(type(.pointer(to: ValueType(.uint8), in: .constant)), 11, [.number(11), .number(pointer(to: whole, .constant)), .value(g)])
    }
    /// Who writes lines for the host: two texts, as a constant of the GPU.
    mutating func author(_ name: String) -> (Value, type: Int) {
        let t = type(.pointer(to: ValueType(.uint8), in: .constant)), pair = structure([t, t], packed: false), a = text("shader"), b = text(name)
        return (global(pair, .constant, start: constant(pair, 7, [.value(a), .value(b)]), isConstant: true, alignment: 8, name: "author"), pair)
    }
    /// A sampler that is known, as its bits say it.
    mutating func sampler(_ bits: UInt64, _ more: UInt64) -> Value {
        if let s = samplers.first(where: { $0.bits == [bits, more] }) { return s.value }
        let pair = array(of: type(ValueType(.int64)), 2), t = pointer(to: pair, .constant)
        let start = constant(pair, 22, [.number(Int(truncatingIfNeeded: bits)), .number(Int(truncatingIfNeeded: more))])
        let g = global(pair, .constant, start: start, isConstant: true, alignment: 8, name: "__air_sampler_state.\(samplers.count)")
        let value = constant(type(.sampler), 11, [.number(11), .number(t), .value(g)])
        samplers.append(([bits, more], value, node([.text("air.sampler_state"), .value(t, g)])))
        return value
    }
    private var samplers: [(bits: SIMD2<UInt64>, value: Value, node: Int)] = []

    // MARK: Metadata

    private var metadata: [(code: Int, text: String, operands: [Operand])] = [], named: [(name: String, nodes: [Int])] = []

    mutating func node(_ parts: [Part]) -> Int {
        let operands = parts.map { p -> Operand in
            switch p {
            case .text(let s): metadata.append((1, s, []))
            case .number(let n): let v = int(n); metadata.append((2, "", [.number(type(.uint)), .value(v)]))
            case .value(let t, let v): metadata.append((2, "", [.number(t), .value(v)]))
            case .node(let n): return .number(n + 1)
            }
            return .number(metadata.count)
        }
        metadata.append((3, "", operands))
        return metadata.count - 1
    }
    /// What is said at the end of a loop, so that the compiler leaves its rounds as they are. Each loop has one of its own, which begins with itself.
    mutating func leavesRounds() -> Int {
        let what = node([.text("llvm.loop.unroll.disable")]), n = metadata.count
        metadata.append((5, "", [.number(n + 1), .number(what + 1)]))
        hasLoops = true
        return n
    }
    private var hasLoops = false
    mutating func name(_ n: String, _ nodes: [Int]) { if !nodes.isEmpty { named.append((n, nodes)) } }

    // MARK: Writing

    /// The whole module, wrapped as Apple's tools do it.
    mutating func written(_ bodies: [Body], triple: String) -> [UInt8] {
        name("air.sampler_states", samplers.map { $0.node })
        // What records refer to has to be there before they are written.
        let void = type(.nothing), label = type(5, []), meta = type(16, [])
        var s = BitStream()
        for x in [0x42, 0x43, 0xC0, 0xDE] as [UInt64] { s.put(x, 8) }
        s.beginBlock(13, width: 5); s.record(1, text: "LLVM"); s.record(2, [0]); s.endBlock()
        s.beginBlock(8)
        s.record(1, [1])
        s.beginBlock(17); s.record(1, [types.count])
        for t in types { if !t.name.isEmpty { s.record(19, text: t.name) }; s.record(t.code, t.operands) }
        s.endBlock()
        // They name types, so they come after them.
        writeAttributes(&s)
        s.record(2, text: triple); s.record(3, text: AIR.layout)
        if functions.contains(where: { $0.isOutside }) { s.record(5, text: "air.externally_defined") }
        for g in globals {
            s.record(7, [g.type, g.space.number << 2 | 2 | (g.isConstant ? 1 : 0), g.start.map { number($0, 0, 0) + 1 } ?? 0, 3, log2(g.alignment) + 1, 0])
        }
        for f in functions { s.record(8, [f.type, 0, f.isOurs ? 0 : 1, f.effect == Effect.sizes.rawValue + 1 ? 3 : 0, f.effect, 0, f.isOutside ? 1 : 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]) }
        s.beginBlock(11)
        var last = -1
        for c in constants {
            if c.type != last { s.record(1, [c.type]); last = c.type }
            write(Record(code: c.code, operands: c.operands), &s, 0, 0)
        }
        s.endBlock()
        // The number that is usual for what is said about loops.
        if hasLoops { s.beginBlock(22); s.record(6, number: 18, text: "llvm.loop"); s.endBlock() }
        s.beginBlock(15)
        for m in metadata { if m.code == 1 { s.record(1, text: m.text) } else { write(Record(code: m.code, operands: m.operands), &s, 0, 0) } }
        for n in named { s.record(4, text: n.name); s.record(10, n.nodes) }
        s.endBlock()
        for b in bodies { write(b, &s) }
        s.beginBlock(14)
        for (i, g) in globals.enumerated() { s.record(1, number: number(Value(.global, i), 0, 0), text: g.name) }
        for (i, f) in functions.enumerated() { s.record(1, number: number(Value(.function, i), 0, 0), text: f.name) }
        s.endBlock()
        s.endBlock()
        _ = (void, label, meta)
        s.align()
        return s.bytes
    }

    private func write(_ b: Body, _ s: inout BitStream) {
        s.beginBlock(12, width: 4)
        s.record(1, [b.blockCount])
        // What is behind the constants: the parameters, then whatever makes a value.
        let first = globals.count + functions.count + constants.count
        var next = first + b.parameterCount
        for r in b.records { write(r, &s, next, first + b.parameterCount); if r.makesValue { next += 1 } }
        if !b.loops.isEmpty { s.beginBlock(16); for l in b.loops { s.record(11, [l.record, 18, l.node]) }; s.endBlock() }
        s.endBlock()
    }
    private func write(_ r: Record, _ s: inout BitStream, _ next: Int, _ results: Int) {
        s.beginRecord(r.code, count: r.operands.count)
        for o in r.operands {
            switch o {
            case .number(let n): s.putOperand(UInt64(truncatingIfNeeded: n))
            case .value(let v): s.putOperand(UInt64(number(v, next, results)))
            case .back(let v): s.putOperand(UInt64(UInt32(truncatingIfNeeded: next - number(v, next, results))))
            case .away(let v): s.putOperand(UInt64(signed: Int64(next - number(v, next, results))))
            }
        }
    }
    private func number(_ v: Value, _ next: Int, _ results: Int) -> Int {
        switch v.kind {
        case .global: v.index
        case .function: globals.count + v.index
        case .constant: globals.count + functions.count + v.index
        case .parameter: globals.count + functions.count + constants.count + v.index
        case .result: results + v.index
        }
    }

    /// What the functions of the GPU do, one group for each `Effect`, and one for ours.
    private func writeAttributes(_ s: inout BitStream) {
        // All are nounwind and willreturn. Besides: readnone; argmemonly readonly; the same and convergent; argmemonly; convergent; nothing; readnone speculatable nofree nosync mustprogress.
        let sets: [[Int]] = [[18, 61, 20], [18, 61, 45, 21], [18, 61, 45, 21, 43], [18, 61, 45], [18, 61, 43], [18, 61], [18, 61, 20, 53, 62, 63, 70]]
        s.beginBlock(10)
        for (i, kinds) in sets.enumerated() { s.record(3, [i + 1, 0xFFFF_FFFF] + kinds.flatMap { [0, $0] } + (i == Effect.sizes.rawValue ? [3] + "deferred-static-alloca-size".utf8.map { Int($0) } + [0] : [])) }
        for (i, c) in copies.enumerated() { s.record(3, [sets.count + 1 + i, c.parameter + 1, 6, 3, c.type]) }
        s.endBlock()
        s.beginBlock(9)
        for i in sets.indices { s.record(2, [i + 1]) }
        if !copies.isEmpty { s.record(2, copies.indices.map { sets.count + 1 + $0 }) }
        s.endBlock()
    }
}

/// The instructions of one function.
struct Body {
    var records: [Record] = [], parameterCount = 0, blockCount = 0
    /// What is said about loops, each at the jump that ends it.
    var loops: [(record: Int, node: Int)] = []
}

extension TextureShape {
    /// What the GPU's functions call it.
    var name: String { (isDepth ? "depth_" : "texture_") + ["1d", "2d", "cube", "3d"][Int(form.rawValue)] + (hasSamples ? "_ms" : "") + (isLayered ? "_array" : "") }
}

extension Space {
    var number: Int { switch self { case .thread: 0; case .device: 1; case .constant: 2; case .group: 3; case .tile: 4; case .ray: 5; case .payload: 6 } }
}

func log2(_ x: Int) -> Int { x.trailingZeroBitCount }

extension Constant {
    /// A whole number with its sign.
    var signed: Int64 {
        switch type.scalar {
        case .bool: bits.x == 0 ? 0 : -1
        case .int8, .uint8: Int64(Int8(truncatingIfNeeded: bits.x))
        case .int16, .uint16: Int64(Int16(truncatingIfNeeded: bits.x))
        case .int64, .uint64: Int64(bitPattern: bits.x)
        default: Int64(Int32(truncatingIfNeeded: bits.x))
        }
    }
}
