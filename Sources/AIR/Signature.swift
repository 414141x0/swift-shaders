// AIR/Signature.swift

import ShaderIR

/// What the parameters and the results of a program are as a function of LLVM, in their order. The type of the function, its body and its description all go by it.
struct Signature {
    enum Parameter: Equatable {
        /// What the GPU or an earlier stage gives, by its number in `Program.inputs`.
        case input(Int)
        /// All that an earlier shader kept in the memory of the pixel, as one struct.
        case kept
        /// The struct of all arguments, and a texture or a sampler that is bound by itself.
        case arguments, bound(field: Int)
        /// What a mesh shader fills, what an object shader says how many groups there are to, and what goes from one to the other.
        case mesh, grid, payload
        /// The colours of a tile, and what each of its pixels keeps.
        case colors, pixels
    }
    enum Result: Equatable {
        /// One of `Program.outputs`.
        case output(Int)
        /// Some that follow each other, as one array or one struct.
        case clips(first: Int, count: Int), kept(first: Int)
    }
    let parameters: [Parameter], results: [Result]

    init(_ p: Program, isBound: Bool) {
        var all: [Parameter] = []
        for (n, i) in p.inputs.enumerated() { if case .ofTile = i.0 { if !all.contains(.kept) { all.append(.kept) } } else { all.append(.input(n)) } }
        if !p.fields.isEmpty, p.stage != .meeting {
            all.append(.arguments)
            if isBound { for (n, f) in p.fields.enumerated() where f.isBound { all.append(.bound(field: n)) } }
        }
        if p.stage == .mesh { all.append(.mesh) } else if p.stage == .object { all.append(.grid) }
        if p.payloadBytes > 0 { all.append(.payload) }
        if p.isForTiles {
            if p.tile != nil { all.append(.pixels) } // First, because Metal's own checks look at no other one.
            if !p.tileTargets.isEmpty { all.append(.colors) }
        }
        parameters = all
        var results: [Result] = []
        for (n, o) in p.outputs.enumerated() {
            switch o.0 {
            case .clip(let k): if k == 0 { results.append(.clips(first: n, count: p.outputs.count { if case .clip = $0.0 { true } else { false } })) }
            case .ofTile(let k): if k == 0 { results.append(.kept(first: n)) }
            default: results.append(.output(n))
            }
        }
        self.results = results
    }

    func value(_ p: Parameter) -> Value { Value(.parameter, parameters.firstIndex(of: p) ?? 0) }

    /// The type of the function.
    func type(of p: Program, isBound: Bool, _ m: inout Module) -> Int {
        let given = parameters.enumerated().map { place, parameter -> Int in
            switch parameter {
            case .input(let n):
                switch p.inputs[n].0 {
                case .ofRay(.load): return m.pointer(to: m.structure([m.array(of: m.type(ValueType(.uint32, 4)), (p.meeting?.byteCount ?? 16) / 16)], packed: false), .ray)
                case .ofRay(.toObject), .ofRay(.toWorld): return m.copied(m.array(of: m.type(ValueType(.float, 3)), 4), parameter: place)
                default: return m.type(p.inputs[n].1)
                }
            case .kept: return m.structure((p.tile?.types ?? []).map { m.type($0) }, packed: false)
            case .arguments:
                let fields = p.fields.map { f in
                    var t = m.type(isBound && f.isBound ? ValueType(.uint64) : f.type)
                    // The compiler of the driver only finds these in a struct of their own.
                    if [.functions, .scene, .commands, .pipeline].contains(f.kind) { t = m.structure([t], packed: false) }
                    return f.count == 1 ? t : m.array(of: t, f.count)
                }
                return m.pointer(to: m.structure(fields, packed: false), .constant)
            case .bound(let n):
                let f = p.fields[n], t = m.type(f.type)
                return f.count == 1 ? t : m.copied(m.array(of: t, f.count), parameter: place)
            case .mesh: return m.meshHandle()
            case .grid: return m.gridHandle()
            case .payload: return m.pointer(to: m.structure([m.array(of: m.type(ValueType(.uint32, 4)), (p.payloadBytes + 15) / 16)], packed: false), .payload)
            case .colors, .pixels: return m.pixelHandle()
            }
        }
        return m.function(resultType(p, &m), given)
    }
    func resultType(_ p: Program, _ m: inout Module) -> Int {
        let all = results.map { type(of: $0, p, &m) }
        return all.count == 1 ? all[0] : all.isEmpty ? m.type(.nothing) : m.structure(all, packed: true)
    }
    func type(of r: Result, _ p: Program, _ m: inout Module) -> Int {
        switch r {
        case .output(let n): m.type(p.outputs[n].1)
        case .clips(_, let count): m.array(of: m.type(ValueType(.float)), count)
        case .kept: m.structure((p.tile?.types ?? []).map { m.type($0) }, packed: false)
        }
    }
}
