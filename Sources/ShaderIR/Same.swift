// ShaderIR/Same.swift
// Whether two programs are the same, so that what was made of one needn't be made of the other.

extension Program {
    /// A number that is the same for the same programs, and that hardly two others share. Names don't count.
    public var key: UInt64 {
        var k = Key()
        k.add(UInt64(stage.rawValue) | UInt64(truncatingIfNeeded: group) << 8 | (isPrecise ? 1 << 32 : 0), UInt64(truncatingIfNeeded: blockCount))
        for i in instructions.indices {
            let n = instructions[i]
            k.add(UInt64(n.op.rawValue) | UInt64(n.function.rawValue) << 8 | UInt64(n.math.rawValue) << 16 | UInt64(n.type.bits) << 32, UInt64(UInt32(bitPattern: n.a.rawValue)) | UInt64(UInt32(bitPattern: n.b.rawValue)) << 32)
            k.add(UInt64(UInt32(bitPattern: n.c.rawValue)), UInt64(UInt32(bitPattern: n.x)) | UInt64(UInt32(bitPattern: n.y)) << 32)
        }
        for o in operands { k.add(UInt64(UInt32(bitPattern: o.rawValue)), 1) }
        for i in constants.indices { let c = constants[i]; k.add(UInt64(c.type.bits), c.bits.x ^ c.bits.w &* 3); k.add(c.bits.y, c.bits.z) }
        for f in fields { k.add(UInt64(f.kind.rawValue) | UInt64(f.type.bits) << 32, UInt64(truncatingIfNeeded: f.stride) << 32 | UInt64(truncatingIfNeeded: f.count)) }
        for t in tables { k.add(UInt64(t.type.bits), UInt64(t.bits.count)); for b in t.bits { k.add(b, 2) } }
        return k.end
    }
    /// Whether they do the same. Their names may be others.
    public func isSame(as o: Program) -> Bool {
        stage == o.stage && group == o.group && isPrecise == o.isPrecise && instructions == o.instructions && operands == o.operands && constants == o.constants
            && Self.same(inputs, o.inputs) && Self.same(outputs, o.outputs) && fields == o.fields && tables == o.tables && Self.same(texts, o.texts)
            && argumentBytes == o.argumentBytes && mesh == o.mesh && meeting == o.meeting && payloadBytes == o.payloadBytes && mostMeshGroups == o.mostMeshGroups && tile == o.tile
            && tileRooms == o.tileRooms && tileTargets == o.tileTargets && isInvariant == o.isInvariant && testsFirst == o.testsFirst && isOrdered == o.isOrdered
    }
    private static func same<T: Equatable>(_ a: [(T, ValueType)], _ b: [(T, ValueType)]) -> Bool {
        if a.count != b.count { return false }
        for i in a.indices where a[i].0 != b[i].0 || a[i].1 != b[i].1 { return false }
        return true
    }
    /// Byte by byte, without the tables that comparing letters needs.
    private static func same(_ a: [String], _ b: [String]) -> Bool {
        if a.count != b.count { return false }
        for i in a.indices where !a[i].utf8.elementsEqual(b[i].utf8) { return false }
        return true
    }
}

/// Mixes numbers into one: each pair is multiplied in 128 bits, and the halves are put on top of each other.
struct Key {
    var end: UInt64 = 0x9E37_79B9_7F4A_7C15
    @inline(__always) mutating func add(_ a: UInt64, _ b: UInt64) {
        let (high, low) = (a ^ end ^ 0xA076_1D64_78BD_642F).multipliedFullWidth(by: b ^ 0xE703_7ED1_A0B4_28DB ^ (end &<< 32 | end &>> 32))
        end = high ^ low
    }
}
extension ValueType { var bits: UInt32 { UInt32(form.rawValue) | UInt32(scalar.rawValue) << 8 | UInt32(lanes) << 16 | UInt32(detail) << 24 } }
