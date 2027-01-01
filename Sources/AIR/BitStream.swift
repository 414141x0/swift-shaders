// AIR/BitStream.swift
// LLVM's bitcode is a stream of bits: blocks in blocks, with records of numbers in them.

struct BitStream {
    private(set) var bytes: [UInt8] = []
    private var open: UInt64 = 0, filled: UInt64 = 0
    /// How many bits say what comes next, in this block and in those around it, and where their length has to be written.
    private var width: UInt64 = 2, blocks: [(width: UInt64, start: Int)] = []

    mutating func put(_ value: UInt64, _ bits: UInt64) {
        open |= value &<< filled
        filled += bits
        while filled >= 8 { bytes.append(UInt8(truncatingIfNeeded: open)); open >>= 8; filled -= 8 }
    }
    /// A number in pieces of `bits`, the lowest first, each with a bit that says whether more follow.
    mutating func putPieces(_ value: UInt64, _ bits: UInt64) {
        var v = value
        let more = UInt64(1) << (bits - 1)
        while v >= more { put(v & (more - 1) | more, bits); v >>= bits - 1 }
        put(v, bits)
    }
    mutating func align() {
        if filled > 0 { put(0, 8 - filled) }
        while bytes.count & 3 != 0 { bytes.append(0) }
    }
    private mutating func putWord(_ x: Int, at i: Int) { for k in 0..<4 { bytes[i + k] = UInt8(truncatingIfNeeded: x >> (8 * k)) } }

    mutating func beginBlock(_ id: Int, width w: UInt64 = 3) {
        put(1, width); putPieces(UInt64(id), 8); putPieces(w, 4); align()
        blocks.append((width, bytes.count))
        for _ in 0..<4 { bytes.append(0) }
        width = w
    }
    mutating func endBlock() {
        put(0, width); align()
        let b = blocks.removeLast()
        putWord((bytes.count - b.start - 4) / 4, at: b.start)
        width = b.width
    }
    mutating func beginRecord(_ code: Int, count: Int) { put(3, width); putPieces(UInt64(code), 6); putPieces(UInt64(count), 6) }
    mutating func putOperand(_ x: UInt64) { putPieces(x, 6) }
    mutating func record(_ code: Int, _ operands: [Int]) {
        beginRecord(code, count: operands.count)
        for x in operands { putOperand(UInt64(truncatingIfNeeded: x)) }
    }
    /// A text, if need be with a number before it.
    mutating func record(_ code: Int, number: Int? = nil, text: String) {
        let text = text.utf8
        beginRecord(code, count: text.count + (number == nil ? 0 : 1))
        if let number { putOperand(UInt64(number)) }
        for x in text { putOperand(UInt64(x)) }
    }
}

extension UInt64 {
    /// A signed number with its sign in the lowest bit.
    init(signed x: Int64) { self = x >= 0 ? UInt64(x) << 1 : UInt64(bitPattern: 0 &- x) << 1 | 1 }
}
