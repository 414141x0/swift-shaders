// Shaders/Groups.swift
// What threads do together that go through the program side by side: those of a SIMD group, and the four of a square.

import ShaderIR

/// Threads that go side by side. See `SIMDGroup` and `QuadGroup`.
public protocol ThreadBand: Sendable {
    /// What has one bit for each thread.
    associatedtype LaneBits: HostInteger
    static var isQuad: Bool { get }
}
/// What the threads of a SIMD group have together, which are 32 on today's GPUs. All of them have to come there.
public enum SIMDGroup: ThreadBand { public typealias LaneBits = UInt64; public static var isQuad: Bool { false } }
/// The same for four threads: in a shader for pixels they are a square, and elsewhere each four of a SIMD group.
public enum QuadGroup: ThreadBand { public typealias LaneBits = UInt16; public static var isQuad: Bool { true } }

extension ThreadBand {
    private static func all<V: ShaderValue>(_ simd: Function, _ quad: Function, _ a: Node = .none, _ b: Node = .none, _ c: Node = .none) -> V { V(isQuad ? quad : simd, a, b, c) }

    public static func sum<V: NumberValue>(_ x: V) -> V { all(.simdSum, .quadSum, x.node) }
    public static func product<V: NumberValue>(_ x: V) -> V { all(.simdProduct, .quadProduct, x.node) }
    public static func min<V: NumberValue>(_ x: V) -> V { all(.simdMin, .quadMin, x.node) }
    public static func max<V: NumberValue>(_ x: V) -> V { all(.simdMax, .quadMax, x.node) }
    public static func and<V: IntegerValue>(_ x: V) -> V { all(.simdAnd, .quadAnd, x.node) }
    public static func or<V: IntegerValue>(_ x: V) -> V { all(.simdOr, .quadOr, x.node) }
    public static func xor<V: IntegerValue>(_ x: V) -> V { all(.simdXor, .quadXor, x.node) }
    /// The sum of those before this one, and with this one.
    public static func sumBefore<V: NumberValue>(_ x: V) -> V { all(.simdPrefixSum, .quadPrefixSum, x.node) }
    public static func sumUpTo<V: NumberValue>(_ x: V) -> V { all(.simdPrefixSumInclusive, .quadPrefixSumInclusive, x.node) }
    public static func productBefore<V: NumberValue>(_ x: V) -> V { all(.simdPrefixProduct, .quadPrefixProduct, x.node) }
    public static func productUpTo<V: NumberValue>(_ x: V) -> V { all(.simdPrefixProductInclusive, .quadPrefixProductInclusive, x.node) }

    /// What the first thread has that is still there.
    public static func first<V: NumberValue>(_ x: V) -> V { all(.simdBroadcastFirst, .quadBroadcastFirst, x.node) }
    /// What the thread on another lane has. There have to be as many lanes. If it is the same lane for all threads, `onLane:` with a number of Swift is quicker.
    public static func value<V: NumberValue>(of x: V, onLane lane: ushort) -> V { all(.simdShuffle, .quadShuffle, x.node, lane.node) }
    public static func value<V: NumberValue>(of x: V, onLane lane: Int) -> V { all(.simdBroadcast, .quadBroadcast, x.node, ushort(lane).node) }
    /// What the thread has that is `n` lanes ahead, or behind. Beyond the end nobody knows, unless it `wraps` around.
    public static func value<V: NumberValue>(of x: V, ahead n: ushort, wraps: Bool = false) -> V { wraps ? all(.simdRotateDown, .quadRotateDown, x.node, n.node) : all(.simdShuffleDown, .quadShuffleDown, x.node, n.node) }
    public static func value<V: NumberValue>(of x: V, behind n: ushort, wraps: Bool = false) -> V { wraps ? all(.simdRotateUp, .quadRotateUp, x.node, n.node) : all(.simdShuffleUp, .quadShuffleUp, x.node, n.node) }
    /// The same, but what comes in from beyond the end is the beginning (or the end) of `next`.
    public static func value<V: NumberValue>(of x: V, ahead n: ushort, then next: V) -> V { all(.simdFillDown, .quadFillDown, x.node, next.node, n.node) }
    public static func value<V: NumberValue>(of x: V, behind n: ushort, after last: V) -> V { all(.simdFillUp, .quadFillUp, x.node, last.node, n.node) }
    /// What the thread has whose lane differs in the bits of `mask`.
    public static func value<V: NumberValue>(of x: V, acrossBits mask: ushort) -> V { all(.simdShuffleXor, .quadShuffleXor, x.node, mask.node) }

    public static func any(_ x: bool) -> bool { all(.simdAny, .quadAny, x.node) }
    public static func all(_ x: bool) -> bool { all(.simdAll, .quadAll, x.node) }
    /// Whether it is the first thread that is still there: for what has to be done once.
    public static var isFirst: bool { all(.simdIsFirst, .quadIsFirst) }
    /// Whether the thread is only there to help its neighbours, next to the edge of a triangle. What it writes isn't written.
    public static var isHelper: bool { all(.simdIsHelper, .quadIsHelper) }
    /// The lanes where something is so, and those that are still there, as one bit each.
    public static func lanes(where x: bool) -> Value<LaneBits> { all(.simdBallot, .quadBallot, x.node) }
    public static var lanes: Value<LaneBits> { all(.simdActive, .quadActive) }
}
