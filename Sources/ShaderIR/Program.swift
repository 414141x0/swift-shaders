// ShaderIR/Program.swift
// A program for a GPU, as a list of instructions. Every value is made once; blocks follow each other as they were written.

public enum Op: UInt8, BitwiseCopyable, Sendable {
    // Numbers. `a`, `b` and `c` are what they take.
    case add, subtract, multiply, divide, remainder, and, or, xor, shiftLeft, shiftRight
    case equal, notEqual, less, lessEqual
    /// `a` where the condition `c` is so, else `b`.
    case select
    /// The same number as another type, and the same bits as another type.
    case convert, reinterpret
    /// A function of `Function`.
    case call
    // Lanes. `x` is a lane, or up to four of them with four bits each; those from 8 on are of `b`.
    case splat, extract, insert, shuffle
    // Memory.
    /// `a` + `b` · `x` + `y` bytes.
    case address
    case load, store
    /// `x` is an `AtomicKind`; `a` a pointer, `b` the operand, `c` what a comparison expects.
    case atomic
    /// Room for `x` numbers of a thread, or of a group of threads.
    case room, groupRoom
    /// The struct of all arguments, an input of the stage (`x`), a sampler that is known (`x`, `y`: its bits).
    case arguments, input, fixedSampler
    /// The texture or sampler of field `x`, or number `a` of those that it has.
    case handle
    // Textures. `a` is the texture; `x` and `y` say where the other operands are.
    case sample, readTexture, writeTexture, textureSize
    // Meshes. Says `b` of corner or triangle `a`; `x` is a `MeshPart`, `y` which of its values. The other one is a pointer to what is handed on.
    case setMesh, payload
    // Threads.
    case barrier, discard
    // Blocks. `x` is a label; a branch goes to `x` if `a`, else to `y`.
    case block, jump, branch, leave, phi

    /// Whether it does something besides making a value.
    @inlinable public var hasEffect: Bool {
        switch self { case .store, .atomic, .writeTexture, .setMesh, .barrier, .discard, .block, .jump, .branch, .leave: true; default: false }
    }
    @inlinable public var takesMany: Bool { self == .phi || self == .leave || self == .sample || self == .readTexture || self == .writeTexture }
}

public enum Function: UInt8, BitwiseCopyable, Sendable {
    // Of numbers with a fraction. The first ones have a fast form.
    case sin, cos, tan, asin, acos, atan, atan2, sinh, cosh, tanh, exp, exp2, exp10, log, log2, log10, pow, powr
    case sqrt, rsqrt, floor, ceil, round, rint, trunc, fract, abs, min, max, clamp, saturate, fmod, ldexp
    case sign, fma, dot, mix
    // Of whole numbers.
    case popcount, clz, ctz, reverseBits, multiplyHigh, rotate, extractBits
    case packUnorm4x8, unpackUnorm4x8, packSnorm4x8, unpackSnorm4x8
    case any, all
    // How a value changes from one pixel to the next.
    case dfdx, dfdy, fwidth
    // Of all threads of a SIMD group, or of the four of a square.
    case simdSum, simdProduct, simdMin, simdMax, simdAnd, simdOr, simdXor, simdPrefixSum, simdPrefixSumInclusive, simdBroadcast, simdBroadcastFirst, simdShuffle, simdShuffleDown, simdShuffleUp
    case simdAny, simdAll, simdBallot, quadBroadcast, quadSum
    // Matrices of a SIMD group.
    case matrixLoad, matrixStore, matrixFill, matrixMultiply, matrixMultiplyAdd
    /// Whether the threads have to come to it together.
    @inlinable public var isOfMany: Bool { rawValue >= Function.dfdx.rawValue }
    @inlinable public var hasEffect: Bool { self == .matrixStore }
}

public enum MeshPart: Int32, BitwiseCopyable, Sendable { case position, cornerData, index, triangleData, triangleCount, gridSize }

public enum AtomicKind: Int32, BitwiseCopyable, Sendable { case load, store, exchange, compareExchange, add, subtract, min, max, and, or, xor }

public struct Instruction: BitwiseCopyable, Sendable {
    public var op: Op, function: Function, type: ValueType
    public var a: Ref, b: Ref, c: Ref
    /// What is known. Of those that take many operands: where the first is in `Program.operands`, and how many there are.
    public var x: Int32, y: Int32
    @inlinable public init(_ op: Op, _ type: ValueType, _ a: Ref = .none, _ b: Ref = .none, _ c: Ref = .none, x: Int32 = 0, y: Int32 = 0, function: Function = .sin) {
        (self.op, self.type, self.a, self.b, self.c, self.x, self.y, self.function) = (op, type, a, b, c, x, y, function)
    }
    @inlinable public var hasEffect: Bool { op.hasEffect || (op == .call && function.hasEffect) }
}

/// What a program is for.
public enum Stage: UInt8, Sendable { case kernel, vertex, fragment, object, mesh }

/// What a stage gets from the GPU, or from the stage before it.
public enum Input: Equatable, Sendable {
    case threadPosition, groupPosition, positionInGroup, indexInGroup, gridSize, groupSize, simdLane, simdIndex, simdWidth
    case vertex, instance
    /// Where the pixel is, in its middle.
    case position
    case frontFacing, pointCoordinate, sampleIndex
    /// What the corners gave, by number, and what a mesh shader gave for the whole triangle.
    case varying(Int, Blend), ofTriangle(Int)
    /// What is in target `n` already.
    case target(Int)
}

public enum Output: Equatable, Sendable { case position, pointSize, varying(Int), target(Int), depth }

/// How a value of three vertices becomes one of a pixel.
public enum Blend: UInt8, Sendable { case smooth, straight, flat }

/// What is in the struct of all arguments.
public struct Field: Equatable, Sendable {
    public enum Kind: UInt8, Sendable { case reads, writes, value, texture, sampler }
    public var kind: Kind, type: ValueType, offset: Int
    /// How many there are, and how far one is from the next in the memory that a buffer's pointer points to.
    public var count: Int, stride: Int
    /// How many values each thread writes at its own place; 0 if it writes anywhere.
    public var each: Int
    /// Whether it is a texture or a sampler, which a program only knows by a number.
    public var isHandle: Bool { kind == .texture || kind == .sampler }
    public init(kind: Kind, type: ValueType, offset: Int, count: Int = 1, stride: Int = 0, each: Int = 0) { (self.kind, self.type, self.offset, self.count, self.stride, self.each) = (kind, type, offset, count, stride, each) }
}

public struct Program: Sendable {
    public var name: String, stage: Stage
    public var instructions: [Instruction] = [], operands: [Ref] = [], constants: [Constant] = []
    public var inputs: [(Input, ValueType)] = [], outputs: [(Output, ValueType)] = []
    public var fields: [Field] = []
    /// How many bytes the struct of arguments has; what else the host adds comes after it.
    public var argumentBytes = 0
    /// How many buffers there are; for each the host says behind the arguments how much is in it, in 32 bits.
    public var bufferCount: Int { fields.reduce(0) { $0 + ($1.kind == .reads || $1.kind == .writes ? 1 : 0) } }
    public var countsOffset: Int { (argumentBytes + 3) & ~3 }
    /// Whether it tells when it was given an index that there isn't. Behind the numbers of the buffers is where it says so then: a pointer to five numbers, of which the
    /// first is 1 afterwards. Then come the number of the buffer, the index, how much there is, and which thread it was.
    public var reports = false
    public var reportOffset: Int { (countsOffset + 4 * bufferCount + 7) & ~7 }
    /// What the host has to write in all.
    public var hostBytes: Int { ((reports ? reportOffset + 8 : countsOffset + 4 * bufferCount) + 15) & ~15 }
    public var blockCount = 0
    /// Whether nothing may be computed in another order, and what isn't a number has to stay so.
    public var isPrecise = false
    /// What a mesh shader makes at most, and what each corner and each triangle has besides its place.
    public struct Mesh: Equatable, Sendable {
        public var corners: Int, triangles: Int, cornerData: [ValueType], triangleData: [ValueType]
        public init(corners: Int, triangles: Int, cornerData: [ValueType], triangleData: [ValueType]) { (self.corners, self.triangles, self.cornerData, self.triangleData) = (corners, triangles, cornerData, triangleData) }
    }
    public var mesh: Mesh?
    /// How much an object shader hands to its mesh shaders.
    public var payloadBytes = 0

    @inlinable public func type(of r: Ref) -> ValueType { r.isConstant ? constants[r.index].type : r.isInstruction ? instructions[r.index].type : .nothing }
}
