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
    /// `y` is what the place is a multiple of, if that is less than the size. `b` of `load` is whoever writes there before, if nobody else needs it.
    /// `c` of one that gives a pointer is how much there is where it leads. If that is nothing, it leads back to the place where it was found, so that nobody ever looks at address 0.
    case load, store
    /// Where the first number of `Program.tables[x]` is.
    case table
    /// `x` is an `AtomicKind`; `a` a pointer, `b` the operand, `c` what a comparison expects.
    case atomic
    /// Room for `x` numbers of a thread, or of a group of threads.
    case room, groupRoom
    /// The struct of all arguments, an input of the stage (`x`), a sampler that is known (`x`, `y`: its bits).
    case arguments, input, fixedSampler
    /// The texture or sampler of field `x`, or number `a` of those that it has. `c` is where the arguments are, if the program has none by itself.
    case handle
    // Textures. `a` is the texture; `x` and `y` say where the other operands are. `b` of `sample` is a `Look`, and `c` what a depth is compared with.
    // `b` of the others is whether it goes past what a core keeps. `c` of `readTexture` is a `PixelPair` if there are two, and that of `writeTexture` a `Rounding`.
    case sample, readTexture, writeTexture
    /// Whether all that `a` has looked at is in memory, of a texture that is only there in parts.
    case isThere
    /// The second one of two pixels that `a` has read.
    case otherPixel
    /// Puts what all pixels of the tile keep at `a` into the texture `b`, from the place `c` on. `x` is a `Rounding`.
    case copyTile
    /// `x` is a `TextureFact`. `b` is a level, or a sampler, and `c` the place where that one looks.
    case textureFact
    /// One number of a pixel that many threads can change. `x` and `y` say where the place, the layer, the operand and what is expected are, `b` is an `AtomicKind`.
    case textureAtomic
    /// What was written to the texture `a` can be read by the same thread from here on.
    case textureFence
    // Rays. `a` is a scene, or what came of one.
    /// What the ray hits first. `b` is a known `RayRules`; the operands are where the ray begins, its direction, the nearest and the farthest place, a mask and a time.
    /// If functions are called on the way, there are four more: where those are, what goes along with the ray, how many bytes that has, and what is asked for (see `Meeting`).
    case trace
    /// The same, but the program decides what counts as a hit: `step` goes to the next candidate and says if there is one, `answer` takes it (`x` is a `RayAnswer`, `b` the distance).
    case search, step, answer
    /// `x` is a `RayFact`; `y` is 0 for what was hit in the end, 1 for the candidate.
    case rayFact
    /// How many there are in a scene, and shape `b` of it.
    case sceneCount, sceneShape
    // What the GPU is to do later.
    /// Says something about command `b` of the list `a`. `c` is a known `CommandPart`.
    case command
    // Functions that the GPU chooses.
    /// Function `b` of the table `a`, with the operands. `c` says for each of its types what it is.
    case invoke
    // Pixels on their tile.
    /// Where pixel `a` is in the memory of the tile. `b` is which of its samples.
    case tilePixel
    /// Colour `x` of pixel `a` and its sample `b`, without leaving the tile.
    case readTarget, writeTarget
    /// What the corners gave (`a`), at another place in the pixel: `x` is a `Spot`, `b` says more; from 4 on, it is that of a corner.
    case interpolate
    // Meshes. Says `b` of corner or triangle `a`; `x` is a `MeshPart`, `y` which of its values. The other one is a pointer to what is handed on.
    case setMesh, payload
    // Sums that a SIMD group makes of products of matrices. `x` and `y` of `sums` say their `SumForm`, and `a` of the others is one of those.
    case sums
    /// Adds a product. The operands are where the left matrix is and how many numbers are from one row to the next, the same of the right one, and how many numbers of each there are to multiply.
    case addProduct
    /// How many of them a thread has, where number `b` of those is, and its row, its column and whether there is one at all.
    case sumCount, sumAt, placeOfSum
    // Threads.
    case barrier, discard
    /// Writes a line for the host: `Program.texts[c]`, with the operands where it says so. A single fraction goes as the bits of one with 64, in two numbers, since GPUs don't have those.
    case note
    /// Nothing moves across it. `x` is which memory, `y` an `Order` and, times 8, a `Reach`.
    case fence
    // Blocks. `x` is a label; a branch goes to `x` if `a`, else to `y`.
    case block, jump, branch, leave, phi
    /// Goes where the number `a` says. The operands are the label for all others, and then each number with its label. `Program.gatherChoices` makes it of branches.
    case choose

    /// Whether it does something besides making a value.
    @inlinable public var hasEffect: Bool {
        switch self { case .store, .atomic, .writeTexture, .textureAtomic, .textureFence, .search, .step, .answer, .command, .invoke, .note, .writeTarget, .setMesh, .copyTile, .addProduct, .barrier, .fence, .discard, .block, .jump, .branch, .choose, .leave: true; default: false }
    }
    @inlinable public var takesMany: Bool { switch self { case .phi, .leave, .sample, .readTexture, .writeTexture, .textureAtomic, .trace, .search, .command, .invoke, .note, .addProduct: true; default: false } }
}

public enum Function: UInt8, BitwiseCopyable, Sendable {
    // Of numbers with a fraction. The first ones have a fast form.
    case sin, cos, tan, asin, acos, atan, atan2, sinh, cosh, tanh, exp, exp2, exp10, log, log2, log10, pow, powr
    case sqrt, rsqrt, floor, ceil, round, rint, trunc, fract, abs, min, max, clamp, saturate, fmod
    case asinh, acosh, atanh, sinpi, cospi, tanpi, min3, max3, median3
    /// Scales by a power of two. `sincos` also writes the cosine to the pointer `b`.
    case ldexp, sincos
    /// `frexp` also writes the exponent to the pointer `b`.
    case frexp, ilogb, nextafter
    case sign, fma, dot, mix
    // Of whole numbers.
    case popcount, clz, ctz, reverseBits, multiplyHigh, rotate, extractBits
    case absDifference, addSaturated, subtractSaturated, halfSum, halfSumUp, multiplyHighAdd, multiplyAddSaturated, multiply24, multiplyAdd24
    /// Several numbers in few bits. The types say how wide the numbers are, `Packing` in which form. Those of eight numbers take two vectors, and give the one that `y` says.
    case pack, unpack
    /// Where in the picture something is that was drawn there with fewer pixels, and back. `b` is what the host knows about it, and `c` the layer.
    case inPicture, asDrawn
    case any, all
    // How a value changes from one pixel to the next.
    case dfdx, dfdy, fwidth
    // Of all threads of a SIMD group, or of the four of a square.
    case simdSum, simdProduct, simdMin, simdMax, simdAnd, simdOr, simdXor, simdPrefixSum, simdPrefixSumInclusive, simdPrefixProduct, simdPrefixProductInclusive
    case simdBroadcast, simdBroadcastFirst, simdShuffle, simdShuffleDown, simdShuffleUp, simdRotateDown, simdRotateUp, simdShuffleXor
    /// Also takes what comes in from beside the group.
    case simdFillDown, simdFillUp
    case simdAny, simdAll, simdIsFirst, simdIsHelper, simdBallot, simdActive
    case quadSum, quadProduct, quadMin, quadMax, quadAnd, quadOr, quadXor, quadPrefixSum, quadPrefixSumInclusive, quadPrefixProduct, quadPrefixProductInclusive
    case quadBroadcast, quadBroadcastFirst, quadShuffle, quadShuffleDown, quadShuffleUp, quadRotateDown, quadRotateUp, quadShuffleXor
    case quadFillDown, quadFillUp
    case quadAny, quadAll, quadIsFirst, quadIsHelper, quadBallot, quadActive
    // Matrices of a SIMD group.
    case matrixLoad, matrixStore, matrixFill, matrixMultiply, matrixMultiplyAdd
    /// Made of two numbers of each thread, and those two numbers of it.
    case matrixOfLanes, lanesOfMatrix
    /// Whether the threads have to come to it together.
    @inlinable public var isOfMany: Bool { rawValue >= Function.dfdx.rawValue }
    @inlinable public var hasEffect: Bool { self == .matrixStore }
    /// Whether it also writes to memory of its thread.
    @inlinable public var writesAside: Bool { self == .sincos || self == .frexp }
}

/// How several numbers are in few bits: from 0 to 1 or from −1 to 1, and how many bits each has.
public enum Packing: Int32, CaseIterable, BitwiseCopyable, Sendable {
    case unorm4x8, snorm4x8, srgb4x8, unorm2x16, snorm2x16, unorm10a2, snorm10a2, unorm565
    /// With an exponent: a sign, so many bits for the exponent, and so many behind the point.
    case e4m3x4, e5m2x4, e2m1x8
    /// Whether it says how to round, and what becomes of what is too large.
    @inlinable public var rounds: Bool { rawValue >= Packing.e4m3x4.rawValue }
}
/// What becomes of a number that lies between two that can be kept: what the GPU does by itself, the nearer one (the even one, if both are as near), or the one that is nearer to zero.
public enum Rounding: UInt32, BitwiseCopyable, Sendable { case usual, nearest, towardZero }
/// Two pixels that are read at once: the other one is on the right, or below.
public enum PixelPair: UInt32, BitwiseCopyable, Sendable { case across = 1, down }

/// How a texture is looked at: which of its levels fits, a certain one, so many more than fits, the one that fits such steps, or four pixels at once.
public enum Look: UInt32, BitwiseCopyable, Sendable { case fitting, level, bias, steps, gather }

/// What a command is told. Those with a stage give it memory, others say which pipeline it runs, and then there is what it does in the end.
public enum CommandPart: UInt32, CaseIterable, BitwiseCopyable, Sendable {
    case leaveDraw, drawPipeline, vertexMemory, fragmentMemory, objectMemory, meshMemory, draw, drawIndexed, drawMeshes
    case leaveKernel, kernelPipeline, kernelMemory, wait, dispatchThreads, dispatchGroups
}

public enum MeshPart: Int32, BitwiseCopyable, Sendable { case position, cornerData, index, triangleData, triangleCount, gridSize, clip, pointSize, layer, viewport, isHidden, number }

public enum AtomicKind: Int32, BitwiseCopyable, Sendable { case load, store, exchange, compareExchange, add, subtract, min, max, and, or, xor }
/// What may move across a fence, and who all see the same there.
public enum Order: Int32, BitwiseCopyable, Sendable { case relaxed = 0, acquire = 2, release, acquireRelease, sequential }
public enum Reach: Int32, BitwiseCopyable, Sendable { case thread, group, device, simdGroup = 4 }

public enum TextureFact: Int32, BitwiseCopyable, Sendable { case width, height, depth, layers, levels, samples, isMissing, level, levelUnclamped }
/// Where in a pixel a value is wanted.
public enum Spot: Int32, BitwiseCopyable, Sendable { case center, centroid, offset, sample }

/// The part of a product of matrices that a SIMD group makes, and how the matrices lie in memory.
public struct SumForm: Equatable, BitwiseCopyable, Sendable {
    /// What belongs to one of the matrices: the type of its numbers, and whether its rows are columns in memory.
    public struct Side: Equatable, BitwiseCopyable, Sendable {
        public var scalar: Scalar, isTurned: Bool
        @inlinable public init(_ scalar: Scalar, isTurned: Bool = false) { self.scalar = scalar; self.isTurned = isTurned }
    }
    /// Multiples of eight, and one of them of sixteen.
    public var rows: Int, columns: Int
    public var left: Side, right: Side
    @inlinable public init(rows: Int, columns: Int, left: Side, right: Side) { self.rows = rows; self.columns = columns; self.left = left; self.right = right }
    /// As `x` and `y` of an instruction.
    @inlinable public var bits: (Int32, Int32) {
        func bits(_ s: Side) -> Int32 { Int32(s.scalar.rawValue) | (s.isTurned ? 1 << 8 : 0) }
        return (Int32(rows | columns << 8), bits(left) | bits(right) << 16)
    }
    @inlinable public init(_ i: Instruction) {
        func side(_ b: Int32) -> Side { Side(Scalar(rawValue: UInt8(truncatingIfNeeded: b)) ?? .float, isTurned: b >> 8 & 1 != 0) }
        self.init(rows: Int(i.x & 0xFF), columns: Int(i.x >> 8 & 0xFF), left: side(i.y), right: side(i.y >> 16))
    }
}

/// How a ray is followed.
public struct RayRules: Equatable, BitwiseCopyable, Sendable {
    public enum Side: UInt32, BitwiseCopyable, Sendable { case none, front, back }
    public enum Opacity: UInt32, BitwiseCopyable, Sendable { case asBuilt, opaque, open }
    public struct Kinds: OptionSet, BitwiseCopyable, Sendable {
        public var rawValue: UInt32
        @inlinable public init(rawValue: UInt32) { self.rawValue = rawValue }
        @inlinable public static var triangles: Self { Self(rawValue: 1) }
        @inlinable public static var boxes: Self { Self(rawValue: 2) }
        @inlinable public static var curves: Self { Self(rawValue: 4) }
    }
    /// Whether the front of a triangle is where its corners go against the clock, and which side isn't seen.
    public var isFrontCounterclockwise = false, unseenSide = Side.none
    /// What can be in the scene, which makes it quicker, and what of it isn't seen.
    public var has: Kinds = [.triangles, .boxes], unseen: Kinds = []
    /// What isn't seen of what was built as opaque or open, and what everything counts as.
    public var unseenOpacity = Opacity.asBuilt, opacity = Opacity.asBuilt
    /// Whether anything ends the ray, and whether nothing in the scene was moved from where it was built.
    public var endsAnywhere = false, isInPlace = false
    public var hasTime = false
    /// How many instances can be on the way to a shape, from 1 to 15.
    public var levels: UInt32 = 1
    @inlinable public init() {}
    @inlinable public var bits: UInt32 {
        let sides = (isFrontCounterclockwise ? 1 : 0) | unseenSide.rawValue << 1 | has.rawValue << 3 | unseen.rawValue << 6
        return sides | unseenOpacity.rawValue << 9 | opacity.rawValue << 11 | (endsAnywhere ? 1 << 13 : 0) | (isInPlace ? 1 << 14 : 0) | (hasTime ? 1 << 15 : 0) | levels << 16
    }
    @inlinable public init(bits b: UInt32) {
        isFrontCounterclockwise = b & 1 != 0; unseenSide = Side(rawValue: b >> 1 & 3) ?? .none
        has = Kinds(rawValue: b >> 3 & 7); unseen = Kinds(rawValue: b >> 6 & 7)
        unseenOpacity = Opacity(rawValue: b >> 9 & 3) ?? .asBuilt; opacity = Opacity(rawValue: b >> 11 & 3) ?? .asBuilt
        endsAnywhere = b & 1 << 13 != 0; isInPlace = b & 1 << 14 != 0; hasTime = b & 1 << 15 != 0; levels = b >> 16 & 31
    }
}
/// What can be asked about a hit. What nobody asks for isn't worked out.
public enum RayFact: Int32, BitwiseCopyable, Sendable {
    /// `b` of `instance` and `label` is the level, if there are several, and `depth` how many of them lead to what was hit.
    case kind, distance, primitive, geometry, data, instance, label, depth, place, isFront
    /// The columns of two matrices.
    case toObject0, toObject1, toObject2, toObject3, toWorld0, toWorld1, toWorld2, toWorld3
    case alongCurve, origin, direction
    /// Whether a box that is a candidate is open, and how far away a curve is that is one.
    case isOpen, curveDistance
}
public enum RayAnswer: Int32, BitwiseCopyable, Sendable { case triangle, curve, box, stop }

/// What may become of fractions on the way to a faster program.
public enum MathMode: UInt8, BitwiseCopyable, Sendable {
    /// Sums may be taken in another order, and products and sums become one step. ∞ and what isn't a number stay what they are.
    case relaxed
    /// Besides, nothing is ∞ or not a number: if something is after all, anything may come out.
    case finite
    /// Everything is computed just as it is written.
    case precise
}

public struct Instruction: Equatable, BitwiseCopyable, Sendable {
    public var op: Op, function: Function
    public var math = MathMode.relaxed
    public var type: ValueType
    public var a: Ref, b: Ref, c: Ref
    /// What is known. Of those that take many operands: where the first is in `Program.operands`, and how many there are.
    public var x: Int32, y: Int32
    @inlinable public init(_ op: Op, _ type: ValueType, _ a: Ref = .none, _ b: Ref = .none, _ c: Ref = .none, x: Int32 = 0, y: Int32 = 0, function: Function = .sin) {
        (self.op, self.type, self.a, self.b, self.c, self.x, self.y, self.function) = (op, type, a, b, c, x, y, function)
    }
    @inlinable public var hasEffect: Bool { op.hasEffect || (op == .call && function.hasEffect) }
}

/// What a program is for.
public enum Stage: UInt8, Sendable {
    case kernel, vertex, fragment, object, mesh
    /// One that other programs call, and that the GPU chooses.
    case function
    /// One that the GPU calls on the way of a ray, see `Program.split`.
    case meeting
}

/// What a stage gets from the GPU, or from the stage before it.
public enum Input: Equatable, Sendable {
    case threadPosition, groupPosition, positionInGroup, indexInGroup, gridSize, groupSize, groupCount, simdLane, simdIndex, simdWidth, simdCount, quadLane, quadIndex
    case vertex, instance, firstVertex, firstInstance
    /// Which of several views it is for, and how many there are.
    case view, viewCount
    /// Where the pixel is, in its middle.
    case position
    case frontFacing, pointCoordinate, sampleIndex
    /// How near it is to each corner, which triangle it is, which samples of the pixel it covers, and where it is drawn.
    case barycentric(Spot), primitive, coverage, layer, viewport
    /// The same, without the samples that are hidden.
    case coverageLeft
    /// Memory `n` of the tile that the pixel or the thread is on: see `Program.tileRooms`.
    case tileRoom(Int)
    /// What an earlier shader left in the memory of the pixel: value `n` of it.
    case ofTile(Int)
    /// What the corners gave, by number, and what a mesh shader gave for the whole triangle.
    case varying(Int, Blend), ofTriangle(Int)
    /// What is in target `n` already.
    case target(Int)
    /// Number `n` of what a function is given.
    case parameter(Int)
    /// Where to tell of an index that there isn't: four numbers in a buffer of the host, which are 0 before. The first is 1 afterwards. Then come the number of the array,
    /// from 1 on, the index, and how much there is.
    case report
    /// Where the functions are that the GPU calls on the way of rays, and what it tells one of those.
    case rayFunctions, ofRay(RayInput)
}

public enum Output: Equatable, Sendable {
    case position, pointSize, varying(Int)
    /// How far the corner is on the side that is seen, where it is drawn, and by which view.
    case clip(Int), layer, viewport
    /// Whether a triangle of a mesh shader is left out, and what the pixels take for its number.
    case isHidden, number
    case target(Int)
    /// The other colour of target 0, by which its blending can go.
    case blend
    case depth(DepthHint), coverage, stencil
    /// Value `n` of what stays in the memory of the pixel.
    case ofTile(Int)
    /// What a function gives.
    case result
    /// Whether what a ray meets is taken, whether the ray goes on, and how far away a box is hit.
    case isTaken, goesOn, takenAt
}
/// What a shader promises about the depth that it gives: that it is never nearer, or never farther, than that of the triangle. So more can be left out before it runs.
public enum DepthHint: UInt8, Sendable { case any, farther, nearer }

/// How a value of three vertices becomes one of a pixel.
public struct Blend: Equatable, Sendable {
    public enum Way: UInt8, Sendable {
        /// As it would be seen in space, as it would be on the screen, and that of the first corner.
        case smooth, straight, flat
    }
    public var way: Way, spot: Spot
    /// Whether the shader says by itself where in the pixel it wants it.
    public var isOpen: Bool
    public init(_ way: Way, _ spot: Spot = .center, isOpen: Bool = false) { self.way = way; self.spot = spot; self.isOpen = isOpen }
    public static let smooth = Blend(.smooth), straight = Blend(.straight), flat = Blend(.flat)
}

/// What is in the struct of all arguments. After the pointer of each buffer there is a field that says how much is in it, in 32 bits.
public struct Field: Equatable, Sendable {
    public enum Kind: UInt8, Sendable { case reads, writes, value, texture, sampler, scene, functions, commands, pipeline }
    public var kind: Kind, type: ValueType, offset: Int
    /// How many there are, and how far one is from the next in the memory that a buffer's pointer points to.
    public var count: Int, stride: Int
    /// How many values each thread writes at its own place; 0 if it writes anywhere.
    public var each: Int
    /// Whether it is something that a program only knows by a number, and whether simulators bind it by itself.
    public var isHandle: Bool { kind != .reads && kind != .writes && kind != .value }
    public var isBound: Bool { kind == .texture || kind == .sampler }
    public init(kind: Kind, type: ValueType, offset: Int, count: Int = 1, stride: Int = 0, each: Int = 0) { (self.kind, self.type, self.offset, self.count, self.stride, self.each) = (kind, type, offset, count, stride, each) }
}

public struct Program: Sendable {
    public var name: String, stage: Stage
    public var instructions: [Instruction] = [], operands: [Ref] = [], constants: [Constant] = []
    public var inputs: [(Input, ValueType)] = [], outputs: [(Output, ValueType)] = []
    public var fields: [Field] = []
    /// Numbers that the program brings along, all lanes one after the other.
    public struct Table: Equatable, Sendable {
        public var type: ValueType, bits: [UInt64]
        public init(_ type: ValueType, _ bits: [UInt64]) { self.type = type; self.bits = bits }
    }
    public var tables: [Table] = [], texts: [String] = []
    /// How many bytes of each memory of a tile the program knows, by its number. The host has to give as much to all that are drawn there.
    public var tileRooms: [Int: Int] = [:]
    /// How many bytes the struct of arguments has.
    public var argumentBytes = 0
    /// What the host has to write in all.
    public var hostBytes: Int { (argumentBytes + 15) & ~15 }
    /// Whether it wants to know where to tell of an index that there isn't.
    public var reports: Bool { inputs.contains { $0.0 == .report } }
    public var blockCount = 0
    /// How many threads are in a group, if the program counts on it.
    public var group = 0
    /// Whether nothing may be computed in another order, and what isn't a number has to stay so.
    public var isPrecise = false
    /// What a mesh shader makes at most, and what each corner and each triangle has besides its place.
    public struct Mesh: Equatable, Sendable {
        /// How many corners each of its parts has: 1 for points, 2 for lines and 3 for triangles.
        public var corners: Int, triangles: Int, each: Int, cornerData: [ValueType], triangleData: [ValueType]
        /// What else there is of each corner and of each triangle.
        public var cornerOthers: [Output] = [], triangleOthers: [Output] = []
        public init(corners: Int, triangles: Int, each: Int = 3, cornerData: [ValueType], triangleData: [ValueType]) { (self.corners, self.triangles, self.each, self.cornerData, self.triangleData) = (corners, triangles, each, cornerData, triangleData) }
    }
    public var mesh: Mesh?
    /// What it is for, if the GPU calls it on the way of a ray.
    public var meeting: Meeting?
    /// How much an object shader hands to its mesh shaders, and how many groups of them it starts at most.
    public var payloadBytes = 0, mostMeshGroups = 0
    /// What each pixel keeps on its tile: the types, and where each is. A kernel that has it runs once for each tile.
    public struct Tile: Equatable, Sendable {
        public var types: [ValueType], offsets: [Int], byteCount: Int
        public init(_ types: [ValueType]) {
            self.types = types
            offsets = []
            var end = 0, largest = 1
            for t in types { let n = t.byteCount; end = (end + n - 1) / n * n; offsets.append(end); end += n; largest = max(largest, n) }
            byteCount = (end + largest - 1) / largest * largest
        }
        public var alignment: Int { types.map { $0.byteCount }.max() ?? 1 }
    }
    public var tile: Tile?
    /// The colours that a kernel for tiles reads and writes, by the number of their target.
    public var tileTargets: [Int: ValueType] = [:]
    /// Whether the kernel runs for each tile of a picture that is being drawn.
    public var isForTiles: Bool { stage == .kernel && (tile != nil || !tileTargets.isEmpty) }
    /// Whether the same numbers give the same place of a corner in every shader, and whether pixels that are hidden are left out before the shader runs, even if it does more than paint.
    public var isInvariant = false, testsFirst = false
    /// Whether two pixels at the same place wait for each other before they touch what the fragment shader reads and writes.
    public var isOrdered = false

    @inlinable public func type(of r: Ref) -> ValueType { r.isConstant ? constants[r.index].type : r.isInstruction ? instructions[r.index].type : .nothing }
}
