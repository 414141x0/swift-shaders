// AIR/Lowering+Functions.swift

import ShaderIR

extension Lowering {
    mutating func callFunction(_ i: Instruction, _ m: inout Module) -> Value {
        switch i.function {
        case .matrixLoad, .matrixStore, .matrixFill, .matrixMultiply, .matrixMultiplyAdd, .matrixOfLanes, .lanesOfMatrix: return matrix(i, &m)
        case .pack, .unpack: if let p = Packing(rawValue: i.x), p.rounds { return i.function == .pack ? pack(i, p, &m) : unpack(i, p, &m) }
        default: break
        }
        if i.function == .rotate, i.type.scalar.byteCount == 2 { return turned(i, &m) }
        // The GPU only adds and multiplies `bfloat`. Everything else goes by way of `float`.
        // Ones are counted in 32 bits: in fewer, the M4 also counts some of what is above them if a number is compared as well (Metal 32023.922 with macOS 27.3).
        // Whoever wants it exact gets a sine of 16 bits by way of `float` too. The A14's own is off by a tenth far from zero.
        let isExact = isPrecise && i.function.isCurve
        func wide(_ t: ValueType) -> ValueType { t.scalar == .bfloat || isExact && t.scalar == .half ? t.with(.float) : i.function == .popcount && t.scalar.byteCount < 4 ? t.with(.uint32) : t }
        var types: [Int] = [], values: [Value] = []
        for r in [i.a, i.b, i.c] where r != .none {
            let t = type(r), v = value(r, &m)
            types.append(m.type(wide(t)))
            // What is counted is without a sign.
            values.append(t.form != .number ? v : convert(v, i.function == .popcount ? t.with(t.scalar.byteCount == 1 ? .uint8 : t.scalar.byteCount == 2 ? .uint16 : t.scalar) : t, wide(t), &m))
        }
        let isFast = type(i.a).scalar == .float && !isPrecise && i.function.hasFastForm, of = wide(type(i.a)), t = wide(i.type), s = Lowering.suffix(of), name = i.function.airName
        var k = key(i, of) | (isPrecise ? 1 << 47 : 0)
        switch i.function {
        case .clz, .ctz: types.append(m.type(.bool)); values.append(m.flag(false))
        case .simdFillDown, .simdFillUp, .quadFillDown, .quadFillUp:
            // How many lanes there are, which is where the other value begins.
            let short = ValueType(.uint16), isQuad = i.function == .quadFillDown || i.function == .quadFillUp
            types.append(m.type(short))
            values.append(isQuad ? m.constant(Constant(short, [4, 0, 0, 0])) : call(m.declared(1 << 46, .none, m.type(short), []) { "air.get_simdgroup_size.i16" }, []))
        case .pack: k |= UInt64(i.x) << 40
        case .unpack: k = key(i, t) | UInt64(i.x) << 40
        default: break
        }
        let f = m.declared(k, i.function.isOfMany ? .threads : i.function.writesAside ? .writes : .none, m.type(t), types) {
            switch i.function {
            case .simdBallot, .simdActive: return "air." + name + ".i64"
            case .quadBallot, .quadActive, .simdIsFirst, .simdIsHelper, .quadIsFirst, .quadIsHelper: return "air." + name
            case .any, .all, .simdAny, .simdAll, .quadAny, .quadAll: return "air." + name + (of.lanes == 1 ? "" : s)
            case .pack: return "air.pack." + Lowering.form(i.x) + s
            case .unpack: return "air.unpack." + Lowering.form(i.x) + Lowering.suffix(t)
            case .inPicture, .asDrawn: return "air." + name + s + ".p2i8.i32"
            default: break
            }
            if of.scalar.isFloat { return "air." + (isFast ? "fast_" : "") + (i.function.isOfAll ? "f" : "") + name + s }
            return "air." + name + (i.function.minds ? Lowering.sign(of) : "") + s
        }
        let result = call(f, values, flags: t.scalar.isFloat && t.form == .number ? flags : 0)
        return t.form == .number ? convert(result, t, i.type, &m) : result
    }
    /// What Metal calls a way of packing.
    private static func form(_ x: Int32) -> String {
        switch Packing(rawValue: x) ?? .unorm4x8 {
        case .unorm4x8: "unorm4x8"; case .snorm4x8: "snorm4x8"; case .srgb4x8: "unorm4x8.srgb"; case .unorm2x16: "unorm2x16"; case .snorm2x16: "snorm2x16"
        case .unorm10a2: "unorm.rgb10a2"; case .snorm10a2: "snorm.rgb10a2"; case .unorm565: "unorm.rgb565"
        case .e4m3x4: "f.pn4e4m3"; case .e5m2x4: "f.pn4e5m2"; case .e2m1x8: "f.pn8e2m1"
        }
    }

    /// Numbers with an exponent in few bits. `y` says how they are rounded, and from the ninth bit on whether what is too large becomes the largest. `a` has the first four numbers, and `b` the others.
    private mutating func pack(_ i: Instruction, _ p: Packing, _ m: inout Module) -> Value {
        let half = type(i.a), isEight = p == .e2m1x8, all = isEight ? ValueType(half.scalar, 8) : half, bytes = ValueType(.uint8, 4), byte = ValueType(.uint8)
        let x = isEight ? make(8, [.back(value(i.a, &m)), .back(value(i.b, &m)), .back(m.count(8))]) : value(i.a, &m)
        let f = m.declared(key(i, half) | UInt64(i.x) << 40, .none, m.type(bytes), [m.type(all), m.type(byte), m.type(byte)]) { "air.pack." + Lowering.form(i.x) + ".f" + Lowering.suffix(all) }
        func small(_ x: Int32) -> Value { m.constant(Constant(byte, [UInt64(x), 0, 0, 0])) }
        return cast(11, call(f, [x, small(i.y & 255), small(i.y >> 8)]), m.type(i.type))
    }
    /// `y` is 1 for the last four of eight numbers.
    private mutating func unpack(_ i: Instruction, _ p: Packing, _ m: inout Module) -> Value {
        let isEight = p == .e2m1x8, all = isEight ? ValueType(i.type.scalar, 8) : i.type, bytes = ValueType(.uint8, 4)
        let f = m.declared(key(i, i.type) | UInt64(i.x) << 40, .none, m.type(all), [m.type(bytes)]) { "air.unpack." + Lowering.form(i.x) + ".f" + Lowering.suffix(all) }
        let x = call(f, [cast(11, value(i.a, &m), m.type(bytes))])
        return isEight ? make(8, [.back(x), .back(m.undefined(m.type(all))), .back(m.constant(Constant(ValueType(.uint32, 4), i.y == 1 ? [4, 5, 6, 7] : [0, 1, 2, 3])))]) : x
    }

    /// Matrices of a SIMD group. Of those that go to memory or come from there, `x` or `c` is how many numbers are from one row to the next, and `y` is 1 if rows are columns.
    private mutating func matrix(_ i: Instruction, _ m: inout Module) -> Value {
        let t = i.type, of = type(i.a), a = value(i.a, &m), s = Lowering.suffix(of), k = key(i, of)
        switch i.function {
        case .matrixLoad, .matrixStore:
            let isLoad = i.function == .matrixLoad, pointer = isLoad ? of : type(i.b), matrix = isLoad ? t : of, pair = ValueType(.int64, 2), w = m.type(pair)
            var size = m.pair(Int(i.x), 8), step = m.pair(1, Int(i.x))
            if i.y == 1 { size = m.pair(8, Int(i.x)); step = m.pair(Int(i.x), 1) }
            if i.c != .none {
                let row = cast(1, value(i.c, &m), m.type(ValueType(.uint64))), isTurned = i.y == 1
                size = insert(m.pair(8, 8), row, m.int(isTurned ? 1 : 0)); step = insert(m.pair(1, 1), row, m.int(isTurned ? 0 : 1))
            }
            let values = (isLoad ? [a] : [a, value(i.b, &m)]) + [size, step, m.zero(pair)], types = (isLoad ? [m.type(of)] : [m.type(of), m.type(pointer)]) + [w, w, w]
            let f = m.declared(key(i, pointer), .threads, m.type(isLoad ? t : .nothing), types) {
                "air.simdgroup_matrix_8x8_" + (isLoad ? "load" : "store") + Lowering.suffix(matrix) + ".p\(pointer.space.number)" + Lowering.suffix(matrix.lane).dropFirst()
            }
            return call(f, values, makesValue: isLoad)
        case .matrixOfLanes, .lanesOfMatrix:
            // Each thread has two of the 64 numbers in its registers. In memory, they are at the beginning of its matrix.
            let isMade = i.function == .matrixOfLanes, all = isMade ? t : of, two = isMade ? of : t, size = 64 * of.scalar.byteCount
            let whole = room(m.type(all), alignment: size, &m), mine = cast(11, whole, m.pointer(to: m.type(two), .thread))
            store(a, of, at: isMade ? mine : whole, alignment: size)
            return load(t, isMade ? whole : mine, &m, alignment: size)
        case .matrixFill: return call(m.declared(k, .threads, m.type(t), [m.type(of)]) { "air.simdgroup_matrix_8x8_init_diag" + Lowering.suffix(t) + s }, [a])
        default:
            let all = m.type(of), c = i.c == .none ? m.zero(t) : value(i.c, &m)
            return call(m.declared(UInt64(Function.matrixMultiply.rawValue) << 48 | 1 << 60 | UInt64(of.key), .threads, all, [all, all, all]) { "air.simdgroup_matrix_8x8_multiply_accumulate" + s + s + s + s }, [a, value(i.b, &m), c], flags: flags)
        }
    }

    /// Calls a function that the GPU chooses from a table.
    mutating func invoke(_ i: Instruction, _ m: inout Module) -> Value {
        let table = type(i.a), byte = ValueType(.int8), all = (0..<Int(i.y)).map { operand(i, $0) }
        let f = m.declared(key(i, table), .reads, m.type(.pointer(to: byte, in: .thread)), [m.type(table), m.type(.uint)]) { "air.get_function_pointer_visible_function_table" }
        let place = call(f, [value(i.a, &m), value(i.b, &m)]), t = m.function(m.type(i.type), all.map { m.type(type($0)) })
        return call((cast(11, place, m.pointer(to: t, .thread)), t), all.map { value($0, &m) }, makesValue: i.type != .nothing)
    }
}

extension Function {
    /// Whether there is a quicker form that is a little less exact.
    var hasFastForm: Bool { rawValue <= Function.sincos.rawValue }
    /// Whether it is worked out step by step, such as a sine.
    var isCurve: Bool { rawValue <= Function.powr.rawValue || Function.asinh.rawValue...Function.tanpi.rawValue ~= rawValue }
    /// Whether the one for numbers with a fraction has an f before its name.
    var isOfAll: Bool { switch self { case .abs, .min, .max, .min3, .max3, .median3: true; default: false } }
    /// Whether the function for whole numbers says in its name whether they have a sign.
    var minds: Bool { switch self { case .popcount, .clz, .ctz, .reverseBits, .rotate: false; default: true } }
    var airName: String {
        switch self {
        case .sin: "sin"; case .cos: "cos"; case .tan: "tan"; case .asin: "asin"; case .acos: "acos"; case .atan: "atan"; case .atan2: "atan2"; case .sinh: "sinh"; case .cosh: "cosh"; case .tanh: "tanh"
        case .exp: "exp"; case .exp2: "exp2"; case .exp10: "exp10"; case .log: "log"; case .log2: "log2"; case .log10: "log10"; case .pow: "pow"; case .powr: "powr"; case .sqrt: "sqrt"; case .rsqrt: "rsqrt"
        case .floor: "floor"; case .ceil: "ceil"; case .round: "round"; case .rint: "rint"; case .trunc: "trunc"; case .fract: "fract"; case .abs: "abs"; case .min: "min"; case .max: "max"
        case .clamp: "clamp"; case .saturate: "saturate"; case .fmod: "fmod"; case .asinh: "asinh"; case .acosh: "acosh"; case .atanh: "atanh"; case .sinpi: "sinpi"; case .cospi: "cospi"; case .tanpi: "tanpi"
        case .min3: "min3"; case .max3: "max3"; case .median3: "median3"; case .ldexp: "ldexp"; case .sincos: "sincos"; case .frexp: "frexp"; case .ilogb: "ilogb"; case .nextafter: "nextafter"
        case .sign: "sign"; case .fma: "fma"; case .dot: "dot"; case .mix: "mix"
        case .popcount: "popcount"; case .clz: "clz"; case .ctz: "ctz"; case .reverseBits: "reverse_bits"; case .multiplyHigh: "mul_hi"; case .rotate: "rotate"; case .extractBits: "extract_bits"
        case .absDifference: "abs_diff"; case .addSaturated: "add_sat"; case .subtractSaturated: "sub_sat"; case .halfSum: "hadd"; case .halfSumUp: "rhadd"; case .multiplyHighAdd: "mad_hi"
        case .multiplyAddSaturated: "mad_sat"; case .multiply24: "mul24"; case .multiplyAdd24: "mad24"; case .pack: "pack"; case .unpack: "unpack"; case .inPicture: "map_physical_to_screen_coordinates"; case .asDrawn: "map_screen_to_physical_coordinates"; case .any: "any"; case .all: "all"
        case .dfdx: "dfdx"; case .dfdy: "dfdy"; case .fwidth: "fwidth"
        case .simdSum: "simd_sum"; case .simdProduct: "simd_product"; case .simdMin: "simd_min"; case .simdMax: "simd_max"; case .simdAnd: "simd_and"; case .simdOr: "simd_or"; case .simdXor: "simd_xor"
        case .simdPrefixSum: "simd_prefix_exclusive_sum"; case .simdPrefixSumInclusive: "simd_prefix_inclusive_sum"
        case .simdPrefixProduct: "simd_prefix_exclusive_product"; case .simdPrefixProductInclusive: "simd_prefix_inclusive_product"
        case .simdBroadcast: "simd_broadcast"; case .simdBroadcastFirst: "simd_broadcast_first"; case .simdShuffle: "simd_shuffle"; case .simdShuffleDown: "simd_shuffle_down"; case .simdShuffleUp: "simd_shuffle_up"
        case .simdRotateDown: "simd_shuffle_rotate_down"; case .simdRotateUp: "simd_shuffle_rotate_up"; case .simdShuffleXor: "simd_shuffle_xor"
        case .simdFillDown: "simd_shuffle_and_fill_down"; case .simdFillUp: "simd_shuffle_and_fill_up"
        case .simdAny: "simd_any"; case .simdAll: "simd_all"; case .simdIsFirst: "simd_is_first"; case .simdIsHelper, .quadIsHelper: "simd_is_helper_thread"; case .simdBallot: "simd_ballot"; case .simdActive: "simd_active_threads_mask"
        case .quadSum: "quad_sum"; case .quadProduct: "quad_product"; case .quadMin: "quad_min"; case .quadMax: "quad_max"; case .quadAnd: "quad_and"; case .quadOr: "quad_or"; case .quadXor: "quad_xor"
        case .quadPrefixSum: "quad_prefix_exclusive_sum"; case .quadPrefixSumInclusive: "quad_prefix_inclusive_sum"
        case .quadPrefixProduct: "quad_prefix_exclusive_product"; case .quadPrefixProductInclusive: "quad_prefix_inclusive_product"
        case .quadBroadcast: "quad_broadcast"; case .quadBroadcastFirst: "quad_broadcast_first"; case .quadShuffle: "quad_shuffle"; case .quadShuffleDown: "quad_shuffle_down"; case .quadShuffleUp: "quad_shuffle_up"
        case .quadRotateDown: "quad_shuffle_rotate_down"; case .quadRotateUp: "quad_shuffle_rotate_up"; case .quadShuffleXor: "quad_shuffle_xor"
        case .quadFillDown: "quad_shuffle_and_fill_down"; case .quadFillUp: "quad_shuffle_and_fill_up"
        case .quadAny: "quad_any"; case .quadAll: "quad_all"; case .quadIsFirst: "quad_is_first"; case .quadBallot: "quad_ballot"; case .quadActive: "quad_active_threads_mask"
        case .matrixLoad, .matrixStore, .matrixFill, .matrixMultiply, .matrixMultiplyAdd, .matrixOfLanes, .lanesOfMatrix: ""
        }
    }
}
