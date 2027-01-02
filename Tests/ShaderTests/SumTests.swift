// Products of matrices that a SIMD group makes at once.
import Metal
import ShaderTensors
import Shaders
import Testing

@Suite struct SumTests {
    /// Numbers that are exact in all types, as they lie in memory: a matrix of `rows` and `columns`, with `row` numbers from one row to the next.
    struct Matrix {
        let rows: Int, columns: Int, row: Int, numbers: [Float]
        init(_ rows: Int, _ columns: Int, gap: Int, seed: Int) { self.rows = rows; self.columns = columns; row = columns + gap; numbers = (0..<rows * row).map { Float(($0 * 7 + $0 / 5 + seed) % 15) - 7 } }
        func turned(_ isTurned: Bool) -> (Int, Int) -> Float { { isTurned ? numbers[$1 * row + $0] : numbers[$0 * row + $1] } }
        func arguments(as type: Int) -> [Argument] {
            func pairs(_ x: [UInt16]) -> Argument { .buffer(stride(from: 0, to: x.count, by: 2).map { UInt32(x[$0]) | UInt32($0 + 1 < x.count ? x[$0 + 1] : 0) << 16 }) }
            let all = type == 0 ? floats(numbers) : type == 1 ? pairs(numbers.map { Float16($0).bitPattern }) : pairs(numbers.map { UInt16($0.bitPattern >> 16) })
            return [all, number(UInt32(rows)), number(UInt32(columns)), number(UInt32(row))]
        }
    }
    /// - Parameter isNear: Whether the right one goes through the memory of the group, a few numbers at a time.
    private func shader<A: HostFraction, B: HostFraction>(_ a: A.Type, _ b: B.Type, rows: Int, columns: Int, turned: (left: Bool, right: Bool), isNear: Bool) -> Shader {
        .kernel("sums", group: 64) { p in
            let a = p.next(Tensor<A, 2>.self), b = p.next(Tensor<B, 2>.self), c = p.next(MutableTensor<Float, 2>.self), corner = uint2(uint(p.indexInGroup / 32), 0) + p.group.xy * uint2(2, 1)
            let top = corner.y * uint(rows), left = corner.x * uint(columns), inner = a.shape[turned.left ? 0 : 1]
            let sums = SIMDGroupSums(of: Value<A>.self, Value<B>.self, rows: rows, columns: columns, turned: isNear ? (turned.left, true) : turned)
            if isNear {
                // Two blocks beside each other, one for each SIMD group, with the numbers that are multiplied along their rows.
                let near = groupTensor(Value<B>.self, [2 * columns, 16]), me = p.indexInGroup
                For((0..<inner).by(16)) { k in
                    barrier()
                    For((me..<uint(2 * columns * 16)).by(64)) { n in
                        let i = k + n % 16, j = p.group.x * uint(2 * columns) + n / 16
                        near[n / 16, n % 16] = select(i < inner, turned.right ? b[j, i] : b[i, j], 0)
                    }
                    barrier()
                    sums.add(a.tile(at: turned.left ? [k, top] : [top, k]), times: near.tile(at: [uint(p.indexInGroup / 32) * uint(columns), 0]), count: 16)
                }
            } else {
                // In two steps, of which the second has what is left.
                sums.add(a.tile(at: turned.left ? [0, top] : [top, 0]), times: b.tile(at: turned.right ? [left, 0] : [0, left]), count: 19)
                sums.add(a.tile(at: turned.left ? [19, top] : [top, 19]), times: b.tile(at: turned.right ? [left, 19] : [19, left]), count: 1000)
            }
            sums.forEach { i, j, sum in c[top + i, left + j] = sum }
        }
    }
    private func check(_ s: Shader, _ types: (Int, Int), of tile: (rows: Int, columns: Int), rows: Int, columns: Int, inner: Int, turned: (left: Bool, right: Bool)) throws {
        let a = turned.left ? Matrix(inner, rows, gap: 3, seed: 1) : Matrix(rows, inner, gap: 3, seed: 1), b = turned.right ? Matrix(columns, inner, gap: 5, seed: 2) : Matrix(inner, columns, gap: 5, seed: 2)
        let size = MTLSize(width: columns / tile.columns * 32, height: rows / tile.rows, depth: 1)
        let out = try Machine.shared.run(s, threads: size, group: MTLSize(width: 64, height: 1, depth: 1), a.arguments(as: types.0) + b.arguments(as: types.1) + [floats([Float](repeating: -1, count: rows * (columns + 2))), number(UInt32(rows)), number(UInt32(columns)), number(UInt32(columns + 2))])[2].floats
        let x = a.turned(turned.left), y = b.turned(turned.right)
        var wrong = 0
        for i in 0..<rows { for j in 0..<columns + 2 { let want = j < columns ? (0..<inner).reduce(Float(0)) { $0 + x(i, $1) * y($1, j) } : -1; if out[i * (columns + 2) + j] != want { wrong += 1 } } }
        #expect(wrong == 0, "\(wrong) of \(rows * columns) are wrong")
    }

    private func checkAll<A: HostFraction, B: HostFraction>(_ a: A.Type, _ b: B.Type, _ types: (Int, Int)) throws {
        for (left, right) in [(false, false), (true, false), (false, true), (true, true)] {
            for isNear in [false, true] {
                let s = shader(a, b, rows: 32, columns: 32, turned: (left, right), isNear: isNear)
                try check(s, types, of: (32, 32), rows: 64, columns: 128, inner: 53, turned: (left, right))
            }
        }
    }
    @Test func floatTimesFloat() throws { try checkAll(Float.self, Float.self, (0, 0)) }
    @Test func halfTimesHalf() throws { try checkAll(Float16.self, Float16.self, (1, 1)) }
    @Test func bfloatTimesBFloat() throws { try checkAll(BFloat16.self, BFloat16.self, (2, 2)) }
    @Test func mixed() throws { try checkAll(Float.self, Float16.self, (0, 1)); try checkAll(Float16.self, Float.self, (1, 0)) }
    @Test(arguments: [(16, 8), (8, 16), (16, 48), (64, 32), (24, 16)]) func otherParts(rows: Int, columns: Int) throws {
        for isNear in [false, true] { try check(shader(Float16.self, Float16.self, rows: rows, columns: columns, turned: (false, false), isNear: isNear), (1, 1), of: (rows, columns), rows: 2 * rows, columns: 4 * columns, inner: 40, turned: (false, false)) }
    }
}
