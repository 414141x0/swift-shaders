// Numbers with several indices.
import Metal
import ShaderDialect
import ShaderIR
import ShaderTensors
import Shaders
import Testing

@Suite struct TensorTests {
    /// The arguments of a tensor: its memory, its shape, and how far apart things are of which all indices but the last count.
    func tensor(_ x: [Float], _ shape: [Int], strides: [Int]? = nil) -> [Argument] {
        let s = strides ?? shape.indices.dropFirst().map { shape[$0...].reduce(1, *) }
        return [floats(x)] + (shape + s).map { number(UInt32($0)) }
    }

    /// Each number of a part of a larger tensor, and its rows and matrices.
    @Test func places() throws {
        let s = Shader.kernel("places") { p in
            let a = p.next(Tensor<Float, 3>.self), to = p.next(OwnTensor<Float, 2>.self), i = p.position
            to[p.own] = a[i.y / 5, i.y % 5, i.x] + 1000 * a[i.y / 5][i.y % 5, i.x] + 1_000_000 * a[i.y / 5, i.y % 5][i.x]
        }
        // 2 × 5 × 3 of 4 × 6 × 4, and into a part of rows with five numbers.
        let all = (0..<96).map(Float.init)
        let out = try Machine.shared.run(s, threads: MTLSize(width: 3, height: 10, depth: 1), tensor(all, [2, 5, 3], strides: [24, 4]) + tensor([Float](repeating: -1, count: 50), [10, 3], strides: [5]))[1].floats
        for y in 0..<10 { for x in 0..<5 { #expect(out[y * 5 + x] == (x < 3 ? Float(y / 5 * 24 + y % 5 * 4 + x) * 1_001_001 : -1)) } }
    }
    /// What is outside leads to something in the same memory, and the numbers of a row know how many they are.
    @Test func stayInside() throws {
        let s = Shader.kernel("outside") { p in
            let a = p.next(Tensor<Float, 2>.self), to = p.next(MutableTensor<Float, 2>.self), out = p.writes(float.self, each: 4)
            out[p.own, 0] = a[9, 9]; out[p.own, 1] = a[1][7] + float(a[1].count) * 100; out[p.own, 2] = a[uint(1)][1, as: float2.self].y; out[p.own, 3] = a[at: [2, 2], as: float4.self].w
            to[7, 7] = 1; to[0][9] = 2
        }
        let b = try Machine.shared.run(s, threads: 1, tensor((0..<12).map(Float.init), [3, 4]) + tensor([Float](repeating: 0, count: 6), [2, 3]) + [floats([0, 0, 0, 0])])
        #expect(b[2].floats == [11, 411, 6, 11]); #expect(b[1].floats == [0, 0, 0, 0, 0, 2])
    }
    /// A product of matrices that is written once: for any shape, and for the one that is known.
    @Test(arguments: [false, true]) func product(isKnown: Bool) throws {
        let s = Shader.kernel("product") { p in
            var a = p.next(Tensor<Float, 2>.self), b = p.next(Tensor<Float, 2>.self); let c = p.next(OwnTensor<Float, 2>.self), i = p.position
            if isKnown { a = a.known(shape: [7, 12]); b = b.known(shape: [12, 9]) }
            let row = a[i.y]
            @Local var sum = float(0)
            For(0..<b.shape[0]) { k in sum += row[k] * b[k, i.x] }
            c[p.own] = sum
        }
        let a = (0..<84).map { Float($0 % 13) - 6 }, b = (0..<108).map { Float($0 % 11) - 5 }
        let out = try Machine.shared.run(s, threads: MTLSize(width: 9, height: 7, depth: 1), tensor(a, [7, 12]) + tensor(b, [12, 9]) + tensor([Float](repeating: 0, count: 63), [7, 9]))[2].floats
        for y in 0..<7 { for x in 0..<9 { let want = (0..<12).reduce(Float(0)) { $0 + a[y * 12 + $1] * b[$1 * 9 + x] }; #expect(out[y * 9 + x] == want) } }
    }
    /// The same numbers as half, and matrices of a SIMD group out of a tensor.
    @Test func squares() throws {
        let s = Shader.kernel("squares", group: 64) { p in
            let a = p.next(Tensor<Float, 2>.self), c = p.next(MutableTensor<Float, 2>.self)
            c.setMatrix(a.matrix(at: 1, 2) * a.matrix(at: 1, 2, transposed: true), at: 1, 1)
        }
        let a = (0..<120).map { Float($0 % 7) - 3 }
        let out = try Machine.shared.run(s, threads: 64, tensor(a, [10, 12]) + tensor([Float](repeating: -1, count: 100), [10, 10]))[1].floats
        for y in 0..<8 { for x in 0..<8 { let want = (0..<8).reduce(Float(0)) { $0 + a[(y + 1) * 12 + 2 + $1] * a[(x + 1) * 12 + 2 + $1] }; #expect(out[(y + 1) * 10 + x + 1] == want) } }
        #expect(out[0] == -1)
    }
    /// Several numbers at once.
    @Test func several() throws {
        let s = Shader.kernel("several") { p in
            let a = p.next(Tensor<Float, 2>.self), c = p.next(MutableTensor<Float, 2>.self), i = p.index
            c[at: [i, 1], as: float3.self] = a[i][i, as: float3.self] * 2
        }
        let out = try Machine.shared.run(s, threads: 3, tensor((0..<18).map(Float.init), [3, 6]) + tensor([Float](repeating: -1, count: 15), [3, 5]))[1].floats
        #expect(out == [-1, 0, 2, 4, -1, -1, 14, 16, 18, -1, -1, 28, 30, 32, -1])
    }
    /// Matrices stay within their tensor, and if it is large enough, nobody asks inside of the loop.
    @Test func largeEnough() throws {
        func sum(_ isAsked: Bool) -> Shader {
            .kernel("squares", group: 32) { p in
                let a = Tensor<Float, 2>(from: p), out = MutableTensor<Float, 2>(from: p)
                func go(_ a: Tensor<Float, 2>) {
                    @Local var s = float8x8()
                    For((0..<a.shape[1]).by(8)) { k in s.add(a.matrix(at: 4, k), times: float8x8(diagonal: 1)) }
                    out.setMatrix(s, at: 0, 0)
                }
                if isAsked { go(a) } else { a.ifAtLeast([8, 8], go) }
            }
        }
        func least(_ s: Shader) -> Int { s.program.instructions.count { $0.op == .call && $0.function == .min } }
        #expect(least(sum(true)) == least(sum(false)))
        // Ten rows of twelve: the matrix at row 4 is moved back to row 2, and the one at column 8 to column 4.
        let a = (0..<120).map(Float.init), n: [UInt32] = [10, 12, 12]
        let right = (0..<64).map { i in let at = (i / 8 + 2) * 12 + i % 8; return a[at] + a[at + 4] }
        for isAsked in [true, false] {
            let out = try Machine.shared.run(sum(isAsked), threads: 32, group: 32, [floats(a), number(n[0]), number(n[1]), number(n[2]), floats([Float](repeating: 0, count: 64)), number(8), number(8), number(8)])
            #expect(out[1].floats == right)
        }
        let none = try Machine.shared.run(sum(false), threads: 32, group: 32, [floats(a), number(5), number(24), number(24), floats([Float](repeating: 3, count: 64)), number(8), number(8), number(8)])
        #expect(none[1].floats == [Float](repeating: 3, count: 64))
    }
}
