import ShaderDialect
import ShaderRays
import Shaders
import Testing

private struct Row: OptionSet { var rawValue: Int }
@Storable private struct Small: Equatable { var a: UInt8 = 1, b: SIMD2<Float16>; var isOn: Bool }
/// Everything that can be in a struct, with things in between that aren't kept.
@Storable private struct Large<T: HostNumber>: BitwiseCopyable, Sendable {
    static var zero: Int { 0 }
    static var count: Int { 3 }
    var place: SIMD3<Float>, strength: Float
    var twice: Float { strength * 2 }
    var label: Int8 = -3; var wide: SIMD3<Int64>
    private var hidden: T
    var numbers: InlineArray<3, SIMD2<Int16>> = [[1, -2], [3, 4], [5, -6]]
    var picture: Stored<Texture<Float>>, list: StoredArray<Float>,
        brain: BFloat16
    func double() -> Float { var x = strength; x *= 2; return x }
    init(_ x: T) { place = [1, 2, 3]; strength = 4; wide = [-1, 2, .max]; hidden = x; picture = .init(id: 77); list = .init(address: 1 << 40, count: 9); brain = -1.5 }
    var isHidden: T { hidden }
}

@Suite struct StoringTests {
    /// What was written is read again, at the places where Swift has it, and nothing else is touched.
    @Test func structs() {
        var bytes = [UInt8](repeating: 0xAB, count: 512)
        let a = Small(b: [1.5, -2], isOn: true), b = Large<Float16>(0.25)
        do { var s = bytes.mutableSpan, raw = s.mutableBytes; a.store(into: &raw, at: 16); b.store(into: &raw, at: 128) }
        #expect(bytes[16] == 1 && bytes[17] == 0xAB && bytes[15] == 0xAB && bytes[24] == 1 && bytes[25] == 0xAB)
        let x = Small(from: bytes.span.bytes, at: 16), y = Large<Float16>(from: bytes.span.bytes, at: 128)
        #expect(x == a)
        #expect(y.place == b.place && y.strength == 4 && y.label == -3 && y.wide == b.wide)
        // At the places where Swift has them.
        let wide = MemoryLayout<Large<Float16>>.offset(of: \.wide)!, picture = MemoryLayout<Large<Float16>>.offset(of: \.picture)!, brain = MemoryLayout<Large<Float16>>.offset(of: \.brain)!
        let raw = bytes.span.bytes
        #expect(raw.load(fromByteOffset: 128 + wide + 16, as: Int64.self) == .max)
        #expect(raw.load(fromByteOffset: 128 + picture, as: UInt64.self) == 77)
        #expect(raw.load(fromByteOffset: 128 + brain, as: UInt16.self) == 0xBFC0)
        #expect(y.isHidden == 0.25 && y.numbers[1] == [3, 4] && y.numbers[2] == [5, -6] && y.picture.id == 77)
        #expect(y.list.address == 1 << 40 && y.list.count == 9 && y.brain == -1.5)
    }
    /// As Metal has them.
    @Test func sizes() {
        #expect(MemoryLayout<RayBox>.stride == 24 && MemoryLayout<RayPlace>.stride == 48)
        #expect(MemoryLayout<RayInstance>.offset(of: \.target) == 64 && MemoryLayout<RayMovingInstance>.offset(of: \.target) == 16 && MemoryLayout<RayMovingInstance>.stride == 48)
        let p = RayPlace(at: [1, 2, 3], scale: 2)
        #expect(p([10, 20, 30]) == [21, 42, 63])
    }
}
