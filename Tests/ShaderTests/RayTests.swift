import AIR
import Metal
import Shaders
import ShaderRays
import Testing

private struct Note: BitwiseCopyable { var color: SIMD4<Float>, name: UInt32 }

/// Shapes and scenes of the host, as Metal wants them.
private struct Space {
    let m = Machine.shared
    func buffer<T>(_ all: [T]) -> any MTLBuffer { all.withUnsafeBytes { unsafe m.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count)! } }
    func build(_ d: MTLAccelerationStructureDescriptor, using all: [any MTLAccelerationStructure] = []) throws -> any MTLAccelerationStructure {
        let sizes = m.device.accelerationStructureSizes(descriptor: d), a = m.device.makeAccelerationStructure(size: sizes.accelerationStructureSize)!, room = m.device.makeBuffer(length: max(sizes.buildScratchBufferSize, 16), options: .storageModePrivate)!
        let c = m.queue.makeCommandBuffer()!, e = c.makeAccelerationStructureCommandEncoder()!
        e.useResources(all, usage: .read)
        e.build(accelerationStructure: a, descriptor: d, scratchBuffer: room, scratchBufferOffset: 0); e.endEncoding(); c.commit(); c.waitUntilCompleted()
        try #require(c.error == nil)
        return a
    }
    func shape(_ all: [MTLAccelerationStructureGeometryDescriptor], _ change: (MTLPrimitiveAccelerationStructureDescriptor) -> Void = { _ in }) throws -> any MTLAccelerationStructure {
        let d = MTLPrimitiveAccelerationStructureDescriptor()
        d.geometryDescriptors = all; change(d)
        return try build(d)
    }
    /// Triangles by chance in a cube from −1 to 1, each with a note of its own.
    func triangles(_ n: Int, seed: UInt32 = 1, size: Float = 0.3, isOpaque: Bool = true) -> MTLAccelerationStructureTriangleGeometryDescriptor {
        var x = seed &* 747_796_405 | 1
        func next() -> Float { x ^= x << 13; x ^= x >> 17; x ^= x << 5; return Float(x >> 8) / Float(1 << 24) * 2 - 1 }
        var corners: [SIMD3<Float>] = []
        for _ in 0..<n { let c = SIMD3(next(), next(), next()); for _ in 0..<3 { corners.append(c + SIMD3(next(), next(), next()) * size) } }
        let d = MTLAccelerationStructureTriangleGeometryDescriptor()
        d.vertexBuffer = buffer(corners); d.vertexStride = 16; d.triangleCount = n; d.opaque = isOpaque
        d.primitiveDataBuffer = buffer((0..<n).map { Note(color: SIMD4(Float($0), 1, 2, 3), name: UInt32($0) * 7 + seed) }); d.primitiveDataStride = MemoryLayout<Note>.stride; d.primitiveDataElementSize = MemoryLayout<Note>.size
        return d
    }
    func scene(_ shapes: [any MTLAccelerationStructure], _ all: [(shape: Int, move: SIMD3<Float>, turn: Float, mask: UInt32)]) throws -> any MTLAccelerationStructure {
        let list = all.enumerated().map { i, x -> MTLAccelerationStructureUserIDInstanceDescriptor in
            var d = MTLAccelerationStructureUserIDInstanceDescriptor()
            let c = Float(x.turn).sine
            d.transformationMatrix.columns = (MTLPackedFloat3Make(c.1, c.0, 0), MTLPackedFloat3Make(-c.0, c.1, 0), MTLPackedFloat3Make(0, 0, 1.5), MTLPackedFloat3Make(x.move.x, x.move.y, x.move.z))
            d.mask = x.mask; d.accelerationStructureIndex = UInt32(x.shape); d.userID = UInt32(i) * 100 + 5
            return d
        }
        let d = MTLInstanceAccelerationStructureDescriptor()
        d.instancedAccelerationStructures = shapes; d.instanceCount = all.count; d.instanceDescriptorBuffer = buffer(list); d.instanceDescriptorType = .userID; d.instanceDescriptorStride = MemoryLayout<MTLAccelerationStructureUserIDInstanceDescriptor>.stride
        return try build(d, using: shapes)
    }
    /// The same rays with our program and with one in Metal's own language. Each gives `words` numbers of 32 bits.
    func compare(_ s: Shader, _ source: String, words: Int, _ all: [Argument]) throws -> (ours: [UInt32], theirs: [UInt32]) {
        let (a, b) = try LibraryTests.compare(s.program.name, s, "#include <metal_raytracing>\nusing namespace metal::raytracing;\n" + source, threads: 4096, group: 64, all + [.buffer([UInt32](repeating: 9, count: 4096 * words))])
        return (a[a.count - 1], b[b.count - 1])
    }
}
extension Float { fileprivate var sine: (Float, Float) { let x = Double(self); return (Float(x - x * x * x / 6 + x * x * x * x * x / 120), Float(1 - x * x / 2 + x * x * x * x / 24)) } }

/// Rays from a place in front of everything through 64 × 64 pixels.
private func ray(_ p: KernelInputs, near: float = 0) -> Ray {
    let at = float2(float(p.index % 64), float(p.index / 64)) / 32 - 0.98
    return Ray(from: [0.1, 0.2, -5], along: float3(at * 0.45, 1), near: near)
}
private let sameRay = "ray r; { float2 at = float2(i % 64, i / 64) / 32 - 0.98; r = ray(float3(0.1, 0.2, -5), float3(at * 0.45, 1), 0, INFINITY); }\n"

@Suite(.onNewerGPUs) struct RayTests {
    private let space = Space()
    /// Where both differ. What is small as bits is a whole number, and has to be the same.
    private func near(_ a: [UInt32], _ b: [UInt32]) -> Int? {
        a.indices.first { i in
            let x = Float(bitPattern: a[i]), y = Float(bitPattern: b[i])
            return a[i] != b[i] && (a[i] < 1 << 23 || b[i] < 1 << 23 || !(Swift.abs(x - y) <= 1e-5 * Swift.max(1, Swift.abs(y))))
        }
    }

    @Test func oneShape() throws {
        let shape = try space.shape([space.triangles(150), space.triangles(50, seed: 3)])
        let s = Shader.kernel("one") { p in
            let hit = p.next(RayShape.self).nearest(ray(p)), out = p.writes(uint.self, each: 12)
            var all: [uint] = [uint(hit.isHit), uint(hit.isTriangle), uint(bitsOf: hit.distance), hit.primitive, hit.geometry, uint(hit.isFront)]
            let n = hit.nearness, note = hit.data(of: Note.self), at = hit.place
            all += [uint(bitsOf: n.x), uint(bitsOf: n.y), uint(bitsOf: n.z), uint(bitsOf: at.y), note.name, uint(bitsOf: note.color.x)]
            for (k, x) in all.enumerated() { out[p.own, uint(k)] = If(k == 0 ? true : hit.isHit) { x } else: { 0 } }
        }
        let (a, b) = try space.compare(s, """
            struct Note { float4 color; uint name; };
            struct A { primitive_acceleration_structure s; device uint* out; uint n; };
            kernel void one(constant A& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
                \(sameRay) intersector<triangle_data> it; auto h = it.intersect(r, a.s);
                device uint* o = a.out + i * 12; for (uint k = 0; k < 12; k++) o[k] = 0;
                if (h.type == intersection_type::none) return;
                float3 n = float3(1 - h.triangle_barycentric_coord.x - h.triangle_barycentric_coord.y, h.triangle_barycentric_coord); float3 at = r.origin + r.direction * h.distance; const device Note* note = (const device Note*)h.primitive_data;
                o[0] = 1; o[1] = 1; o[2] = as_type<uint>(h.distance); o[3] = h.primitive_id; o[4] = h.geometry_id; o[5] = h.triangle_front_facing; o[6] = as_type<uint>(n.x); o[7] = as_type<uint>(n.y); o[8] = as_type<uint>(n.z); o[9] = as_type<uint>(at.y); o[10] = note->name; o[11] = as_type<uint>(note->color.x);
            }
            """, words: 12, [.handle(shape.gpuResourceID, [shape])])
        if let i = near(a, b) { Issue.record("word \(i % 12) of ray \(i / 12): \(a[i]), not \(b[i])") }
        let hits = (0..<4096).count { a[$0 * 12] == 1 }
        #expect(hits > 500); #expect(hits < 4000)
        let geometries = Set((0..<4096).map { a[$0 * 12 + 4] })
        #expect(geometries == [0, 1])
    }

    /// Many shapes, what rays see of them, and shadows.
    @Test func scenes() throws {
        let shapes = try [space.shape([space.triangles(80)]), space.shape([space.triangles(60, seed: 5)])]
        let scene = try space.scene(shapes, [(0, [-0.8, 0, 0], 0.3, 1), (1, [0.9, 0.2, 1], -0.5, 2), (0, [0, 0.9, 2], 1, 3)])
        let s = Shader.kernel("many") { p in
            let scene = p.next(RayScene.self).made(of: .triangles), out = p.writes(uint.self, each: 32), r = ray(p), hit = scene.nearest(r)
            let to = hit.toWorld, from = hit.toShape, sun = Ray(from: hit.place, along: [0.3, 1, -0.5], near: 0.001)
            var all: [uint] = [uint(hit.isHit), uint(bitsOf: hit.distance), hit.primitive, hit.instance, hit.label, uint(hit.isFront), uint(scene.isBlocked(sun)), scene.count]
            for c in 0..<4 { for k in 0..<2 { all += [uint(bitsOf: to[c][k]), uint(bitsOf: from[c][k + 1])] } }
            for (k, x) in all.enumerated() { out[p.own, uint(k)] = If(hit.isHit) { x } else: { 0 } }
            let front = r.ignoring(.back), closed = r.ignoring(.opaque), turned = scene.counterclockwise
            let some: [RayHit<ManyShapes>] = [scene.nearest(r.seeing(1)), scene.nearest(front), turned.nearest(front), scene.nearest(closed)]
            for (k, x) in some.enumerated() { out[p.own, uint(24 + k)] = uint(bitsOf: x.distance) }
            let none = scene.nearest(r.ignoring(.triangles)), short = scene.nearest(Ray(from: r.origin, to: r.at(5))), open = scene.taken(as: .open).nearest(r)
            out[p.own, 28] = uint(none.isHit); out[p.own, 29] = uint(short.isHit)
            out[p.own, 30] = uint(open.isHit); out[p.own, 31] = uint(scene.isBlocked(r))
        }
        let (a, b) = try space.compare(s, """
            struct A { instance_acceleration_structure s; device uint* out; uint n; };
            kernel void many(constant A& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
                \(sameRay) intersector<triangle_data, instancing, world_space_data> it; it.assume_geometry_type(geometry_type::triangle); auto h = it.intersect(r, a.s, 0xFF);
                device uint* o = a.out + i * 32; for (uint k = 0; k < 32; k++) o[k] = 0;
                intersector<triangle_data, instancing> x; x.assume_geometry_type(geometry_type::triangle);
                o[24] = as_type<uint>(x.intersect(r, a.s, 1).distance);
                { auto y = x; y.set_triangle_cull_mode(triangle_cull_mode::back); o[25] = as_type<uint>(y.intersect(r, a.s, 0xFF).distance); y.set_triangle_front_facing_winding(winding::counterclockwise); o[26] = as_type<uint>(y.intersect(r, a.s, 0xFF).distance); }
                { auto y = x; y.set_opacity_cull_mode(opacity_cull_mode::opaque); o[27] = as_type<uint>(y.intersect(r, a.s, 0xFF).distance); }
                { ray q = r; q.direction = r.direction * 5; q.max_distance = 0.9999; o[29] = x.intersect(q, a.s, 0xFF).type != intersection_type::none; }
                { auto y = x; y.force_opacity(forced_opacity::non_opaque); o[30] = y.intersect(r, a.s, 0xFF).type != intersection_type::none; }
                { auto y = x; y.accept_any_intersection(true); o[31] = y.intersect(r, a.s, 0xFF).type != intersection_type::none; }
                if (h.type == intersection_type::none) return;
                o[0] = 1; o[1] = as_type<uint>(h.distance); o[2] = h.primitive_id; o[3] = h.instance_id; o[4] = h.user_instance_id; o[5] = h.triangle_front_facing;
                ray q; q.origin = r.origin + r.direction * h.distance; q.direction = float3(0.3, 1, -0.5); q.min_distance = 0.001; q.max_distance = INFINITY; x.accept_any_intersection(true); o[6] = x.intersect(q, a.s, 0xFF).type != intersection_type::none; o[7] = a.s.get_instance_count();
                for (uint c = 0; c < 4; c++) for (uint k = 0; k < 2; k++) { o[8 + c * 4 + k * 2] = as_type<uint>(h.object_to_world_transform[c][k]); o[9 + c * 4 + k * 2] = as_type<uint>(h.world_to_object_transform[c][k + 1]); }
            }
            """, words: 32, [.handle(scene.gpuResourceID, [scene] + shapes)])
        if let i = near(a, b) { Issue.record("word \(i % 32) of ray \(i / 32): \(a[i]), not \(b[i])") }
        func count(_ k: Int) -> Int { (0..<4096).count { a[$0 * 32 + k] == 1 } }
        let hits = count(0)
        #expect(hits > 500); #expect(count(6) > 50); #expect(count(6) < hits); #expect(count(28) == 0); #expect(count(31) == hits); #expect(count(29) < hits)
        let many = (24..<28).map { k in Set((0..<4096).map { a[$0 * 32 + k] }).count > 100 }
        #expect(many == [true, true, true, false])
    }

    /// A shape that is taken out of a scene is where it was built.
    @Test func shapesOfScenes() throws {
        let shapes = try [space.shape([space.triangles(80)]), space.shape([space.triangles(60, seed: 5)])]
        let scene = try space.scene(shapes, [(0, [-0.8, 0, 0], 0.3, 1), (1, [0.9, 0.2, 1], -0.5, 2)])
        let s = Shader.kernel("inside") { p in
            let scene = p.next(RayScene.self), all = [p.next(RayShape.self), p.next(RayShape.self)], out = p.writes(uint.self, each: 4), r = ray(p)
            for k in 0..<2 { for (n, x) in [scene.shape(uint(k * 5)), all[k]].enumerated() { out[p.own, uint(k * 2 + n)] = uint(bitsOf: x.nearest(r).distance) } }
        }
        let found = try space.m.run(s, threads: 4096, [.handle(scene.gpuResourceID, [scene] + shapes)] + shapes.map { .handle($0.gpuResourceID, [$0]) } + [.buffer([UInt32](repeating: 0, count: 4 * 4096))])[0].floats
        for k in 0..<2 { let (a, b) = ((0..<4096).map { found[$0 * 4 + 2 * k] }, (0..<4096).map { found[$0 * 4 + 2 * k + 1] }); #expect(a == b); #expect(Set(a).count > 100) }
    }

    /// Balls in boxes, and leaves with holes: what isn't as it looks is asked about.
    @Test func candidates() throws {
        let boxes = MTLAccelerationStructureBoundingBoxGeometryDescriptor(), balls: [SIMD4<Float>] = (0..<20).map { i in let x = Float(i % 5) * 0.5 - 1, y = Float(i / 5) * 0.5 - 0.8, z = Float(i % 3) * 0.4; return SIMD4(x, y, z, 0.2 + Float(i) * 0.005) }
        boxes.boundingBoxBuffer = space.buffer(balls.map { b in MTLAxisAlignedBoundingBox(min: MTLPackedFloat3Make(b.x - b.w, b.y - b.w, b.z - b.w), max: MTLPackedFloat3Make(b.x + b.w, b.y + b.w, b.z + b.w)) }); boxes.boundingBoxCount = 20; boxes.opaque = false
        let leaves = space.triangles(60, seed: 9, size: 0.5, isOpaque: false), shapes = try [space.shape([boxes]), space.shape([leaves, space.triangles(20, seed: 11)])]
        let scene = try space.scene(shapes, [(0, [0.1, 0, 0], 0.2, 1), (1, [0, 0, 0.3], 0.1, 1)])
        @Sendable func look(_ scene: RayScene, _ r: Ray, _ balls: Reads<SIMD4<Float>>) -> RayHit<ManyShapes> {
            scene.nearest(r) { c in
                If(c.isBox) {
                    let ball = balls[c.primitive], o = c.origin - ball.xyz, d = c.direction, a = dot(d, d), h = dot(o, d), root = h * h - a * (dot(o, o) - ball.w * ball.w)
                    If(root >= 0) { c.accept(at: (-h - sqrt(root)) / a) }
                } else: { let n = c.nearness; If(n.x * n.y * n.z > 0.01) { c.accept() } }
            }
        }
        let s = Shader.kernel("asks") { p in
            let scene = p.next(RayScene.self), balls = p.reads(float4.self), out = p.writes(uint.self, each: 7), r = ray(p), hit = look(scene, r, balls)
            let any = scene.isBlocked(r) { c in If(c.isTriangle && c.distance < 5) { c.accept(); c.stop() } }
            let all: [uint] = [uint(hit.isBox), uint(hit.isTriangle), uint(bitsOf: hit.distance), hit.primitive, hit.geometry, hit.label]
            for (k, x) in all.enumerated() { out[p.own, uint(k)] = If(hit.isHit) { x } else: { 0 } }
            out[p.own, 6] = uint(any)
        }
        let (a, b) = try space.compare(s, """
            struct A { instance_acceleration_structure s; const device float4* balls; uint n; device uint* out; uint m; };
            kernel void asks(constant A& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
                \(sameRay) intersection_query<triangle_data, instancing> q; intersection_params ps; q.reset(r, a.s, ps);
                while (q.next()) {
                    if (q.get_candidate_intersection_type() == intersection_type::bounding_box) {
                        float4 ball = a.balls[q.get_candidate_primitive_id()]; float3 o = q.get_candidate_ray_origin() - ball.xyz, d = q.get_candidate_ray_direction(); float aa = dot(d, d), h = dot(o, d), root = h * h - aa * (dot(o, o) - ball.w * ball.w);
                        if (root >= 0) { float t = (-h - sqrt(root)) / aa; if (q.get_committed_intersection_type() == intersection_type::none || t <= q.get_committed_distance()) q.commit_bounding_box_intersection(t); }
                    } else { float2 c = q.get_candidate_triangle_barycentric_coord(); if ((1 - c.x - c.y) * c.x * c.y > 0.01) q.commit_triangle_intersection(); }
                }
                device uint* o = a.out + i * 7; for (uint k = 0; k < 7; k++) o[k] = 0;
                auto t = q.get_committed_intersection_type();
                if (t != intersection_type::none) { o[0] = t == intersection_type::bounding_box; o[1] = t == intersection_type::triangle; o[2] = as_type<uint>(q.get_committed_distance()); o[3] = q.get_committed_primitive_id(); o[4] = q.get_committed_geometry_id(); o[5] = q.get_committed_user_instance_id(); }
                ps.accept_any_intersection(true); q.reset(r, a.s, ps);
                while (q.next()) if (q.get_candidate_intersection_type() == intersection_type::triangle && q.get_candidate_triangle_distance() < 5) { q.commit_triangle_intersection(); q.abort(); }
                o[6] = q.get_committed_intersection_type() != intersection_type::none;
            }
            """, words: 7, [.handle(scene.gpuResourceID, [scene] + shapes), floats(balls.flatMap { [$0.x, $0.y, $0.z, $0.w] })])
        if let i = near(a, b) { Issue.record("word \(i % 7) of ray \(i / 7): \(a[i]), not \(b[i])") }
        func count(_ k: Int) -> Int { (0..<4096).count { a[$0 * 7 + k] == 1 } }
        #expect(count(0) > 300); #expect(count(1) > 300); #expect(count(6) > 100)
    }

    /// A scene that is made of a scene and a shape.
    @Test func scenesInScenes() throws {
        let shapes = try [space.shape([space.triangles(80)]), space.shape([space.triangles(60, seed: 5)])]
        let inner = try space.scene(shapes, [(0, [-0.5, 0, 0], 0.3, 3), (1, [0.6, 0.2, 1], -0.5, 3)])
        let scene = try space.scene([inner, shapes[1]], [(0, [-0.4, 0, 0], 0.2, 1), (1, [0.5, 0.3, 0.5], 0.4, 3), (0, [0.3, -0.8, 1], -0.3, 3)])
        let s = Shader.kernel("deep") { p in
            let scene = p.next(RaySceneOfScenes<2>.self).made(of: .triangles), out = p.writes(uint.self, each: 16), r = ray(p), hit = scene.nearest(r)
            func facts(_ hit: RayHit<Nested<2>>) -> [uint] {
                let second = hit.depth() > 1
                return [uint(hit.isHit), uint(bitsOf: hit.distance), hit.primitive, hit.depth(), hit.instance(at: 0), hit.label(at: 0), select(second, hit.instance(at: 1), 9), select(second, hit.label(at: 1), 9)]
            }
            let asked = scene.taken(as: .open).nearest(r) { c in If(c.primitive % 2 == 0) { c.accept() } }
            let all = facts(hit) + [uint(bitsOf: hit.toWorld[3].x)], more = facts(asked).dropFirst()
            for (k, x) in all.enumerated() { out[p.own, uint(k)] = If(hit.isHit) { x } else: { 0 } }
            for (k, x) in more.enumerated() { out[p.own, uint(9 + k)] = If(asked.isHit) { x } else: { 0 } }
        }
        let (a, b) = try space.compare(s, """
            struct A { instance_acceleration_structure s; device uint* out; uint n; };
            kernel void deep(constant A& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
                \(sameRay) intersector<triangle_data, instancing, world_space_data, max_levels<3>> it; it.assume_geometry_type(geometry_type::triangle); auto h = it.intersect(r, a.s, 0xFF);
                device uint* o = a.out + i * 16; for (uint k = 0; k < 16; k++) o[k] = 0;
                if (h.type != intersection_type::none) {
                    bool second = h.instance_count > 1;
                    o[0] = 1; o[1] = as_type<uint>(h.distance); o[2] = h.primitive_id; o[3] = h.instance_count; o[4] = h.instance_id[0]; o[5] = h.user_instance_id[0]; o[6] = second ? h.instance_id[1] : 9; o[7] = second ? h.user_instance_id[1] : 9; o[8] = as_type<uint>(h.object_to_world_transform[3][0]);
                }
                intersection_params q; q.assume_geometry_type(geometry_type::triangle); q.force_opacity(forced_opacity::non_opaque);
                intersection_query<triangle_data, instancing, max_levels<3>> x(r, a.s, 0xFF, q);
                while (x.next()) if (x.get_candidate_primitive_id() % 2 == 0) x.commit_triangle_intersection();
                if (x.get_committed_intersection_type() == intersection_type::none) return;
                bool second = x.get_committed_instance_count() > 1;
                o[9] = as_type<uint>(x.get_committed_distance()); o[10] = x.get_committed_primitive_id(); o[11] = x.get_committed_instance_count(); o[12] = x.get_committed_instance_id(0); o[13] = x.get_committed_user_instance_id(0);
                o[14] = second ? x.get_committed_instance_id(1) : 9; o[15] = second ? x.get_committed_user_instance_id(1) : 9;
            }
            """, words: 16, [.handle(scene.gpuResourceID, [scene, inner] + shapes)])
        if let i = near(a, b) { Issue.record("word \(i % 16) of ray \(i / 16): \(a[i]), not \(b[i])") }
        let depths = Set((0..<4096).map { a[$0 * 16 + 3] })
        #expect(depths == [0, 1, 2])
    }

    /// Curves, and triangles that move.
    @Test func curvesAndMotion() throws {
        let curves = MTLAccelerationStructureCurveGeometryDescriptor()
        var points: [SIMD3<Float>] = []
        for i in 0..<10 { for k in 0..<4 { let y = Float(i) * 0.2 - 0.9 + Float(k * k) * 0.05; points.append(SIMD3(Float(k) * 0.7 - 1, y, Float(i % 3) * 0.3)) } }
        curves.controlPointBuffer = space.buffer(points); curves.controlPointStride = 16; curves.controlPointCount = 40
        curves.radiusBuffer = space.buffer([Float](repeating: 0.06, count: 40)); curves.radiusStride = 4; curves.indexBuffer = space.buffer((0..<10).map { UInt32($0 * 4) }); curves.indexType = .uint32
        curves.opaque = true; curves.segmentCount = 10; curves.segmentControlPointCount = 4; curves.curveType = .round; curves.curveBasis = .bezier; curves.curveEndCaps = .disk
        let shape = try space.shape([curves]), s = Shader.kernel("curves") { p in
            let hit = p.next(RayShape.self).made(of: .curves).nearest(ray(p)), out = p.writes(uint.self, each: 4)
            for (k, x) in [uint(hit.isCurve), uint(bitsOf: hit.distance), hit.primitive, uint(bitsOf: hit.alongCurve)].enumerated() { out[p.own, uint(k)] = If(hit.isHit) { x } else: { 0 } }
        }
        let (a, b) = try space.compare(s, """
            struct A { primitive_acceleration_structure s; device uint* out; uint n; };
            kernel void curves(constant A& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
                \(sameRay) intersector<curve_data> it; it.assume_geometry_type(geometry_type::curve); auto h = it.intersect(r, a.s); device uint* o = a.out + i * 4; for (uint k = 0; k < 4; k++) o[k] = 0;
                if (h.type == intersection_type::none) return;
                o[0] = 1; o[1] = as_type<uint>(h.distance); o[2] = h.primitive_id; o[3] = as_type<uint>(h.curve_parameter);
            }
            """, words: 4, [.handle(shape.gpuResourceID, [shape])])
        if let i = near(a, b) { Issue.record("word \(i % 4) of ray \(i / 4): \(a[i]), not \(b[i])") }
        let hits = (0..<4096).count { a[$0 * 4] == 1 }
        #expect(hits > 300)

        // A triangle that goes from left to right between 0 and 1.
        func key(_ x: Float) -> MTLMotionKeyframeData { let d = MTLMotionKeyframeData(); d.buffer = space.buffer([SIMD3<Float>(x - 0.3, -0.3, 0), SIMD3(x + 0.3, -0.3, 0), SIMD3(x, 0.4, 0)]); return d }
        let moving = MTLAccelerationStructureMotionTriangleGeometryDescriptor()
        moving.vertexBuffers = [key(-1), key(1)]; moving.vertexStride = 16; moving.triangleCount = 1
        let other = try space.shape([moving]) { $0.motionKeyframeCount = 2 }, t = Shader.kernel("moves") { p in
            let time = float(p.index) / 63, r = Ray(from: float3(time * 2 - 1, 0, -2), along: [0, 0, 1]), out = p.writes(uint.self, each: 2), shape = p.next(RayShape.self)
            out[p.own, 0] = uint(shape.nearest(r.at(time: time)).isHit); out[p.own, 1] = uint(shape.nearest(r.at(time: 0)).isHit)
        }
        let out = try space.m.run(t, threads: 64, [.buffer([UInt32](repeating: 0, count: 128)), .handle(other.gpuResourceID, [other])])[0]
        #expect((0..<64).allSatisfy { out[$0 * 2] == 1 }); #expect((0..<64).count { out[$0 * 2 + 1] == 1 } < 10)
    }

    /// Balls, leaves and wires that move, in scenes that move: at each moment a ray that asks sees what it would see if everything stood still there.
    @Test func candidatesThatMove() throws {
        let times: [Float] = [0, 0.25, 0.5, 1]
        @Sendable func between(_ a: Float, _ b: Float, _ t: Float) -> Float { a + (b - a) * t }
        // What is where at a time. Everything goes straight, so the GPU has nothing to guess.
        func balls(_ t: Float) -> [SIMD4<Float>] {
            (0..<20).map { i -> SIMD4<Float> in
                let x = Float(i % 5) * 0.5 - 1, y = Float(i / 5) * 0.5 - 0.8, z = Float(i % 3) * 0.4, w = Float(i % 4) * 0.03
                return SIMD4(x + between(-0.3, 0.3, t), y, z + t * 0.2, 0.15 + w)
            }
        }
        func boxes(_ t: Float) -> [MTLAxisAlignedBoundingBox] { balls(t).map { b in MTLAxisAlignedBoundingBox(min: MTLPackedFloat3Make(b.x - b.w, b.y - b.w, b.z - b.w), max: MTLPackedFloat3Make(b.x + b.w, b.y + b.w, b.z + b.w)) } }
        func corners(_ t: Float) -> [SIMD3<Float>] {
            (0..<60).flatMap { i -> [SIMD3<Float>] in
                let x = Float(i * 37 % 60) / 30 - 1, y = Float(i * 23 % 60) / 30 - 1, z = Float(i * 11 % 60) / 60 - 0.5, s = 0.25 + Float(i % 3) * 0.1
                let c = SIMD3<Float>(x, y + between(0, 0.5, t), z)
                let side: Float = i % 2 == 0 ? s : -s
                return [c + SIMD3<Float>(-side, -s, 0), c + SIMD3<Float>(side, -s, 0.1), c + SIMD3<Float>(between(-0.1, 0.1, t), s, 0)]
            }
        }
        func wire(_ t: Float) -> [SIMD3<Float>] {
            (0..<24).map { n -> SIMD3<Float> in
                let i = Float(n / 4), k = Float(n % 4), y = i * 0.35 - 0.9 + k * k * 0.05
                return SIMD3<Float>(k * 0.7 - 1, y + t * 0.2, -0.6)
            }
        }
        func key<T>(_ x: [T]) -> MTLMotionKeyframeData { let d = MTLMotionKeyframeData(); d.buffer = space.buffer(x); return d }
        let notes = space.buffer((0..<60).map { Note(color: SIMD4(Float($0), 1, 2, 3), name: UInt32($0) * 7 + 1) })
        func finish(_ d: MTLAccelerationStructureGeometryDescriptor, _ kind: Int) -> MTLAccelerationStructureGeometryDescriptor {
            d.opaque = false; d.allowDuplicateIntersectionFunctionInvocation = false; d.intersectionFunctionTableOffset = kind
            // Metal asks curves that move how many triangles they have if they bring something along.
            if kind < 2 { d.primitiveDataBuffer = notes; d.primitiveDataStride = MemoryLayout<Note>.stride; d.primitiveDataElementSize = MemoryLayout<Note>.stride }
            return d
        }
        func describe(_ c: MTLAccelerationStructureCurveGeometryDescriptor) {
            c.controlPointStride = 16; c.controlPointCount = 24; c.radiusStride = 4; c.indexBuffer = space.buffer((0..<6).map { UInt32($0 * 4) }); c.indexType = .uint32
            c.segmentCount = 6; c.segmentControlPointCount = 4; c.curveType = .round; c.curveBasis = .bezier; c.curveEndCaps = .disk
        }
        let thick = [Float](repeating: 0.05, count: 24)
        func still(_ t: Float) throws -> [any MTLAccelerationStructure] {
            let b = MTLAccelerationStructureBoundingBoxGeometryDescriptor(), l = MTLAccelerationStructureTriangleGeometryDescriptor(), c = MTLAccelerationStructureCurveGeometryDescriptor()
            b.boundingBoxBuffer = space.buffer(boxes(t)); b.boundingBoxCount = 20; b.boundingBoxStride = MemoryLayout<MTLAxisAlignedBoundingBox>.stride
            l.vertexBuffer = space.buffer(corners(t)); l.vertexStride = 16; l.triangleCount = 60
            describe(c); c.controlPointBuffer = space.buffer(wire(t)); c.radiusBuffer = space.buffer(thick)
            return try [space.shape([finish(b, 1)]), space.shape([finish(l, 0)]), space.shape([finish(c, 2)])]
        }
        let b = MTLAccelerationStructureMotionBoundingBoxGeometryDescriptor(), l = MTLAccelerationStructureMotionTriangleGeometryDescriptor(), c = MTLAccelerationStructureMotionCurveGeometryDescriptor()
        b.boundingBoxBuffers = [key(boxes(0)), key(boxes(1))]; b.boundingBoxCount = 20; b.boundingBoxStride = MemoryLayout<MTLAxisAlignedBoundingBox>.stride
        l.vertexBuffers = [key(corners(0)), key(corners(1))]; l.vertexStride = 16; l.triangleCount = 60
        c.controlPointStride = 16; c.controlPointCount = 24; c.radiusStride = 4; c.indexBuffer = space.buffer((0..<6).map { UInt32($0 * 4) }); c.indexType = .uint32
        c.segmentCount = 6; c.segmentControlPointCount = 4; c.curveType = .round; c.curveBasis = .bezier; c.curveEndCaps = .disk
        c.controlPointBuffers = [key(wire(0)), key(wire(1))]; c.radiusBuffers = [key(thick), key(thick)]
        let shapes = try [space.shape([finish(b, 1)]) { $0.motionKeyframeCount = 2 }, space.shape([finish(l, 0)]) { $0.motionKeyframeCount = 2 }, space.shape([finish(c, 2)]) { $0.motionKeyframeCount = 2 }]

        // The second instance goes to the right besides.
        func moves(_ t: Float) -> [(shape: Int, move: SIMD3<Float>, turn: Float, mask: UInt32)] { [(0, [0.1, 0, 0], 0.2, 1), (1, [between(-0.2, 0.4, t), 0, 0.3], 0.1, 1), (2, [0, 0.1, 0], 0, 3)] }
        func matrix(_ x: (shape: Int, move: SIMD3<Float>, turn: Float, mask: UInt32)) -> MTLPackedFloat4x3 {
            let s = x.turn.sine
            return MTLPackedFloat4x3(columns: (MTLPackedFloat3Make(s.1, s.0, 0), MTLPackedFloat3Make(-s.0, s.1, 0), MTLPackedFloat3Make(0, 0, 1.5), MTLPackedFloat3Make(x.move.x, x.move.y, x.move.z)))
        }
        let d = MTLInstanceAccelerationStructureDescriptor(), from = moves(0), to = moves(1)
        d.instancedAccelerationStructures = shapes; d.instanceCount = 3; d.instanceDescriptorType = .motion; d.instanceDescriptorStride = MemoryLayout<MTLAccelerationStructureMotionInstanceDescriptor>.stride
        d.instanceDescriptorBuffer = space.buffer((0..<3).map { i in
            var x = MTLAccelerationStructureMotionInstanceDescriptor()
            x.mask = from[i].mask; x.accelerationStructureIndex = UInt32(from[i].shape); x.userID = UInt32(i) * 100 + 5
            x.motionTransformsStartIndex = UInt32(i * 2); x.motionTransformsCount = 2; x.motionStartTime = 0; x.motionEndTime = 1; x.motionStartBorderMode = .clamp; x.motionEndBorderMode = .clamp
            return x
        })
        d.motionTransformBuffer = space.buffer((0..<3).flatMap { [matrix(from[$0]), matrix(to[$0])] }); d.motionTransformCount = 6
        let scene = try space.build(d, using: shapes)

        let words = 19
        /// What a ray finds. Everything that a program can want to take into what it asks is in there: arrays, a texture, numbers, variables and what it knows of the candidate.
        @Sendable func look(_ s: RayScene, _ r: Ray, _ t: float, _ balls: [Reads<SIMD4<Float>>], _ holes: Texture<Float16>, _ out: Writes<UInt32>, _ p: KernelInputs) {
            let scene = s.made(of: [.triangles, .boxes, .curves])
            func ball(_ c: RayCandidate<ManyShapes>) -> float4 { mix(balls[0][c.primitive], balls[1][c.primitive], t) }
            func asked(_ c: RayCandidate<ManyShapes>) {
                If(c.isBox) {
                    let ball = ball(c), o = c.origin - ball.xyz, d = c.direction, a = dot(d, d), h = dot(o, d), root = h * h - a * (dot(o, o) - ball.w * ball.w)
                    If(root >= 0) { c.accept(at: (-h - sqrt(root)) / a) }
                } else: {
                    If(c.isCurve) { If(c.alongCurve > 0.2) { c.accept() } } else: {
                        let n = c.nearness
                        If(holes.read(uint2(n.xy * 8)).r > 0.5 && c.data(of: Note.self).name % 3 != 0) { c.accept() }
                    }
                }
            }
            let hit = scene.nearest(r, asking: asked), place = hit.toWorld * float4(hit.toShape * float4(hit.place, 1), 1)
            var all: [uint] = [uint(hit.isHit), uint(hit.isTriangle) + uint(hit.isBox) * 2 + uint(hit.isCurve) * 3, uint(bitsOf: hit.distance), hit.primitive, hit.geometry, hit.instance, hit.label, uint(bitsOf: place.x)]
            all.append(select(hit.isCurve, uint(bitsOf: hit.alongCurve), 0))
            // All of them, whatever they are. Nothing is taken, so the order doesn't matter.
            @Local var count: uint = 0
            @Local var sum: uint = 0
            @Local var front: bool = false
            @Local var far: half = 0
            let none = scene.isBlocked(r.ignoring(.boxes)) { c in
                count += 1
                sum += c.primitive * 3 + c.geometry * 1000 + c.instance * 10_000 + c.label
                If(c.isTriangle) { front = front || c.isFront; let at = c.toWorld * float4(c.origin, 1); If(length(at - r.origin) < 1e-3) { far = max(far, half(c.distance)) } }
            }
            all += [count, sum, uint(front), uint(none), uint(bitsOf: float(far))]
            // It is over with the first one that is good enough.
            let any = scene.isBlocked(r) { c in If(c.isTriangle && c.distance < 5) { c.accept(); c.stop() } }
            // And so it is if somebody leaves the loop.
            @Local var left: uint = 7
            let gone = scene.nearest(r) { c in If(c.isTriangle) { left = 9; Break() } }
            // After `stop` nobody is asked any more, even if nothing was taken.
            @Local var asked: uint = 0
            _ = scene.nearest(r) { c in asked += 1; c.stop() }
            // What is asked may have loops and choices of its own.
            @Local var digits: uint = 0
            _ = scene.nearest(r.ignoring(.boxes)) { c in
                @Local var x = c.primitive + 1
                While(x > 0) { If(x % 10 == 1) { digits += 1 } else: { If(x % 10 == 2) { digits += 20 } else: { If(x % 10 == 3) { digits += 300 } else: { digits += 4000 } } }; x /= 10 }
            }
            all += [uint(any), left, uint(gone.isHit), asked, digits]
            for (k, x) in all.enumerated() { out[p.own, uint(k)] = If(k == 0 || k > 8 ? true : hit.isHit) { x } else: { 0 } }
        }
        let moving = Shader.kernel("moving") { p in
            let scene = p.next(RayScene.self), t = p.value(float.self), balls = [p.reads(float4.self), p.reads(float4.self)], holes = p.texture(), out = p.writes(uint.self, each: words)
            look(scene, ray(p).at(time: t), t, balls, holes, out, p)
        }
        let standing = Shader.kernel("standing") { p in
            let scene = p.next(RayScene.self), t = p.value(float.self), balls = [p.reads(float4.self), p.reads(float4.self)], holes = p.texture(), out = p.writes(uint.self, each: words)
            look(scene, ray(p), t, balls, holes, out, p)
        }
        let holes = space.m.texture(.r8Unorm, 8, 8, .shaderRead, (0..<64).map { UInt8($0 * 29 % 256) }), flat = { (b: [SIMD4<Float>]) in floats(b.flatMap { [$0.x, $0.y, $0.z, $0.w] }) }
        for t in times {
            let now = try still(t), here = try space.scene(now, moves(t))
            func run(_ s: Shader, _ x: any MTLAccelerationStructure, _ others: [any MTLAccelerationStructure]) throws -> [UInt32] {
                try space.m.run(s, threads: 4096, [.handle(x.gpuResourceID, [x] + others), value(t), flat(balls(0)), flat(balls(1)), .texture(holes), .buffer([UInt32](repeating: 0, count: words * 4096))])[2]
            }
            let a = try run(moving, scene, shapes), b = try run(standing, here, now)
            var wrong = [Int](repeating: 0, count: words)
            for i in a.indices {
                let x = Float(bitPattern: a[i]), y = Float(bitPattern: b[i])
                if a[i] != b[i] && (a[i] < 1 << 23 || b[i] < 1 << 23 || !(Swift.abs(x - y) <= 1e-3 * Swift.max(1, Swift.abs(y)))) { wrong[i % words] += 1 }
            }
            // What moves is computed a little differently, which a few rays on an edge notice.
            #expect(wrong.allSatisfy { $0 < 12 }, "at \(t): \(wrong)")
            func count(_ k: Int, _ x: UInt32) -> Int { (0..<4096).count { a[$0 * words + k] == x } }
            #expect(count(1, 1) > 100); #expect(count(1, 2) > 100); #expect(count(1, 3) > 30); #expect(count(14, 1) > 100); #expect(count(15, 9) > 100); #expect(count(15, 7) > 100); #expect(count(17, 1) > 1000)
            #expect((0..<4096).allSatisfy { a[$0 * words + 17] < 2 })
            #expect(Set((0..<4096).map { a[$0 * words + 9] }).count > 4); #expect(count(11, 1) > 50)
        }
    }

    /// The way through scenes in scenes, as the functions see it that the GPU calls.
    @Test func candidatesThatMoveInScenesOfScenes() throws {
        func key(_ x: Float) -> MTLMotionKeyframeData { let d = MTLMotionKeyframeData(); d.buffer = space.buffer([SIMD3<Float>(x - 1, -1, 0), SIMD3(x + 1, -1, 0), SIMD3(x, 1, 0)]); return d }
        func scene(_ shapes: [any MTLAccelerationStructure], _ all: [(shape: Int, x: Float)]) throws -> any MTLAccelerationStructure {
            let d = MTLInstanceAccelerationStructureDescriptor()
            d.instancedAccelerationStructures = shapes; d.instanceCount = all.count; d.instanceDescriptorType = .motion; d.instanceDescriptorStride = MemoryLayout<MTLAccelerationStructureMotionInstanceDescriptor>.stride
            d.instanceDescriptorBuffer = space.buffer(all.enumerated().map { i, one in
                var x = MTLAccelerationStructureMotionInstanceDescriptor()
                x.mask = 0xFF; x.accelerationStructureIndex = UInt32(one.shape); x.userID = UInt32(i) * 10 + 3; x.motionTransformsStartIndex = UInt32(i); x.motionTransformsCount = 1; x.motionEndTime = 1
                return x
            })
            let turned = { (x: Float) in MTLPackedFloat4x3(columns: (MTLPackedFloat3Make(1, 0, 0), MTLPackedFloat3Make(0, 1, 0), MTLPackedFloat3Make(0, 0, 1), MTLPackedFloat3Make(x, 0, 0))) }
            d.motionTransformBuffer = space.buffer(all.map { turned($0.x) }); d.motionTransformCount = all.count
            return try space.build(d, using: shapes)
        }
        let moving = MTLAccelerationStructureMotionTriangleGeometryDescriptor()
        moving.vertexBuffers = [key(0), key(4)]; moving.vertexStride = 16; moving.triangleCount = 1; moving.opaque = false
        // One triangle goes from 0 to 4, and its copies begin at 0 and 20, and those of them at 0, 100 and 200.
        let shape = try space.shape([moving]) { $0.motionKeyframeCount = 2 }, inner = try scene([shape], [(0, 0), (0, 20)]), outer = try scene([inner, shape], [(0, 0), (0, 100), (1, 200)])
        let s = Shader.kernel("deepAndMoving") { p in
            let scene = p.next(RaySceneOfScenes<2>.self).made(of: .triangles), out = p.writes(uint.self, each: 6), time = float(p.index % 5) / 4
            let at = float2(float(p.index / 5) * 20, time * 4), ray = Ray(from: float3(at.x + at.y, 0, -2), along: [0, 0, 1]).at(time: time)
            @Local var way = uint4(repeating: 99)
            @Local var labels: uint = 99
            let hit = scene.nearest(ray) { c in
                let second = c.depth() > 1
                way = uint4(c.depth(), c.instance(at: 0), select(second, c.instance(at: 1), 9), uint(c.distance))
                labels = c.label(at: 0) * 100 + select(second, c.label(at: 1), 0)
                c.accept()
            }
            for k in 0..<4 { out[p.own, uint(k)] = way[k] }
            out[p.own, 4] = labels; out[p.own, 5] = select(hit.isHit, hit.depth() * 10 + hit.instance(at: 0), 99)
        }
        let out = try space.m.run(s, threads: 55, [.handle(outer.gpuResourceID, [outer, inner, shape]), .buffer([UInt32](repeating: 0, count: 330))])[0]
        for i in 0..<55 {
            let should: [UInt32] = switch i / 5 { case 0: [2, 0, 0, 2, 303, 20]; case 1: [2, 0, 1, 2, 313, 20]; case 5: [2, 1, 0, 2, 1303, 21]; case 6: [2, 1, 1, 2, 1313, 21]; case 10: [1, 2, 9, 2, 2300, 12]; default: [99, 99, 99, 99, 99, 99] }
            #expect(Array(out[i * 6..<i * 6 + 6]) == should, "\(i)")
        }
    }
}
