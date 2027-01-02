# Coming from Metal's language

Where everything in Apple's specification of the Metal Shading Language is here, chapter by chapter, and what isn't.

## Overview

There are three answers. Most of it is here, often with the same name. Some of it is done in another way on purpose, because Swift has something better for it. And some is missing, which is said at the end.

### Types (chapter 2)

| In Metal's language | Here |
| --- | --- |
| `bool`, `char` … `ulong`, `half`, `float`, `bfloat`, with 2 to 4 lanes | The same names. ``Value`` and ``Vector`` are what they are made of, for generic functions |
| `float2x2` … `half4x4` | The same names, all nine shapes: ``Matrix`` |
| `simdgroup_float8x8`, and for `half` and `bfloat` | ``SIMDGroupMatrix`` |
| `packed_float3` and other packed vectors | Structs of the program are read where Swift has their fields |
| `device T *`, `constant T *` | ``Reads``, ``Writes`` and ``Shares``, which know how long they are |
| A struct with pointers in it, argument buffers | A struct with ``StoredArray`` and ``Stored`` in it, or ``Handles`` |
| `atomic<T>` | ``Shares/atomic(_:)`` and ``Atomic``. Also `float`, and the least and the largest of `ulong` |
| `texture1d` … `texturecube_array`, depth, several samples | ``TextureOf``, in all of its forms: ``TextureLine``, ``Texture``, ``TextureCube``, ``TextureVolume``, ``TextureDepth``, ``TextureSamples``, each of them also in ``Layers`` |
| `access::write`, `access::read_write` | ``Canvas`` and ``MutableTexture`` |
| `texture_buffer` | An array |
| `sampler`, `constexpr sampler` | ``Sampler``, a value like any other |
| `coherent(device)` | ``Shares/coherent``, and the same on a ``MutableTexture`` |
| `interpolant<T, P>` | ``Between`` |
| `vertex_value<T>` | ``OfCorners`` |
| `visible_function_table` | ``Functions`` |
| `tensor`, `cooperative_tensor` | `Tensor` in the module `ShaderTensors`, with the rank in its type |
| `acceleration_structure`, `intersector`, `intersection_query` | `RayShape` and `RayScene` in the module `ShaderRays` |
| `get_instance_acceleration_structure` … | `scene.shape(i)`: a shape by itself, as it was built |
| `max_levels<n>` | `RaySceneOfScenes<n>`, where `n` is how many instances there are at most on the way to a shape, from 2 to 15 |
| `command_buffer`, `render_command`, `compute_command` | `DrawList` and `DispatchList` in the module `ShaderCommands` |
| `uniform<T>` | Not needed: what is the same for all threads is seen by itself |

### Operators (chapter 3)

All of them, for vectors and matrices too. Shifts by more bits than there are, and divisions of whole numbers by zero, give what the GPU gives, and nothing undefined is done with them.

### Address spaces (chapter 4)

Nobody has to say one. `groupRoom(_:count:)` is memory of a group, `tileRoom(_:count:number:)` that of a tile, `room(_:count:)` that of a thread. An array of Swift becomes `constant` memory of the shader when its index is a number of the GPU: `Reads(known: table)[i]`.

### Functions and their attributes (chapter 5)

| In Metal's language | Here |
| --- | --- |
| `kernel`, `vertex`, `fragment`, `[[object]]`, `[[mesh]]` | ``Shader``, or `@Kernel` and `@Drawing` from swift-gpu |
| Tile functions, `[[imageblock_data]]` | A kernel that asks for ``TileMemory`` or ``TileColor`` |
| `[[visible]]` | `Shader.function` |
| `[[intersection]]` | The closure after `nearest(ray)`. It is a part of the shader that asks |
| `[[patch]]`, `[[control_points]]` | `Patches` in `ShaderShapes`, which are an object and a mesh shader. Metal 4 has no others |
| `[[buffer(n)]]`, `[[texture(n)]]`, `[[stage_in]]`, vertex descriptors | Nothing. Arguments are asked for, and corners are read from arrays |
| `[[function_constant(n)]]`, `[[stitchable]]` | Nothing. What Swift knows while a shader is written down is a part of it |
| `[[thread_position_in_grid]]` and others that are given | Properties of ``KernelInputs``, ``VertexInputs``, ``FragmentInputs``, ``MeshInputs`` and ``ObjectInputs`` |
| `[[color(n)]]`, `[[depth]]`, `[[sample_mask]]`, `[[stencil]]`, `[[index(1)]]` | ``Targets`` |
| `[[flat]]`, `[[centroid_perspective]]` … `[[clip_distance]]`, `[[render_target_array_index]]`, `[[primitive_culled]]` | What a ``VaryingVisitor`` is asked for |
| `[[early_fragment_tests]]`, `[[raster_order_group(n)]]`, `[[invariant]]` | `testFirst()`, `takeTurns()`, `keepPlaces()` |

### The library (chapter 6)

| In Metal's language | Here |
| --- | --- |
| Common, integer, relational, math, geometric and matrix functions | The same names, or a word of Swift where the name is none: `extract_bits` is ``bits(_:from:count:)``, `addsat` is ``addSaturated(_:_:)``, `mulhi` is ``multiplyHigh(_:_:)`` |
| `-fmetal-math-mode=relaxed` | What a shader has if it says nothing: formulas may be put in another order, and ∞ and what isn't a number stay what they are |
| — | What C has and Metal's language hasn't: ``expm1(_:)``, ``log1p(_:)``, ``logAddExp(_:_:)``, ``erf(_:)``, ``erfc(_:)`` and ``inverseErf(_:)`` |
| `precise::`, `-fmetal-math-mode=safe` | `precisely { … }` around a part, or `precise: true` for a whole shader |
| `-fmetal-math-mode=fast` | `assumingFinite { … }` around a part that never sees ∞ and never makes what isn't a number. We have seen no shader that gets quicker by it |
| `simd_…`, `quad_…` | ``SIMDGroup`` and ``QuadGroup`` |
| `threadgroup_barrier`, `simdgroup_barrier`, `atomic_thread_fence` | `barrier(_:ofSIMDGroup:)` and `fence(_:_:_:)` |
| `sample`, `read`, `gather`, `sample_compare`, `write`, `calculate_clamped_lod` and the rest of textures, atomics in them and sparse ones | Members of the textures: `picture.sample(p, level: 2)`, `picture.beside(1, 0).sample(p)`, `sampleIfThere` |
| `block_read` (4.1) | `picture.pair(p)` and `picture.pair(p, .down)`: two pixels that are beside or below each other |
| `write` with a rounding mode (4.1) | `canvas.rounding(.nearest)`, and then as ever |
| `write` of an `imageblock_slice` | `canvas.take(tile, at: p.corner) { $0.color }`: a whole tile into a texture |
| `rasterization_rate_map_decoder` | ``RateMap``: `asDrawn(place)` and `inPicture(drawn)` |
| `pack_…`, `unpack_…` | ``pack(_:_:)`` and ``unpack(_:_:as:)`` |
| `metal_fp8_e4m3_format`, `metal_fp8_e5m2_format`, `metal_fp4_e2m1_format` (4.1) | The same two, with ``SmallFloats`` and ``TinyFloats``: `pack(x, .e4m3x4)`. Whole matrices of them are in swift-tensors |
| `dfdx`, `discard_fragment` | `dfdx`, ``FragmentInputs/discard()`` |
| `os_log` | ``note(_:)``, with values in the text as Swift has them |
| Curves | `Curve` in `ShaderShapes` |

### Slopes

Metal's language has nothing like `withGradient(at:)`. It gives the value of a function and how much that changes with what the function is given, which is a part of the same shader:

```swift
let normal = normalize(withGradient(at: place) { distance(toShapesFrom: $0) }.gradient)
```

It goes through `If` and loops too, however often they go round. And where you know a shorter way back, or one that doesn't overflow, you give it along with the value:

```swift
let p = 1 / (1 + exp(-x))
let y = withGradient(of: log(1 + exp(x)), to: x) { $0 * p }
```

### Performance primitives (chapter 7)

`matmul2d` is `SIMDGroupSums` in the module `ShaderTensors`: the part of a product that a SIMD group makes at once. From the Apple 10 family on, a GPU has a unit for it in each core, and there it is three to four times as fast for matrices of 16 bits. `cooperative_tensor` is what it holds, which you go through with `forEach` and `update`. Whole products, `convolution2d` and the reductions are functions of [swift-tensors](https://github.com/414141x0/swift-tensors), which goes to those units by itself.

### What is missing

- Tables of intersection functions, on purpose: rays ask the shader itself, also about what moves. Where the GPU can only call functions, the closure is taken out of the shader and becomes one.
- Networks as Core ML packages, which the host runs on the GPU. They aren't shaders.

And some things are here, but need a GPU of the Apple 10 family: a ``Sampler`` that takes the least or the largest, or that is shifted by levels, and ``OfCorners``.
