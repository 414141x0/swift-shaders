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
| `precise::`, `-fno-fast-math` | `precisely { … }` around a part, or `precise: true` for a whole shader |
| `simd_…`, `quad_…` | ``SIMDGroup`` and ``QuadGroup`` |
| `threadgroup_barrier`, `simdgroup_barrier`, `atomic_thread_fence` | `barrier(_:ofSIMDGroup:)` and `fence(_:_:_:)` |
| `sample`, `read`, `gather`, `sample_compare`, `write`, `calculate_clamped_lod` and the rest of textures, atomics in them and sparse ones | Members of the textures: `picture.sample(p, level: 2)`, `picture.beside(1, 0).sample(p)`, `sampleIfThere` |
| `pack_…`, `unpack_…` | ``pack(_:_:)`` and ``unpack(_:_:as:)`` |
| `dfdx`, `discard_fragment` | `dfdx`, ``FragmentInputs/discard()`` |
| `os_log` | ``note(_:)``, with values in the text as Swift has them |
| Curves | `Curve` in `ShaderShapes` |

### Performance primitives (chapter 7)

`matmul2d`, `convolution2d` and the reductions are functions of [swift-tensors](https://github.com/414141x0/swift-tensors), written with what is here.

### What is missing

- Ray tracing: getting the shape of an instance back from its scene (keep it in an array of your own). Tables of intersection functions are missing on purpose, as rays ask the shader itself. That costs one thing: a ray that asks can't see what moves. Triangles, curves and instances that move are seen by rays that don't ask.
- Textures: reading a block at once (`block_read`, 4.1), how colours are rounded when they are written, and copying a whole tile into a texture from a kernel.
- Numbers with 4 and 8 bits that have a fraction (4.1). Whole numbers of 2, 4 and 8 bits are in swift-tensors.
- Decoding of variable rasterization rates.
- The math mode `relaxed`, between fast and safe.
- Networks as Core ML packages, which the host runs on the GPU. They aren't shaders.

And some things are here, but need a GPU of the Apple 10 family: a ``Sampler`` that takes the least or the largest, or that is shifted by levels, and ``OfCorners``.
