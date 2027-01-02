# ``Shaders``

Programs for the GPU, written in Swift.

## Overview

A ``Shader`` is made of a closure. It runs once, and notes what it does with the values that it is given. What the GPU then does is what was noted.

```swift
let scale = Shader.kernel("scale") { p in
    let from = p.reads(float.self), to = p.writes(float.self), by = p.value(float.self)
    to[p.own] = from[p.index] * by
}
```

The arguments are asked for in the order in which the program gives them. With `@Kernel` and `@Drawing` from swift-gpu, a struct says them once for both sides.

### What is decided when

An `if` of Swift is decided while the shader is written down, and leaves no trace. `If`, `While` and `For` are for the GPU, and a variable that they change is a ``Local``. The macro `@OnGPU` of the module `ShaderDialect` writes these for you.

### Memory

``Reads`` is for reading, ``Writes`` has a place for each thread, and ``Shares`` is for everybody. None of them can be left: an index that is too large is that of the last value.

### Other modules

What not every shader needs has a module of its own: `ShaderRays` for rays and scenes, `ShaderTensors` for numbers with several indices, `ShaderCommands` for draws and jobs that a shader writes, and `ShaderShapes` for boxes, shadows, curves and patches. They are made of what is public here, or of a few instructions more.

## Topics

### Articles

- <doc:FromMetal>

### Shaders

- ``Shader``
- ``KernelInputs``
- ``VertexInputs``
- ``FragmentInputs``
- ``Varyings``
- ``Targets``
- ``Between``
- ``OfCorners``

### Functions and tiles

- ``Parts``
- ``ShaderFunction``
- ``Functions``
- ``TileMemory``
- ``TileColor``

### Meshes

- ``Mesh``
- ``MeshInputs``
- ``ObjectInputs``

### Values

- ``Value``
- ``Vector``
- ``Flags``
- ``Matrix``
- ``SIMDGroupMatrix``
- ``BFloat16``
- ``PackedForm``
- ``SmallFloats``
- ``TinyFloats``
- ``PackedRounding``

### Memory

- ``Reads``
- ``Writes``
- ``Shares``
- ``Own``
- ``StoredArray``
- ``Storable``
- ``Stored``
- ``Handles``
- ``Element``
- ``Atomic``

### Textures

- ``TextureOf``
- ``Texture``
- ``TextureLine``
- ``Layers``
- ``TextureCube``
- ``TextureVolume``
- ``TextureDepth``
- ``TextureSamples``
- ``Textures``
- ``Canvas``
- ``MutableTexture``
- ``Sampler``
- ``RateMap``

### Control

- ``Local``
- ``Give``
- ``Leave``

### Functions that C has

- ``expm1(_:)``
- ``log1p(_:)``
- ``logAddExp(_:_:)``
- ``erf(_:)``
- ``erfc(_:)``
- ``inverseErf(_:)``

### Slopes

- ``withGradient(at:_:)``
- ``withGradient(at:_:_:)``
- ``withGradient(at:_:_:_:)``
- ``withGradient(of:to:_:)``
- ``withGradient(of:to:_:_:)``
- ``withGradient(of:to:_:_:_:)``
- ``withoutGradient(_:)``
- ``Shader/following(_:)``

### Together

- ``SIMDGroup``
- ``QuadGroup``

### Looking for mistakes

- ``note(_:)``
