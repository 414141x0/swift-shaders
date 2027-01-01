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

## Topics

### Shaders

- ``Shader``
- ``KernelInputs``
- ``VertexInputs``
- ``FragmentInputs``
- ``Varyings``
- ``Targets``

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

### Memory

- ``Reads``
- ``Writes``
- ``Shares``
- ``Own``
- ``StoredArray``
- ``Element``
- ``Atomic``

### Textures

- ``Texture``
- ``TextureLayers``
- ``TextureCube``
- ``TextureVolume``
- ``TextureDepth``
- ``Textures``
- ``Canvas``
- ``Sampler``

### Control

- ``Local``
- ``Give``
- ``Leave``

### Together

- ``SIMDGroup``
