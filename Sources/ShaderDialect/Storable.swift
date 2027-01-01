// ShaderDialect/Storable.swift
// Structs that the host and shaders share.

import Shaders

/// Makes a struct one that can be written into the memory of the GPU, and read from there: each of its fields has to be `Storable` too. Shaders read it by the names of its fields.
///
///     @Storable struct Lamp { var place: SIMD3<Float>, strength: Float }
@attached(extension, conformances: Storable, names: named(store), named(init)) public macro Storable() = #externalMacro(module: "ShaderDialectPlugin", type: "Storable")
