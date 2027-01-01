// ShaderDialect/OnGPU.swift
// Ordinary Swift for the GPU.

/// Writes the body of a function in the language of shaders, so that `if`, `for`, `while`, `var` and `return` in it are for the GPU:
///
///     @OnGPU func power(x: float, n: uint) -> float {
///         if n == 0 { return 1 }
///         var all = x
///         for _ in 1..<n { all *= x }
///         return all > 1000 ? 1000 : all
///     }
///
/// It is the same as with `If`, `For`, `While`, `@Local` and `Function` from the module `Shaders`, and the two can be mixed. What is known while the shader is written down is
/// decided then: an `if` with a `Bool` of Swift is no branch, and a `for` over an array is its body many times.
///
/// Variables whose type begins with a capital letter or a bracket, such as `var sizes: [float]`, stay those of Swift. So do `switch`, `if let` and `do`.
@attached(body) public macro OnGPU() = #externalMacro(module: "ShaderDialectPlugin", type: "OnGPU")
