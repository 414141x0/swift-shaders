# swift-shaders

Shaders in Swift, for Apple's GPUs. Not Swift that is turned into Metal's language, and not a tool that runs before the build: a shader is a value in your program, and a small compiler in the same program makes what the GPU's driver takes. There is no source text anywhere, and no LLVM.

```swift
import GPU              // swift-gpu, which runs it
import GPUMetal
import ShaderDialect
import Shaders

@Kernel struct Scale {
    let from: Reads<Float>, to: Writes<Float>, factor: float

    @OnGPU func body(_ thread: KernelInputs) {
        let x = from[thread.index] * factor
        if x > 1000 { to[thread.own] = 0 } else { to[thread.own] = x }
    }
}

let gpu = try MetalDevice(), scale = try gpu.makeKernel(Scale.self)
try await gpu.run(scale(count: numbers.count, from: numbers, to: results, factor: 2))
```

`float`, `float4`, `half3`, `uint` and so on are what the GPU has; `Float` and `SIMD4<Float>` are what the program has. Everything around them is ordinary Swift: functions, structs, generics, closures, extensions, packages. So is the help that you get from the compiler and the editor.

## What can't go wrong any more

| | |
| --- | --- |
| The program gives a shader something else than it asks for | doesn't compile: both sides come from the same struct |
| A shader writes to what it only reads | doesn't compile: `Reads`, `Writes` and `Shares` are different types |
| Two threads write to the same place by mistake | `Writes` takes only `thread.own`, a place that no other thread has |
| A job reads what it is overwriting | doesn't compile with memory that has an owner, see [swift-gpu](https://github.com/414141x0/swift-gpu) |
| An index is too large | is that of the last value, always. Arrays know how long they are, on the GPU too |
| A corner and a pixel understand each other wrongly | both go through the same `Varyings` |

Checking an index costs one instruction, and none where one can tell that it isn't needed. On an M4 Pro that is 10 to 12 % for running totals, where there is little else to do, and 1 % for products of matrices. To find a wrong index, ask the device to tell: `MetalDevice(reportsMistakes: true)` throws an error that names the array, the index and the length.

## Two ways to write `if`

Shaders are written down by running them once. So Swift's own `if` and `for` decide *then*, and what they decide costs the GPU nothing:

```swift
func blur(_ t: Texture<Float>, at p: float2, radius: Int) -> float4 {
    var sum = float4()
    for x in -radius...radius { sum += t.sample(p + float2(float(x), 0)) }      // 2 · radius + 1 looks, and no loop
    return sum / float(2 * radius + 1)
}
```

What the GPU is to decide is written with `If`, `For`, `While` and `@Local`. Or you put `@OnGPU` in front of a function, and go on writing `if`, `switch`, `for`, `while`, `guard`, `var`, `break` and `return`:

```swift
@OnGPU func steps(_ n: uint) -> uint {
    var x = n, count = uint(0)
    while x > 1 {
        x = x % 2 == 0 ? x / 2 : 3 * x + 1
        count += 1
    }
    return count
}
```

Functions of both kinds call each other. An `if` in an `@OnGPU` function whose condition is a `Bool` of Swift, or a value that is known, is decided at once. That is how one function becomes many: give it a closure, a type or a number, and you get a shader that was made for it, without `#define` and without a list of variants. It is worth it: converting a picture from sRGB to Display P3 takes 0.24 ms with a shader that was made for just that, and 0.53 ms with one that can do all spaces.

```swift
func reduced<T: HostNumber>(_ all: Reads<T>, _ join: (Value<T>, Value<T>) -> Value<T>) -> Value<T> { … }
```

## What there is

- **Numbers**: `bool`, `half`, `float`, `bfloat`, whole numbers of 8 to 64 bits, all of them with 2, 3 and 4 lanes and with lanes in any order (`v.xyz`, `v[2, 1, 0]`), matrices, and 8 × 8 matrices that a SIMD group multiplies together.
- **Shaders**: kernels, corners, pixels, mesh and object shaders, and kernels in the middle of a pass, which see what each pixel has kept on its tile.
- **Memory**: arrays of numbers and of your structs, whose fields are read by name (`boxes[i].frame`), arrays that are found in memory (`StoredArray`), memory of a thread, a group and a tile, atomics, barriers.
- **Textures**: lines, flat ones, layers, cubes, volumes, depth, and several samples for each pixel. By level, bias or steps, four pixels at once, comparisons, atomics. As many as you like, chosen on the GPU. Writing to them, and reading what is painted already.
- **Functions**: Metal's library, with the same names where they are words, `erf`, `log1p` and others that it hasn't, and what SIMD groups do together. `note("\(x) at \(i)")` writes a line into the log of the program.
- **Functions that the GPU chooses**: `materials[surface.material](surface)`.
- **Slopes**: `withGradient(at: x) { … }` gives the value of a function and how much it changes, for any formula, and also through `If` and loops. What was written down is gone through once more, so it is one shader, and there is nothing to derive by hand. Slopes have slopes too. And they go through textures, to where a picture is looked at: how much what is seen changes if the place moves. Where you know a better way back, say it: `withGradient(of: log(1 + exp(x)), to: x) { $0 * p }`. And `shader.following([0])` is a whole kernel once more, which also says how much everything that it writes changes if its first array does, through memory, pictures and across threads.

And what not every shader needs, each in a module of its own:

**`ShaderRays`**. A ray is a value, and a scene answers it. What nobody asks about a hit isn't worked out.

```swift
let hit = scene.nearest(Ray(from: eye, along: direction).ignoring(.back))
If(hit.isHit) { color = shaded(hit.place, materials[hit.label]) }
let isDark = scene.isBlocked(Ray(from: hit.place, to: lamp, near: 0.001))
```

A closure after `nearest(ray)` is asked about everything that isn't solid: leaves with holes, or balls in boxes. So there are no tables of functions, and no order of arguments to keep. It works for what moves too: `Ray(from: eye, along: direction).at(time: 0.5)`.

**`ShaderTensors`**. Numbers with up to as many indices as you like. How many is a part of the type: `Tensor<Float16, 3>`. `SIMDGroupSums` multiplies matrices with the units that the newest GPUs have for that, and with what there is on any other. What nets are made of is in [swift-tensors](https://github.com/414141x0/swift-tensors).

**`ShaderCommands`**. Shaders that decide what is drawn: `draws[i].use(look)`, `.give(arguments)`, `.corners(6)`.

**`ShaderShapes`**. Boxes with round corners as Apple draws them, their blurred shadows, light in and out of sRGB, curves, and `Patches`: surfaces that are cut as finely as they need to be.

Coming from Metal's language? [This page](Sources/Shaders/Shaders.docc/FromMetal.md) has a line for each part of its specification, and says what is missing.

## How it works

```text
Swift  ──records──▶  Program (ShaderIR)  ──▶  AIR  ──driver──▶  machine code
```

Each operation notes itself in a `Program`: 32 bytes for each instruction, in a form where every value is made once. What is known is worked out on the way, what nobody needs is left out, and questions about the same number are asked at once. Then the module `AIR` writes the bits of Apple's intermediate form and the library around them, in one pass. That is the lowest level that Apple lets a program hand over. What the driver makes of it depends on the chip, and isn't documented.

How long it takes until a shader can run, on an M4 Pro:

| | Swift, to the library | Metal's language, to the library | The driver, for both |
| --- | ---: | ---: | ---: |
| 1 step | 0.11 ms | 4.0 ms | 6 ms |
| 20 steps | 0.17 ms | 6.3 ms | 22 ms |
| 100 steps | 0.45 ms | 15.5 ms | 91 ms |

So shaders can be made while the program runs, but not in the middle of a frame: the driver's part stays. It keeps what it made, and the second time is quick.

What comes out is as fast as what Apple's compiler makes: the kernels of swift-gpu need about the same time as they did in Metal's language, now with every index checked, and large matrices a quarter less.

| Module | |
| --- | --- |
| `Shaders` | the language |
| `ShaderDialect` | `@OnGPU`. Its plugin is 600 lines without swift-syntax, and takes seconds to compile |
| `ShaderRays` | rays, scenes, and what they hit |
| `ShaderTensors` | numbers with several indices |
| `ShaderCommands` | draws and jobs that shaders write |
| `ShaderShapes` | shapes, light, curves and patches |
| `ShaderIR` | the program as data. For another GPU, read this |
| `AIR` | programs as libraries for Metal: `AIR.library([shader.program])` |

All but the plugin are free of `unsafe`, and compile as Embedded Swift. `Tools/audit.sh` makes sure of both.

`shader.program.text` is a shader as people read it, and the tests write down all of theirs if you name a folder. So after a change in here you see what it did to each of them:

```text
SHADERS=$PWD/before swift test       # without the change, and then with it into another folder
Tools/compare.sh before after
```

## Good to know

- Long formulas with many literals can take Swift's type checker forever. Give parts of them names.
- A `var` outside of `@OnGPU` is one of Swift: in an `If` it changes while the shader is written down, and not on the GPU. Use `@Local var` there. If a value from inside of an `If` is used outside, you are told.
- Colours with fewer than four lanes are opaque.
- All tests pass on an M4 Pro, on an iPhone with an A19 Pro and on one with an A14. Rays from addresses, a rounding mode for pixels and lines and points in several layers need the Apple 9 family, that is M3, A17 Pro or newer: older GPUs don't have them, or get them wrong.
- Rays need Metal 4, and no simulator has it. Samplers that take the least or the largest, and values of each corner of a triangle, need a GPU of the Apple 10 family.
- Loops of Swift write down every step. That is right for what is innermost; around it `For` is better, because the driver takes long for thousands of steps, as the table above says. And writing a shader down takes the processor some microseconds each time, so keep a kernel, or a plan, for what is done again and again.
- Apple's compiler counts too many ones if `popcount` gets the lower 8 or 16 bits of a number that is also used as a whole: it counts those of the whole. So ones are always counted in 32 bits here, after the others were taken away.
- Apple's compiler gives wrong numbers for some loops whose variables feed each other, as in `(x, z) = (z * 7, x - z * 3)`, mostly if there is a loop in a loop, and also in Metal's language. What is wanted after a loop is worked out behind it then, from variables that were already overwritten. Such loops are written down so that it leaves them as they are, which takes no time. Of 24 000 programs made by chance, half of them to provoke it, 72 were wrong without that, and 3 still are. `LoopTests` makes them, and compares with the processor.
- C has a type `uint` too. In files that import Foundation or Metal, say which one you mean: `typealias uint = Shaders.uint`.

## Add it

```swift
.package(url: "https://github.com/414141x0/swift-shaders.git", .upToNextMinor(from: "0.2.5"))
```

and `.product(name: "Shaders", package: "swift-shaders")` and `"ShaderDialect"` to the target. Needs Swift 6.4 and macOS, iOS, tvOS or visionOS 27. To run shaders, take [swift-gpu](https://github.com/414141x0/swift-gpu).

## Licence

MIT, see [LICENSE](LICENSE).
