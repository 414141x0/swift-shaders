// ShaderDialectPlugin/Interface.swift
// Both sides of a shader from one struct: what its shader asks for, and what the program gives for it.

/// A struct whose constants are the arguments of a shader.
struct Interface {
    private enum Use: String { case reads, writes, value }
    private struct Argument {
        var name: String, type: String
        /// What is done with it, and what the program has that owns such a thing.
        var use = Use.value, owner = ""
    }
    private let name: String, access: String, all: [Piece]
    private var arguments: [Argument] = []

    private init(_ source: String, _ attribute: String) throws(Mistake) {
        let pieces = try Reader.pieces(source)
        guard let word = pieces.firstIndex(where: { $0.isWord("struct") }), word + 1 < pieces.count, let braces = pieces.firstIndex(where: { $0.isBraces }) else {
            throw Mistake(message: "\(attribute) belongs in front of a struct", place: 0)
        }
        name = pieces[word + 1].text; all = pieces[braces].inside
        access = pieces[..<word].first { $0.isWord("public") || $0.isWord("package") }.map { $0.text + " " } ?? ""
        var i = 0
        while i < all.count {
            guard all[i].isWord("let"), i == 0 || !all[i - 1].isWord("static") else { i += 1; continue }
            i += 1
            try read(&i)
        }
    }
    /// The names and types behind one `let`.
    private mutating func read(_ i: inout Int) throws(Mistake) {
        /// Goes to the end of a type or a value: to the next comma, or to the end of the line unless something is still open.
        func skip(_ i: inout Int) -> ArraySlice<Piece> {
            let start = i
            var depth = 0
            while i < all.count, depth > 0 || !(all[i].isSign(",") || all[i].isSign(";") || all[i].isSign("=") || (i > start && all[i].first.beginsLine)) {
                if case .token(let t) = all[i], t.kind == .sign { depth += t.text.reduce(0) { $0 + ($1 == "<" ? 1 : $1 == ">" ? -1 : 0) } }
                i += 1
            }
            return all[start..<i]
        }
        while i < all.count {
            let first = all[i].first
            i += 1
            var type: ArraySlice<Piece> = []
            if i < all.count, all[i].isSign(":") { i += 1; type = skip(&i) }
            // What has a value already is no argument.
            if i < all.count, all[i].isSign("=") { i += 1; _ = skip(&i) } else {
                guard let word = type.first else { throw Mistake(message: "the type of `\(first.text)` has to be written down", place: first.place) }
                var a = Argument(name: first.text, type: Rewriter.text(type).trimmed)
                /// What is in the angle brackets of the type.
                let inside = a.type.drop { $0 != "<" }.dropFirst().dropLast(), isPainted = ["Canvas", "MutableTexture"].contains { inside.hasPrefix($0) }
                (a.use, a.owner) = switch word.text {
                case "Reads", "Textures", "Handles": (.reads, "GPUUniqueArray<\(a.type).Stored, Device>")
                case "Writes", "Shares": (.writes, "GPUUniqueArray<\(a.type).Stored, Device>")
                case "Tensor": (.reads, "GPUUniqueTensor<\(inside), Device>")
                case "OwnTensor", "MutableTensor": (.writes, "GPUUniqueTensor<\(inside), Device>")
                case "Layers": (isPainted ? .writes : .reads, "GPUUniqueTexture<Device>")
                case let t where t.hasPrefix("Texture") || t.hasPrefix("Samples"): (.reads, "GPUUniqueTexture<Device>")
                case let t where t.hasPrefix("Canvas") || t.hasPrefix("MutableTexture"): (.writes, "GPUUniqueTexture<Device>")
                default: (.value, "")
                }
                arguments.append(a)
            }
            guard i < all.count, all[i].isSign(",") else { return }
            i += 1
        }
    }
    /// What is in the brackets behind the name of a function, or `nil` if there is no such function.
    private func inputs(of function: String) -> [Piece]? {
        for i in all.indices where all[i].isWord("func") && i + 2 < all.count && all[i + 1].isWord(function) { return all[i + 2].inside }
        return nil
    }
    /// A function that says what one call gets, for handles and for memory that has an owner. An argument may have any name, so its own names are ones that nobody uses.
    private func call(_ first: String, _ result: String, _ make: (_ arguments: String) -> String, owned: String?) -> String {
        func list(_ all: [String]) -> String { ([first] + all).joined(separator: ", ") }
        var out = "    \(access)func callAsFunction(\(list(arguments.map { "\($0.name): \($0.type).Given" }))) -> \(result) {\n        var __given = GPUArguments()\n"
        for a in arguments { out += "        __given.append(\(a.use == .reads ? "reading: " : "")\(a.name))\n" }
        out += "        return \(make("__given"))\n    }\n"
        guard let owned, arguments.contains(where: { $0.use != .value }) else { return out }
        let parameters = arguments.map { a in
            if a.use == .value { return "\(a.name): \(a.type).Given" }
            return "\(a.name): \(a.use == .reads ? "borrowing" : "inout") \(a.owner)"
        }
        out += "    \(access)func callAsFunction<Device: GPUDevice>(\(list(parameters))) -> \(owned) {\n        var __given = GPUAccess()\n"
        for a in arguments { out += "        __given.\(a.use.rawValue)(\(a.use == .writes ? "&" : "")\(a.name))\n" }
        return out + "        return \(owned)(self.kernel, count: __count.times, __given)\n    }\n"
    }

    /// The members of a struct with `@Kernel`.
    static func kernel(_ source: String, attribute: String) throws(Mistake) -> String {
        let s = try Interface(source, "@Kernel"), options = Rewriter.text(try Reader.pieces(attribute).last?.inside[...] ?? []), a = s.access
        guard s.inputs(of: "body") != nil else { throw Mistake(message: "@Kernel needs a `func body(_ thread: KernelInputs)`", place: 0) }
        return """
        \(s.start)
        \(a)static var shader: Shader { Shader.kernel("\(s.name)"\(options.isEmpty ? "" : ", " + options)) { Self($0).body($0) } }
        \(a)struct Kernel: GPUKernelOfShader {
            \(a)let kernel: GPUKernel
            \(a)init(_ kernel: GPUKernel) { self.kernel = kernel }
        \(s.call("count __count: some GPUTimes", "GPUJob", { "GPUJob(self.kernel, count: __count.times, \($0))" }, owned: "GPUOwnedJob"))}
        """
    }
    /// The members of a struct with `@Drawing`.
    static func drawing(_ source: String) throws(Mistake) -> String {
        let s = try Interface(source, "@Drawing"), a = s.access
        guard s.inputs(of: "corner") != nil, let pixel = s.inputs(of: "pixel") else { throw Mistake(message: "@Drawing needs a `func corner(_ v: VertexInputs)` and a `func pixel(_ p: FragmentInputs, …)`", place: 0) }
        let isAlone = !pixel.contains { $0.isSign(",") }
        return """
        \(s.start)
        \(a)static var corners: Shader { Shader.vertex("\(s.name)_corners") { Self($0).corner($0) } }
        \(a)static var pixels: Shader { Shader.fragment("\(s.name)_pixels") { \(isAlone ? "Self($0).pixel($0)" : "p, c in Self(p).pixel(p, c)") } }
        \(a)struct Pipeline: GPUPipelineOfShaders {
            \(a)let pipeline: GPUPipeline
            \(a)init(_ pipeline: GPUPipeline) { self.pipeline = pipeline }
        \(s.call("_ __shape: GPUDraw.Shape = .triangleStrip, corners __corners: Int = 4, count __count: Int = 1", "GPUDraw", { "GPUDraw(self.pipeline, __shape, vertexCount: __corners, instanceCount: __count, \($0))" }, owned: nil))}
        """
    }
    private var start: String { "\(access)init(_ inputs: some ShaderInputs) {" + arguments.map { " \($0.name) = .init(from: inputs);" }.joined() + " }" }
}
