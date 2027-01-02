// Shaders/RateMap.swift

import ShaderIR

/// What the host knows about a picture that is drawn with fewer pixels where nobody looks so closely: at its edge, or wherever the eye isn't.
///
/// Such a picture is smaller than what is seen of it, and not by the same everywhere. Whoever reads it later asks here where a place of the one is in the other:
///
///     let map = p.next(RateMap.self), drawn = p.texture()
///     colour = drawn.sample(map.asDrawn(place), Sampler(inPixels: true))
public struct RateMap: ShaderArgument {
    private let data: Node
    public init(from inputs: some ShaderInputs) { data = inputs.buffer(.reads, ValueType(.uint8), 1, in: .constant).pointer }
    /// Where in the picture, as it is seen, something is that was drawn there. Both are in pixels.
    /// - Parameter layer: Which of the maps, if there is one for each eye.
    public func inPicture(_ drawn: float2, layer: uint = 0) -> float2 { float2(.inPicture, drawn.node, data, layer.node) }
    public func inPicture(_ drawn: uint2, layer: uint = 0) -> uint2 { uint2(.inPicture, drawn.node, data, layer.node) }
    /// Where something of the picture was drawn.
    public func asDrawn(_ place: float2, layer: uint = 0) -> float2 { float2(.asDrawn, place.node, data, layer.node) }
    public func asDrawn(_ place: uint2, layer: uint = 0) -> uint2 { uint2(.asDrawn, place.node, data, layer.node) }
}
