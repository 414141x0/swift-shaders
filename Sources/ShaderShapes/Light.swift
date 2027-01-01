// ShaderShapes/Light.swift
// From the numbers of a screen to light, and back.

public import Shaders

/// The numbers of an sRGB screen, as most pictures have them.
public enum SRGB {
    /// How much light each of them is.
    public static func opened(_ c: float3) -> float3 { select(c <= 0.04045, c / 12.92, pow((c + 0.055) / 1.055, 2.4)) }
    /// The numbers for some light. What is too bright for the screen is as bright as it can be.
    public static func closed(_ light: float3) -> float3 { let c = saturate(light); return select(c <= 0.0031308, c * 12.92, 1.055 * pow(c, 1 / 2.4) - 0.055) }
}
/// Hides the steps between the colours of a screen with 8 bits: add it to them, divided by 255.
public func dither(at pixel: float2) -> float { fract(52.9829189 * fract(dot(pixel, [0.06711056, 0.00583715]))) - 0.5 }
