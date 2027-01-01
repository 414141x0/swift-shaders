// swift-tools-version: 6.4

import CompilerPluginSupport
import PackageDescription

let settings: [SwiftSetting] = [.enableExperimentalFeature("Lifetimes"), .swiftLanguageMode(.v6), .strictMemorySafety()]

let package = Package(
    name: "swift-shaders",
    platforms: [.macOS("27.0"), .iOS("27.0"), .tvOS("27.0"), .visionOS("27.0")],
    products: [
        .library(name: "Shaders", targets: ["Shaders"]),
        .library(name: "ShaderDialect", targets: ["ShaderDialect"]),
        .library(name: "ShaderShapes", targets: ["ShaderShapes"]),
        .library(name: "ShaderRays", targets: ["ShaderRays"]),
        .library(name: "ShaderTensors", targets: ["ShaderTensors"]),
        .library(name: "ShaderCommands", targets: ["ShaderCommands"]),
        .library(name: "ShaderIR", targets: ["ShaderIR"]),
        .library(name: "AIR", targets: ["AIR"]),
    ],
    dependencies: [.package(url: "https://github.com/414141x0/swift-sync", from: "0.2.1")],
    targets: [
        .target(name: "ShaderIR", swiftSettings: settings),
        .target(name: "AIR", dependencies: ["ShaderIR"], swiftSettings: settings),
        .target(name: "Shaders", dependencies: ["ShaderIR", .product(name: "Sync", package: "swift-sync")], swiftSettings: settings),
        .macro(name: "ShaderDialectPlugin", swiftSettings: settings),
        .target(name: "ShaderDialect", dependencies: ["ShaderDialectPlugin", "Shaders"], swiftSettings: settings),
        .target(name: "ShaderShapes", dependencies: ["Shaders", "ShaderDialect"], swiftSettings: settings),
        .target(name: "ShaderRays", dependencies: ["Shaders", "ShaderDialect"], swiftSettings: settings),
        .target(name: "ShaderTensors", dependencies: ["Shaders"], swiftSettings: settings),
        .target(name: "ShaderCommands", dependencies: ["Shaders"], swiftSettings: settings),
        .testTarget(name: "ShaderTests", dependencies: ["Shaders", "ShaderDialect", "ShaderShapes", "ShaderRays", "ShaderTensors", "ShaderCommands", "AIR"], swiftSettings: settings),
    ]
)
