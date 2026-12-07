// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "StableAudioKit",
    platforms: [
        .macOS(.v26),
        .iOS(.v26)
    ],
    products: [
        // Core: model registry + shared types + engine protocol + the
        // zero-dependency cloud engine (any HTTP text-to-audio endpoint).
        .library(name: "StableAudioKit", targets: ["StableAudioKit"]),
        // On-device Stable Audio 3 via MLX: Stability's own MLX inference,
        // ported to Swift, running their published .npz weights — opt-in.
        .library(name: "StableAudioKitMLX", targets: ["StableAudioKitMLX"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift.git", .upToNextMinor(from: "0.33.0")),
    ],
    targets: [
        .target(
            name: "StableAudioKit",
            dependencies: []
        ),
        .target(
            name: "StableAudioKitMLX",
            dependencies: [
                "StableAudioKit",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
            ]
        ),
        .testTarget(
            name: "StableAudioKitTests",
            dependencies: [
                "StableAudioKit",
                "StableAudioKitMLX",
                .product(name: "MLX", package: "mlx-swift"),
            ]
        ),
        // Driver: generate, time, tokenize and dump every stage for the
        // parity check against Stability's Python runner. Not a product.
        .executableTarget(
            name: "sa3-mlx",
            dependencies: [
                "StableAudioKit",
                "StableAudioKitMLX",
                .product(name: "MLX", package: "mlx-swift"),
            ]
        ),
    ]
)

// Swift 7's import rule, today: a file must import every module whose members
// it uses, rather than leaning on another file's imports.
for target in package.targets where target.type != .system && target.type != .binary && target.type != .plugin {
    target.swiftSettings = (target.swiftSettings ?? []) + [.enableUpcomingFeature("MemberImportVisibility")]
}
