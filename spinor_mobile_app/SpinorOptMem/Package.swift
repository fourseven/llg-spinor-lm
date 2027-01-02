// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "SpinorOptMem",
    platforms: [
        .iOS(.v17),
        .macOS(.v14),
    ],
    products: [
        .library(
            name: "SpinorOptMemCore",
            targets: ["SpinorOptMemCore"]
        ),
    ],
    targets: [
        .target(
            name: "SpinorOptMemCore",
            path: "Core"
        ),
        .testTarget(
            name: "SpinorOptMemTests",
            dependencies: ["SpinorOptMemCore"],
            path: "Tests/SpinorOptMemTests"
        ),
    ]
)
