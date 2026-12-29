// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "MartiniFrameGraph",
    platforms: [.macOS(.v15)],
    targets: [
        .executableTarget(name: "MartiniFrameGraph"),
        .testTarget(name: "MartiniFrameGraphTests", dependencies: ["MartiniFrameGraph"]),
    ]
)
