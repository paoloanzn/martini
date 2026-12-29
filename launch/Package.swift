// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "MartiniLauncher",
    platforms: [.macOS(.v15)],
    targets: [
        // The CLI links the native engine and translator through the root CMake project.
        .executableTarget(name: "MartiniLauncher", exclude: ["command_line.mm"]),
        .testTarget(name: "MartiniLauncherTests", dependencies: ["MartiniLauncher"]),
    ]
)
