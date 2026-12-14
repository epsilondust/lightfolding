// swift-tools-version:6.0
import PackageDescription

let package = Package(
    name: "Demo",
    platforms: [.macOS(.v14)],
    targets: [
        // Swift 5 mode: the renderer hands timings from Metal's completion handlers to the main thread by hand.
        .executableTarget(name: "Demo", path: "Sources/Demo", swiftSettings: [.swiftLanguageMode(.v5)]),
    ]
)
