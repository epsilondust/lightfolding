import AppKit
import ImageIO
import MetalKit
import UniformTypeIdentifiers

/// The Metal view, with the camera controls: drag to orbit, shift-drag or right-drag to pan, scroll to zoom.
/// Clicking a light or a blocker selects it, and dragging it moves it across the floor plan.
final class RoomView: MTKView {
    var renderer: Renderer!
    /// While a box is dragged: the height of the plane it slides on, where on that plane the drag started, and
    /// where the box's low corner was then, offset included.
    private var grab: (y: Float, start: SIMD3<Float>, lo: SIMD3<Float>)?

    override var acceptsFirstResponder: Bool { true }

    func ray(_ e: NSEvent) -> (SIMD3<Float>, SIMD3<Float>) {
        let p = convert(e.locationInWindow, from: nil)
        let uv = SIMD2<Float>(Float(p.x / bounds.width) * 2 - 1, Float(p.y / bounds.height) * 2 - 1)
        return renderer.ray(uv, aspect: Float(bounds.width / bounds.height))
    }

    override func mouseDown(with e: NSEvent) {
        grab = nil
        let (o, d) = ray(e)
        guard !e.modifierFlags.contains(.shift), let (i, t) = renderer.pick(o, d) else {
            renderer.selected = nil
            return
        }
        renderer.selected = i
        let p = o + t * d
        grab = (p.y, p, SIMD3<Float>(renderer.scene.boxes[i].lo) + (renderer.offsets[i] ?? .zero))
    }

    override func mouseDragged(with e: NSEvent) {
        if let g = grab, let i = renderer.selected {
            // Slide the box on the horizontal plane through the point that was grabbed, without snapping.
            let (o, d) = ray(e)
            guard abs(d.y) > 1e-4 else { return }
            let p = o + (g.y - o.y) / d.y * d
            renderer.move(i, to: g.lo + SIMD3<Float>(p.x - g.start.x, 0, p.z - g.start.z))
        } else if e.modifierFlags.contains(.shift) { pan(e) } else { orbit(e) }
    }

    override func rightMouseDragged(with e: NSEvent) { pan(e) }

    override func keyDown(with e: NSEvent) {
        switch e.charactersIgnoringModifiers {
        case "=", "+": renderer.exposure *= 1.25
        case "-": renderer.exposure /= 1.25
        case "c": renderer.contact.toggle()
        case "d": renderer.denoise.toggle()
        case "t": renderer.accumulate.toggle()
        case "s": renderer.sunOn.toggle(); renderer.sceneChanged()
        // Direct light (l) and indirect light (i) on and off. The history starts over so the change shows at once.
        case "l": renderer.showDirect.toggle(); renderer.historyValid = false
        case "i": renderer.showIndirect.toggle(); renderer.historyValid = false
        default: super.keyDown(with: e)
        }
    }

    override func scrollWheel(with e: NSEvent) {
        renderer.camera.distance = max(2, renderer.camera.distance * exp(-Float(e.scrollingDeltaY) * 0.01))
    }

    func orbit(_ e: NSEvent) {
        renderer.camera.yaw += Float(e.deltaX) * 0.01
        renderer.camera.pitch = min(1.5, max(-1.5, renderer.camera.pitch + Float(e.deltaY) * 0.01))
    }

    func pan(_ e: NSEvent) {
        let (_, r, u) = renderer.camera.basis
        let k = renderer.camera.distance * 0.002
        renderer.camera.target += (-Float(e.deltaX) * r + Float(e.deltaY) * u) * k
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    var window: NSWindow!
    var label: NSTextField!
    var renderer: Renderer!
    let n: Int

    init(n: Int) { self.n = n }

    func applicationDidFinishLaunching(_ note: Notification) {
        let device = MTLCreateSystemDefaultDevice()!
        let view = RoomView(frame: NSRect(x: 0, y: 0, width: 960, height: 720), device: device)
        renderer = try! makeRenderer(device)
        view.renderer = renderer
        view.delegate = renderer
        view.colorPixelFormat = .bgra8Unorm
        view.preferredFramesPerSecond = 120
        window = NSWindow(contentRect: view.frame, styleMask: [.titled, .closable, .resizable, .miniaturizable],
                          backing: .buffered, defer: false)
        window.title = "Lightfolding demo, \(n)^3"
        window.contentView = view
        label = NSTextField(labelWithString: "")
        label.font = .monospacedSystemFont(ofSize: 12, weight: .regular)
        label.textColor = .white
        label.frame = NSRect(x: 10, y: view.frame.height - 30, width: 760, height: 20)
        label.autoresizingMask = [.minYMargin]
        view.addSubview(label)
        window.center()
        window.makeKeyAndOrderFront(nil)
        window.makeFirstResponder(view)
        NSApp.activate(ignoringOtherApps: true)
        Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { [weak self] _ in
            guard let self else { return }
            let r = self.renderer!
            self.label.stringValue = String(format: "%d^3   frame %.2f ms   decoder pass %.2f ms (GPU)   scene change %.2f ms   exposure %.2f (- =)   contact %@ (c)   denoise %@ (d)   history %@ (t)   sun %@ (s)",
                                            r.scene.n, r.frameMs, r.gpuMs, r.encoderMs, r.exposure, r.contact ? "on" : "off", r.denoise ? "on" : "off",
                                            r.accumulate ? "on" : "off", r.sunOn ? "on" : "off")
        }
        // The title shows the GPU frame time over the last half second, the frame rate the GPU alone would allow,
        // and the frames actually shown, which vsync caps at the display's rate. The timer runs in the common modes
        // so that it keeps firing while AppKit tracks a mouse drag, which is the number that matters most.
        let title = window.title
        RunLoop.main.add(Timer(timeInterval: 0.5, repeats: true) { [weak self] _ in
            guard let self, let s = self.renderer?.takeFrameStats() else { return }
            let r = self.renderer!
            let off = [r.showDirect ? nil : "direct off", r.showIndirect ? nil : "indirect off"].compactMap { $0 }
            self.window.title = (s.gpuMs > 0
                ? String(format: "%@ — GPU %.1f ms (%.0f fps), display %.0f fps", title, s.gpuMs, 1000 / s.gpuMs, s.fps)
                : title) + off.map { ", " + $0 }.joined()
        }, forMode: .common)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ app: NSApplication) -> Bool { true }
}

func savePNG(_ rgba: [UInt8], width: Int, height: Int, to path: String) {
    let provider = CGDataProvider(data: Data(rgba) as CFData)!
    let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
                        space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                        provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)!
    let dest = CGImageDestinationCreateWithURL(URL(fileURLWithPath: path) as CFURL, UTType.png.identifier as CFString, 1, nil)!
    CGImageDestinationAddImage(dest, image, nil)
    CGImageDestinationFinalize(dest)
}

// Usage: Demo [--n 32|64 | --room prefix] [--weights prefix] [--features prefix] then optionally, to render offscreen and exit:
// --snapshot out.png, --dump-scene scene.bin, --dump-hits hits.bin, --dump-E E.bin, --dump-glow glow.bin.
// --size W,H and --camera ex,ey,ez,fov set those pictures' size and view.
let args = CommandLine.arguments
func arg(_ name: String) -> String? { args.firstIndex(of: name).map { args[$0 + 1] } }
// --room loads a room from demo/living_room.py, at its own size, in place of the starter room.
let room = try arg("--room").map { try Scene.load(prefix: $0) }
let n = room?.n ?? arg("--n").map { Int($0)! } ?? 32

func makeRenderer(_ device: MTLDevice) throws -> Renderer {
    let r = try Renderer(device: device, scene: room ?? .starter(n: n))
    if let w = arg("--weights") { r.weights = try Weights(device: device, prefix: w) }
    if let f = arg("--features") { try r.loadFeatures(prefix: f) }
    if let x = arg("--exposure") { r.exposure = Float(x)! }
    // --camera ex,ey,ez,fov: a fixed eye in voxels, looking along +z, with fov degrees across the frame's height.
    // It is reference.camera_hits' view, pixel centers and all, so a square picture lines up with the teacher's.
    if let c = arg("--camera")?.split(separator: ",").map({ Float($0)! }) {
        r.camera.pinhole = SIMD3(c[0], c[1], c[2])
        r.camera.fovY = c[3] * .pi / 180
    }
    // Rays per pixel for a far-field model: near-field rays (a square, as the teacher's) and shadow rays.
    if let x = arg("--rays") { r.rays = Int(x)! }
    // An indirect model's direct light covers every light, panels and windows too. 2 shadow rays per pixel came out
    // as clean as 4 after the history and the denoiser (notes/indirect-only.md), so it keeps the default 2.
    if let x = arg("--direct-rays") { r.directRays = Int(x)! }
    // The contact trial, and the fine grid its rays use (demo/export.py fine). The c key toggles it.
    if args.contains("--contact") { r.contact = true }
    if args.contains("--no-denoise") { r.denoise = false }
    // The traced parts' history, and how many frames --snapshot draws first: 1 shows a frame just after a drag.
    if args.contains("--no-accumulate") { r.accumulate = false }
    if let x = arg("--frames") { r.snapshotFrames = Int(x)! }
    if let x = arg("--denoise-passes") { r.denoisePasses = max(Int(x)!, 2) }
    // The sun through the windows: azimuth and elevation in degrees, and power. See Renderer.sunAngles.
    if let x = arg("--sun") {
        let v = x.split(separator: ",").map { Float($0)! }
        (r.sunAngles, r.sunPower) = (SIMD2(v[0], v[1]), v[2])
    }
    if args.contains("--no-sun") { r.sunOn = false }
    if args.contains("--no-direct") { r.showDirect = false }
    if args.contains("--no-indirect") { r.showIndirect = false }
    if let x = arg("--sun-size") { r.sunSize = Float(x)! }
    if let x = arg("--bounce-gain") { r.bounceGain = Float(x)! }
    if let f = arg("--fine") { try r.loadFine(path: f) }
    r.upload()  // again, now that the weights are in: this runs the encoder
    return r
}

func write(_ floats: [Float], _ path: String) {
    floats.withUnsafeBytes { try! Data($0).write(to: URL(fileURLWithPath: path)) }
    print("saved \(path)")
}

/// Median GPU and wall times over reps runs, in milliseconds, after one warm-up run.
func bench(_ reps: Int = 20, _ f: () -> Double) -> (gpu: Double, wall: Double) {
    _ = f()
    var gpu: [Double] = [], wall: [Double] = []
    for _ in 0..<reps {
        let t = CACurrentMediaTime()
        gpu.append(f())
        wall.append((CACurrentMediaTime() - t) * 1e3)
    }
    return (gpu.sorted()[reps / 2], wall.sorted()[reps / 2])
}

let offscreen = ["--snapshot", "--dump-scene", "--dump-hits", "--dump-E", "--dump-normals", "--dump-near", "--dump-direct", "--dump-glow", "--bench", "--drag"].contains { args.contains($0) }
if offscreen {
    let r = try makeRenderer(MTLCreateSystemDefaultDevice()!)
    if let m = arg("--move") {
        // --move i,dx,dz moves box i across the floor plan, as a drag does, for checking edits offscreen. The
        // move may be in parts of a voxel, as a drag's is.
        let v = m.split(separator: ",").map { Float($0)! }
        let i = Int(v[0]), by = SIMD3<Float>(v[1], 0, v[2]), whole = SIMD3<Int32>(by.rounded(.toNearestOrAwayFromZero))
        r.scene.boxes[i].lo &+= whole
        r.scene.boxes[i].hi &+= whole
        r.offsets[i] = by - SIMD3<Float>(whole)
        r.selected = i
        r.upload()
    }
    if let m = arg("--drag") {
        // --drag i,dx,dz,frames slides box i by (dx, dz) voxels over that many frames, as a mouse drag does at 120
        // frames a second, scene changes included. It saves --drag-out's frames at a quarter, half and the end of
        // the drag, then a frame after the history has filled again.
        let v = m.split(separator: ",").map { Float($0)! }
        let i = Int(v[0]), frames = Int(v[3]), out = arg("--drag-out") ?? "drag"
        let start = SIMD3<Float>(r.scene.boxes[i].lo) + (r.offsets[i] ?? .zero)
        r.selected = i
        for _ in 0..<32 { _ = r.offscreen(.bgra8Unorm, width: 960, height: 720, mode: 0) }
        for f in 1...frames {
            r.move(i, to: start + SIMD3<Float>(v[1], 0, v[2]) * Float(f) / Float(frames))
            RunLoop.main.run(until: Date(timeIntervalSinceNow: 1.0 / 120))
            if [frames / 4, frames / 2, frames].contains(f) {
                savePNG(r.snapshot(width: 960, height: 720, frames: 1), width: 960, height: 720, to: "\(out)_\(f).png")
            } else { _ = r.offscreen(.bgra8Unorm, width: 960, height: 720, mode: 0) }
        }
        while r.busy { RunLoop.main.run(until: Date(timeIntervalSinceNow: 0.001)) }
        savePNG(r.snapshot(width: 960, height: 720), width: 960, height: 720, to: "\(out)_settled.png")
        print("saved \(out)_*.png")
    }
    if args.contains("--bench") {
        // A scene change is timed from the request to its finished GPU work: the stamp, the conv net and the packing.
        let enc = bench { r.upload(); return r.encoderMs }
        print(String(format: "%d^3: scene change %.2f ms", n, enc.gpu))
        for (w, h) in [(960, 720), (1920, 1080)] {
            // The idle frame: a still scene whose traced parts have a full history, as most frames are.
            for _ in 0..<64 { _ = r.offscreen(.bgra8Unorm, width: w, height: h, mode: 0) }
            let d = bench {
                let t = r.offscreen(.bgra8Unorm, width: w, height: h, mode: 0)
                _ = t
                return r.lastGpuMs
            }
            print(String(format: "%d^3: frame at %dx%d, %.2f ms GPU, %.2f ms wall", n, w, h, d.gpu, d.wall))
        }
        // A frame drawn while a scene change is still running, as during a drag: it should not wait for the encoder.
        var during: [Double] = []
        for _ in 0..<20 {
            r.sceneChanged()
            let t = CACurrentMediaTime()
            _ = r.offscreen(.bgra8Unorm, width: 1920, height: 1080, mode: 0)
            during.append((CACurrentMediaTime() - t) * 1e3)
            while r.busy { RunLoop.main.run(until: Date(timeIntervalSinceNow: 0.001)) }
        }
        print(String(format: "%d^3: frame at 1920x1080 during a scene change, %.2f ms wall", n, during.sorted()[10]))
        // A frame of a smooth drag: a box moves a tenth of a voxel each frame, without a scene change. The fine
        // grid restamps and the history starts over, as on most frames of a drag.
        // It runs last, since it leaves the history empty.
        if !r.scene.boxes.isEmpty {
            let d = bench {
                r.offsets[0, default: .zero].x += 0.1
                _ = r.offscreen(.bgra8Unorm, width: 1920, height: 1080, mode: 0)
                return r.lastGpuMs
            }
            r.offsets[0] = nil
            print(String(format: "%d^3: frame at 1920x1080 during a smooth drag, %.2f ms GPU, %.2f ms wall", n, d.gpu, d.wall))
        }
    }
    if let p = arg("--dump-scene") {
        let (e, a) = r.scene.voxelize()
        write((e + a).flatMap { [$0.x, $0.y, $0.z, $0.w] }, p)
        print("model scale \(r.modelScale(r.scale)), for export.py check --scale")
    }
    // The glow of the directly lit voxels (sunBounce's output), for an indirect model's check: RGBA, x fastest.
    if let p = arg("--dump-glow"), let g = r.sunEmission { write(r.readGrid(g), p) }
    // The offscreen pictures' size, 960 by 720 unless --size W,H says otherwise.
    let size = arg("--size").map { $0.split(separator: ",").map { Int($0)! } } ?? [960, 720]
    let (W, H) = (size[0], size[1])
    // The per-pixel dumps come after --frames frames, as --snapshot does, so the traced parts' history has settled.
    // Each dump then draws one more frame of its own.
    if ["--dump-hits", "--dump-E", "--dump-normals", "--dump-near", "--dump-direct"].contains(where: args.contains) {
        for _ in 1..<max(r.snapshotFrames, 1) { _ = r.offscreen(.bgra8Unorm, width: W, height: H, mode: 0) }
    }
    if let p = arg("--dump-hits") { write(r.dump(mode: 1, width: W, height: H), p) }
    if let p = arg("--dump-E") { write(r.dump(mode: 2, width: W, height: H), p) }
    if let p = arg("--dump-normals") { write(r.dump(mode: 3, width: W, height: H), p) }  // meshes only
    // A far-field model's traced parts: the near-field hits' emission and the share of rays out, then the small lights.
    if let p = arg("--dump-near") { write(r.dump(mode: 4, width: W, height: H), p) }
    if let p = arg("--dump-direct") { write(r.dump(mode: 5, width: W, height: H), p) }
    if let p = arg("--snapshot") {
        savePNG(r.snapshot(width: W, height: H), width: W, height: H, to: p)
        print("saved \(p)")
    }
} else {
    let app = NSApplication.shared
    let delegate = AppDelegate(n: n)
    app.delegate = delegate
    app.setActivationPolicy(.regular)
    app.run()
}
