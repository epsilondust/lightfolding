import Metal
import MetalPerformanceShadersGraph

/// The conv net of train_decoder.Decoder.encode as an MPSGraph, built once per room size.
/// Its input is the 9-channel grid (emission / scale, sigma / SOLID, albedo) as [1, 9, x, y, z], which is
/// PyTorch's layout after encode's permute. PyTorch's weights are [out, in, kx, ky, kz], MPSGraph's OIDHW.
final class Encoder {
    let graph: MPSGraph
    let input: MPSGraphTensor
    let heads: [MPSGraphTensor]
    let n: Int
    let queue: MTLCommandQueue
    let pack: MTLComputePipelineState

    init(device: MTLDevice, queue: MTLCommandQueue, weights w: Weights, n: Int) throws {
        self.n = n
        self.queue = queue
        let graph = MPSGraph()
        self.graph = graph
        input = graph.placeholder(shape: [1, 9, n, n, n] as [NSNumber], dataType: .float32, name: nil)
        func conv(_ x: MPSGraphTensor, _ name: String, stride: Int = 1) -> MPSGraphTensor {
            let shape = w.shapes[name + ".weight"]!
            let k = shape[2]
            let pad = stride == 1 ? k / 2 : 0
            let d = MPSGraphConvolution3DOpDescriptor(
                strideInX: stride, strideInY: stride, strideInZ: stride,
                dilationRateInX: 1, dilationRateInY: 1, dilationRateInZ: 1, groups: 1,
                paddingLeft: pad, paddingRight: pad, paddingTop: pad, paddingBottom: pad, paddingFront: pad, paddingBack: pad,
                paddingStyle: .explicit, dataLayout: .NCDHW, weightsLayout: .OIDHW)!
            func constant(_ key: String, _ s: [Int]) -> MPSGraphTensor {
                let o = w.offsets[key]!, count = s.reduce(1, *)
                let data = w.floats[o..<o + count].withUnsafeBytes { Data($0) }
                return graph.constant(data, shape: s as [NSNumber], dataType: .float32)
            }
            let y = graph.convolution3D(x, weights: constant(name + ".weight", shape), descriptor: d, name: nil)
            return graph.addition(y, constant(name + ".bias", [1, shape[0], 1, 1, 1]), name: nil)
        }
        let relu = { (x: MPSGraphTensor) in graph.reLU(with: x, name: nil) }
        // Level 0 runs as many of the shared residual blocks as the checkpoint's level0 says.
        let blocks0 = ["full": 2, "one": 1, "none": 0][w.level0]!
        var h = relu(conv(input, "stem"))
        var out: [MPSGraphTensor] = []
        for level in 0..<4 {
            if level > 0 { h = relu(conv(h, "down", stride: 2)) }
            for b in 0..<(level == 0 ? blocks0 : 2) {
                h = graph.addition(h, conv(relu(conv(h, "convs.\(2 * b)")), "convs.\(2 * b + 1)"), name: nil)
            }
            out.append(conv(h, "head"))
        }
        heads = out
        let lib = try device.makeLibrary(source: packSource, options: nil)
        pack = try device.makeComputePipelineState(function: lib.makeFunction(name: "pack")!)
    }

    /// Runs the conv net on the scene's grids and writes its feature volumes into the renderer's 16 textures.
    /// Returns the GPU time in milliseconds.
    func run(emission: [SIMD4<Float>], albedo: [SIMD4<Float>], scale: Float, into textures: [MTLTexture]) -> Double {
        let device = queue.device
        let count = n * n * n
        // The app's grids run x fastest. The graph wants [channel][x][y][z], with z fastest.
        var x = [Float](repeating: 0, count: 9 * count)
        for zz in 0..<n { for yy in 0..<n { for xx in 0..<n {
            let i = (zz * n + yy) * n + xx, j = (xx * n + yy) * n + zz
            let e = emission[i], a = albedo[i]
            x[j] = e.x / scale; x[count + j] = e.y / scale; x[2 * count + j] = e.z / scale
            x[3 * count + j] = a.w; x[4 * count + j] = a.w; x[5 * count + j] = a.w  // sigma / SOLID: 1 for solid
            x[6 * count + j] = a.x; x[7 * count + j] = a.y; x[8 * count + j] = a.z
        } } }
        let buf = device.makeBuffer(bytes: x, length: x.count * 4)!
        let feed = MPSGraphTensorData(buf, shape: [1, 9, n, n, n] as [NSNumber], dataType: .float32)
        let cb = MPSCommandBuffer(from: queue)
        let results = graph.encode(to: cb, feeds: [input: feed], targetTensors: heads, targetOperations: nil, executionDescriptor: nil)
        // Copy each level's features out of the graph first: the copies encode their own work on the buffer.
        let outs = heads.enumerated().map { level, head in
            let size = n >> level
            let out = device.makeBuffer(length: 16 * size * size * size * 4)!
            results[head]!.mpsndarray().exportData(with: cb, to: out, destinationDataType: .float32, offset: 0, rowStrides: nil)
            return out
        }
        // Then pack each level's 16 channels into its 4 RGBA textures, which the fragment shader samples trilinearly.
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pack)
        for (level, out) in outs.enumerated() {
            let size = n >> level
            enc.setBuffer(out, offset: 0, index: 0)
            var s = UInt32(size)
            enc.setBytes(&s, length: 4, index: 1)
            enc.setTextures(Array(textures[4 * level..<4 * level + 4]), range: 0..<4)
            enc.dispatchThreads(MTLSize(width: size, height: size, depth: size), threadsPerThreadgroup: MTLSize(width: 4, height: 4, depth: 4))
        }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        return (cb.gpuEndTime - cb.gpuStartTime) * 1e3
    }
}

private let packSource = """
#include <metal_stdlib>
using namespace metal;
// f is one level's features as [16][x][y][z]. Texture t holds features 4t to 4t + 3 at (x, y, z).
kernel void pack(device const float* f [[buffer(0)]], constant uint& n [[buffer(1)]],
                 array<texture3d<float, access::write>, 4> t [[texture(0)]], uint3 g [[thread_position_in_grid]]) {
    if (any(g >= n)) return;
    uint v = (g.x * n + g.y) * n + g.z, m = n * n * n;
    for (uint i = 0; i < 4; i++)
        t[i].write(float4(f[(4 * i) * m + v], f[(4 * i + 1) * m + v], f[(4 * i + 2) * m + v], f[(4 * i + 3) * m + v]), g);
}
"""
