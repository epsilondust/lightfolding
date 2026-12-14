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
    let executable: MPSGraphExecutable
    /// The 9-channel input as [channel][x][y][z], and each level's features as [x][y][z][16].
    let inputBuffer: MTLBuffer
    let outputs: [MTLBuffer]
    let pack: MTLComputePipelineState

    init(device: MTLDevice, weights w: Weights, n: Int) throws {
        self.n = n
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
                paddingStyle: .explicit, dataLayout: .NDHWC, weightsLayout: .DHWIO)!
            func constant(_ key: String, _ s: [Int]) -> MPSGraphTensor {
                let o = w.offsets[key]!, count = s.reduce(1, *)
                let data = w.floats[o..<o + count].withUnsafeBytes { Data($0) }
                return graph.constant(data, shape: s as [NSNumber], dataType: .float32)
            }
            // PyTorch's [out, in, kx, ky, kz] becomes [kx, ky, kz, in, out] for channels-last.
            let wt = graph.transpose(constant(name + ".weight", shape), permutation: [2, 3, 4, 1, 0], name: nil)
            let y = graph.convolution3D(x, weights: wt, descriptor: d, name: nil)
            return graph.addition(y, constant(name + ".bias", [1, 1, 1, 1, shape[0]]), name: nil)
        }
        let relu = { (x: MPSGraphTensor) in graph.reLU(with: x, name: nil) }
        // Level 0 runs as many of the shared residual blocks as the checkpoint's level0 says.
        let blocks0 = ["full": 2, "one": 1, "none": 0][w.level0]!
        // The net runs channels-last, [1, x, y, z, channel], which suits the GPU's convolutions better.
        var h = relu(conv(graph.transpose(input, permutation: [0, 2, 3, 4, 1], name: nil), "stem"))
        var out: [MPSGraphTensor] = []
        for level in 0..<4 {
            if level > 0 { h = relu(conv(h, "down", stride: 2)) }
            for b in 0..<(level == 0 ? blocks0 : 2) {
                h = graph.addition(h, conv(relu(conv(h, "convs.\(2 * b)")), "convs.\(2 * b + 1)"), name: nil)
            }
            out.append(conv(h, "head"))
        }
        heads = out
        // Compiled once for this room size. Its input and outputs live in buffers the app owns, so a scene change
        // copies nothing through the CPU and converts no layouts.
        executable = graph.compile(with: MPSGraphDevice(mtlDevice: device),
                                   feeds: [input: MPSGraphShapedType(shape: [1, 9, n, n, n] as [NSNumber], dataType: .float32)],
                                   targetTensors: heads, targetOperations: nil, compilationDescriptor: nil)
        inputBuffer = device.makeBuffer(length: 9 * n * n * n * 4, options: .storageModePrivate)!
        outputs = (0..<4).map { level in
            let size = n >> level
            return device.makeBuffer(length: 16 * size * size * size * 4, options: .storageModePrivate)!
        }
        let lib = try device.makeLibrary(source: packSource, options: nil)
        pack = try device.makeComputePipelineState(function: lib.makeFunction(name: "pack")!)
    }

    /// Encodes the conv net on inputBuffer, which the stamp kernel fills, then packs each level's 16 channels into
    /// its 4 RGBA textures, which the fragment shader samples trilinearly.
    func encode(to cb: MPSCommandBuffer, into textures: [MTLTexture]) {
        let shape = { (c: Int, s: Int) in [1, c, s, s, s] as [NSNumber] }
        let results = outputs.enumerated().map { level, buf in
            MPSGraphTensorData(buf, shape: [1, n >> level, n >> level, n >> level, 16] as [NSNumber], dataType: .float32)
        }
        _ = executable.encode(to: cb, inputs: [MPSGraphTensorData(inputBuffer, shape: shape(9, n), dataType: .float32)],
                              results: results, executionDescriptor: nil)
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pack)
        for (level, out) in outputs.enumerated() {
            let size = n >> level
            enc.setBuffer(out, offset: 0, index: 0)
            var s = UInt32(size)
            enc.setBytes(&s, length: 4, index: 1)
            enc.setTextures(Array(textures[4 * level..<4 * level + 4]), range: 0..<4)
            enc.dispatchThreads(MTLSize(width: size, height: size, depth: size), threadsPerThreadgroup: MTLSize(width: 4, height: 4, depth: 4))
        }
        enc.endEncoding()
    }
}

private let packSource = """
#include <metal_stdlib>
using namespace metal;
// f is one level's features as [x][y][z][16]. Texture t holds features 4t to 4t + 3 at (x, y, z).
kernel void pack(device const float* f [[buffer(0)]], constant uint& n [[buffer(1)]],
                 array<texture3d<float, access::write>, 4> t [[texture(0)]], uint3 g [[thread_position_in_grid]]) {
    if (any(g >= n)) return;
    device const float4* v = (device const float4*)(f + ((g.x * n + g.y) * n + g.z) * 16);
    for (uint i = 0; i < 4; i++) t[i].write(v[i], g);
}
"""
