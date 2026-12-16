import Metal
import Foundation
let a = CommandLine.arguments
let src = try! String(contentsOfFile: a[1]) + """

kernel void voigt_test(device const float* d [[buffer(0)]], device const float* s [[buffer(1)]],
  device const float* g [[buffer(2)]], device float4* o [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  float dc, ds, dg; float v = voigt(d[i], s[i], g[i], dc, ds, dg); o[i] = float4(v, dc, ds, dg);
}
"""
let dev = MTLCreateSystemDefaultDevice()!
let opt = MTLCompileOptions(); opt.mathMode = .safe
let lib = try! dev.makeLibrary(source: src, options: opt)
let pso = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "voigt_test")!)
let inp = try! Data(contentsOf: URL(fileURLWithPath: a[2]))
let n = inp.count / 12
let bin = inp.withUnsafeBytes { dev.makeBuffer(bytes: $0.baseAddress!, length: inp.count, options: .storageModeShared)! }
let bout = dev.makeBuffer(length: n * 16, options: .storageModeShared)!
let q = dev.makeCommandQueue()!; let cb = q.makeCommandBuffer()!; let e = cb.makeComputeCommandEncoder()!
e.setComputePipelineState(pso)
e.setBuffer(bin, offset: 0, index: 0); e.setBuffer(bin, offset: n*4, index: 1); e.setBuffer(bin, offset: n*8, index: 2)
e.setBuffer(bout, offset: 0, index: 3)
e.dispatchThreads(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
if let err = cb.error { print(err); exit(1) }
FileHandle.standardError.write("gpu_ms \((cb.gpuEndTime - cb.gpuStartTime)*1000) n \(n)\n".data(using: .utf8)!)
try! Data(bytes: bout.contents(), count: n*16).write(to: URL(fileURLWithPath: a[3]))
