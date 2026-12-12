// Runs every kernel of tests/kernels on a real Metal GPU, through the Swift
// launchers CUDAM generates, and compares each result with a CPU reference
// written from the CUDA semantics. See .github/workflows/tests.yml.
//
//   gpu_tests <kernels.metallib>
import Foundation
import Metal

setvbuf(stdout, nil, _IONBF, 0)

guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
    print("error: no Metal device on this machine, nothing was tested")
    exit(2)
}
print("Metal device: \(device.name)")
let library = try device.makeLibrary(URL: URL(fileURLWithPath: CommandLine.arguments[1]))

var failures = 0
var checks = 0

func buffer<T>(_ values: [T]) -> MTLBuffer {
    device.makeBuffer(bytes: values, length: values.count * MemoryLayout<T>.stride,
                      options: .storageModeShared)!
}

func read<T>(_ buffer: MTLBuffer, as type: T.Type = T.self) -> [T] {
    let count = buffer.length / MemoryLayout<T>.stride
    return Array(UnsafeBufferPointer(start: buffer.contents().bindMemory(to: T.self, capacity: count),
                                     count: count))
}

func size(_ width: Int, _ height: Int = 1) -> MTLSize { MTLSize(width: width, height: height, depth: 1) }

func run(_ body: (MTLComputeCommandEncoder) -> Void) {
    let commands = queue.makeCommandBuffer()!
    let encoder = commands.makeComputeCommandEncoder()!
    body(encoder)
    encoder.endEncoding()
    commands.commit()
    commands.waitUntilCompleted()
    if commands.status != .completed {
        failures += 1
        print("  command buffer failed: \(String(describing: commands.error))")
    }
}

func report(_ name: String, _ count: Int, _ firstError: String?) {
    checks += 1
    if let firstError = firstError {
        failures += 1
        print("FAIL \(name): \(firstError)")
    } else {
        print("ok   \(name) (\(count) values)")
    }
}

func expect<T: Equatable>(_ name: String, _ got: [T], _ want: [T]) {
    var error: String? = got.count == want.count ? nil : "\(got.count) values instead of \(want.count)"
    if error == nil, let i = got.indices.first(where: { got[$0] != want[$0] }) {
        error = "[\(i)] is \(got[i]), expected \(want[i])"
    }
    report(name, got.count, error)
}

func expectClose(_ name: String, _ got: [Float], _ want: [Float], tolerance: Float) {
    var error: String? = got.count == want.count ? nil : "\(got.count) values instead of \(want.count)"
    // Written so that a NaN counts as a mismatch.
    if error == nil, let i = got.indices.first(where: { !(abs(got[$0] - want[$0]) <= tolerance) }) {
        error = "[\(i)] is \(got[i]), expected \(want[i])"
    }
    report(name, got.count, error)
}

// Output buffers start with this value, so a kernel that writes nothing fails
// and writes past `n` are noticed.
let untouched: Float = -777

// ---- vector_add.cu ----
do {
    let n = 1000, total = 1024
    let a = (0..<total).map { Float($0) }, b = (0..<total).map { Float($0 * 3 + 1) }
    let c = buffer([Float](repeating: untouched, count: total))
    let kernel = try VectorAddKernel(device: device, library: library)
    run { kernel.encode($0, grid: size(16), block: size(64), a: buffer(a), b: buffer(b), c: c, n: Int32(n)) }
    expect("vectorAdd", read(c), (0..<total).map { $0 < n ? a[$0] + b[$0] : untouched })
}

// ---- reduction.cu ----
do {
    let n = 1400, blocks = 3
    let input = (0..<n).map { Float($0 % 17) }
    func sums(_ chunk: Int) -> [Float] {
        (0..<blocks).map { block in
            (block * chunk..<(block + 1) * chunk).reduce(Float(0)) { $1 < n ? $0 + input[$1] : $0 }
        }
    }
    let dynamicOut = buffer([Float](repeating: untouched, count: blocks))
    let blockSum = try BlockSumKernel(device: device, library: library)
    run {
        blockSum.encode($0, grid: size(blocks), block: size(256), in: buffer(input), out: dynamicOut,
                        n: UInt32(n), sharedMemoryBytes: 256 * MemoryLayout<Float>.stride)
    }
    expect("blockSum (dynamic shared memory)", read(dynamicOut), sums(512))

    let staticOut = buffer([Float](repeating: untouched, count: blocks))
    let blockSumStatic = try BlockSumStaticKernel(device: device, library: library)
    run { blockSumStatic.encode($0, grid: size(blocks), block: size(256), in: buffer(input), out: staticOut, n: Int32(n)) }
    expect("blockSumStatic", read(staticOut), sums(256))
}

// ---- histogram.cu ----
do {
    let n = 50_000
    let data = (0..<n).map { UInt8(truncatingIfNeeded: ($0 &* 7919) >> 3) }
    var want = [UInt32](repeating: 0, count: 256)
    for value in data { want[Int(value)] += 1 }
    let hist = buffer([UInt32](repeating: 0, count: 256))
    let histogram = try HistogramKernel(device: device, library: library)
    run { histogram.encode($0, grid: size(8), block: size(256), data: buffer(data), hist: hist, n: Int32(n)) }
    expect("histogram", read(hist), want)

    let values = (0..<5000).map { Float(($0 * 37) % 101 - 50) }
    let count = buffer([Int32(0)])
    let countPositive = try CountPositiveKernel(device: device, library: library)
    run { countPositive.encode($0, grid: size(40), block: size(128), values: buffer(values), count: count, n: 5000) }
    expect("countPositive", read(count), [Int32(values.filter { $0 > 0 }.count)])

    // Which thread wins a slot is not defined; that exactly one does is.
    let slots = buffer([Int32](repeating: -1, count: 16))
    let owner = buffer([Int32](repeating: -2, count: 1000))
    let claimSlot = try ClaimSlotKernel(device: device, library: library)
    run { claimSlot.encode($0, grid: size(8), block: size(128), slots: slots, owner: owner, n: 1000) }
    let winners: [Int32] = read(slots)
    expect("claimSlot (winners)", winners.map { $0 % 16 }, (0..<16).map { Int32($0) })
    let wantOwner: [Int32] = (0..<1000).map { (i: Int) -> Int32 in
        let winner = winners[i % 16]
        return winner == Int32(i) ? -1 : winner
    }
    expect("claimSlot (previous values)", read(owner), wantOwner)
}

// ---- polynomial.cu ----
struct Params { var scale: Float; var degree: Int32 }
do {
    let n = 500
    let xs = (0..<n).map { 0.5 + Float($0) * 0.005 }
    let coeffs: [Float] = [0.001, 0.002, 0.0005, 0, 0, 0, 0, 0]
    let ys = buffer([Float](repeating: untouched, count: n))
    let kernel = try EvaluateKernel(device: device, library: library)
    run {
        kernel.encode($0, grid: size(8), block: size(64), xs: buffer(xs), ys: ys,
                      p: Params(scale: 2, degree: 2), n: Int32(n), coeffs: buffer(coeffs))
    }
    let want = xs.map { input -> Float in
        let x = input * 2
        let y = coeffs[0] + coeffs[1] * x + coeffs[2] * x * x
        return min(max(abs(y).squareRoot() + exp(-x) + 0.5, 0), 1)
    }
    precondition(want.contains { $0 < 0.9 }, "the inputs must not all hit the clamp")
    expectClose("evaluate (struct, __constant__)", read(ys), want, tolerance: 1e-4)
}

// ---- matmul.cu ----
do {
    let M = 37, N = 29, K = 45
    let A = (0..<M * K).map { Float($0 % 7 - 3) }, B = (0..<K * N).map { Float($0 % 5 - 2) }
    var want = [Float](repeating: 0, count: M * N)
    for i in 0..<M { for j in 0..<N { for k in 0..<K { want[i * N + j] += A[i * K + k] * B[k * N + j] } } }
    let C = buffer([Float](repeating: untouched, count: M * N))
    let matmul = try MatmulTiledKernel(device: device, library: library)
    run {
        matmul.encode($0, grid: size((N + 15) / 16, (M + 15) / 16), block: size(16, 16),
                      A: buffer(A), B: buffer(B), C: C, M: Int32(M), N: Int32(N), K: Int32(K))
    }
    expect("matmulTiled", read(C), want)

    let n = 100
    let points = buffer((0..<n).map { i -> SIMD4<Float> in
        let length = Float(i) + 0.5
        return SIMD4(length * 0.6, length * 0.8, 0, 9)
    })
    let flags = buffer([Int32](repeating: 99, count: n))
    let misc = try MiscKernel(device: device, library: library)
    run { misc.encode($0, grid: size(2), block: size(64), points: points, flags: flags, n: Int32(n)) }
    let wantFlags: [Int32] = (0..<n).map { (kind: Int) -> Int32 in
        if kind == 0 { return -1 }
        if kind <= 2 { return 1 }
        return Int32(kind.trailingZeroBitCount + 1)
    }
    expect("misc (switch, __ffs)", read(flags), wantFlags)
    let got: [SIMD4<Float>] = read(points)
    let gotFlat: [Float] = got.flatMap { (p: SIMD4<Float>) -> [Float] in [p.x, p.y, p.z, p.w] }
    let wantFlat: [Float] = (0..<n).flatMap { (i: Int) -> [Float] in [0.6, 0.8, 0, Float(i)] }
    expectClose("misc (float4)", gotFlat, wantFlat, tolerance: 1e-5)
}

// ---- warp.cu ----
do {
    let n = 128
    let warpSums = try WarpSumsKernel(device: device, library: library)
    let shiftLanes = try ShiftLanesKernel(device: device, library: library)
    let width = warpSums.pipeline.threadExecutionWidth
    if width != 32 {
        // CUDA code assumes 32-wide warps; other widths are a documented limitation.
        report("warp.cu", 0, "this GPU has \(width)-wide SIMD groups, the kernels need 32")
    } else {
        let input = (0..<n).map { Float($0 + 1) }
        let sums = buffer([Float](repeating: untouched, count: n / 32))
        run { warpSums.encode($0, grid: size(2), block: size(64), in: buffer(input), out: sums) }
        let wantSums: [Float] = (0..<n / 32).map { (warp: Int) -> Float in
            input[(warp * 32)..<(warp * 32 + 32)].reduce(0, +)
        }
        expect("warpSums", read(sums), wantSums)

        let negative = buffer([Float](repeating: -1, count: 64))
        let ballot = buffer([Float](repeating: untouched, count: 2))
        run { warpSums.encode($0, grid: size(1), block: size(64), in: negative, out: ballot) }
        expect("warpSums (empty ballot)", read(ballot), [-1, -32] as [Float])

        let lanes = (0..<n).map { Int32($0) }
        let down = buffer([Int32](repeating: -1, count: n)), up = buffer([Int32](repeating: -1, count: n))
        run { shiftLanes.encode($0, grid: size(2), block: size(64), in: buffer(lanes), down: down, up: up) }
        let wantDown: [Int32] = lanes.map { (i: Int32) -> Int32 in i % 32 < 29 ? i + 3 : i }
        let wantUp: [Int32] = lanes.map { (i: Int32) -> Int32 in i % 32 >= 5 ? i - 5 : i }
        expect("shiftLanes (down)", read(down), wantDown)
        expect("shiftLanes (up)", read(up), wantUp)
    }
}

// ---- name_clashes.cu ----
do {
    let n = 300
    let xs = (0..<n).map { Float($0) * 0.01 - 1 }
    let out = buffer([Float](repeating: untouched, count: n))
    let kernel = try ShadeKernel(device: device, library: library)
    run { kernel.encode($0, grid: size(5), block: size(64), xs: buffer(xs), out: out, n: Int32(n)) }
    let want: [Float] = xs.map { (x: Float) -> Float in
        let lit: Float = min(max(x, 0), 1) * 10
        let fade: Float = min(exp(-x), 1)
        return lit + fade
    }
    expectClose("shade (names clashing with metal::)", read(out), want, tolerance: 1e-4)
}

print("\(checks - failures)/\(checks) checks passed")
exit(failures == 0 ? 0 : 1)
