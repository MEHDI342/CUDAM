# CUDAM — CUDA to Metal

![CUDAM Logo](assets/cudam_logo.png)

Apple silicon GPUs are great, but they don't run CUDA. CUDAM translates
**CUDA kernels into Metal Shading Language (MSL)** and writes the **Swift code
that launches them**, so porting a CUDA project to a Mac doesn't start with
rewriting every kernel by hand.

> **Status: 0.5, early but working.** Kernels like vector addition,
> reductions, histograms, warp shuffles and tiled matrix multiplication
> translate end to end. Host code (`main`, `cudaMalloc`, ...) and cuDNN are not
> translated yet. When CUDAM meets something it can't translate faithfully,
> it stops with the line number instead of guessing.

## Install

CUDAM is not on PyPI yet. From a clone:

```bash
pip install -e .            # installs the `cudam` command and libclang
pip install -e ".[test]"    # + pytest
```

It uses libclang (installed from PyPI with the package) to parse CUDA, so you
need **neither the CUDA toolkit nor an NVIDIA GPU** to translate. Running the
result needs a Mac with Apple silicon.

## Usage

```bash
cudam translate examples/vector_add/vector_add.cu -o metal_output/
cudam translate my_project/kernels/ -o metal_output/      # every .cu in a folder
```

For each `.cu` file you get:

- `name.metal`: the kernels and the `__device__` functions they use;
- `name.swift`: one class per kernel whose `encode(...)` method is the
  equivalent of `kernel<<<grid, block, sharedBytes>>>(args...)`.

Options: `--metal-version 3.2` (default `3.0`), `--no-swift`.

From Python:

```python
import cudam

result = cudam.translate_file("vector_add.cu")
print(result.metal_source)
for kernel in result.kernels:
    print(kernel.name, [(b.index, b.name, b.kind) for b in kernel.bindings])
print(result.warnings)
```

### Example

```cuda
__global__ void vectorAdd(const float *a, const float *b, float *c, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}
```

becomes

```metal
kernel void vectorAdd(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant int& n [[buffer(3)]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 blockDim [[threads_per_threadgroup]])
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}
```

and the Swift side launches it with
`kernel.encode(encoder, grid: ..., block: ..., a: bufA, b: bufB, c: bufC, n: Int32(n))`.

## What gets translated

| CUDA | Metal |
|---|---|
| `__global__` kernel | `kernel void`, pointer args → `device T* [[buffer(i)]]`, values → `constant T& [[buffer(i)]]` |
| `threadIdx`, `blockIdx`, `blockDim`, `gridDim`, `warpSize` | kernel attributes with the same names (`[[thread_position_in_threadgroup]]`, `[[threadgroups_per_grid]]`, `[[threads_per_simdgroup]]`, ...) |
| `__device__` functions | `inline` functions; built-ins and `__constant__` data they read are passed as extra parameters |
| `__shared__ T x[N]` | `threadgroup T x[N]` at kernel scope |
| `extern __shared__ T x[]` | `threadgroup T* x [[threadgroup(0)]]` (size set by the Swift launcher) |
| `__constant__` with initializer | program-scope `constant` |
| `__constant__` without initializer | `constant T* [[buffer(i)]]` (bind the data you gave `cudaMemcpyToSymbol`) |
| `__syncthreads()` | `threadgroup_barrier(mem_device \| mem_threadgroup)` |
| `__syncwarp()`, `__shfl*_sync`, `__ballot_sync`, `__all_sync`, `__any_sync` | `simdgroup_barrier`, `simd_shuffle*`, `simd_ballot`, `simd_all`, `simd_any` |
| `atomicAdd/Sub/Exch/Min/Max/And/Or/Xor` | `atomic_*_explicit` on `atomic_int` / `atomic_uint` / `atomic_float`; plain reads/writes of that memory become `atomic_load/store` |
| `atomicCAS` | strong CAS helper built on `atomic_compare_exchange_weak_explicit` |
| `sinf`, `sqrtf`, `fminf`, ... / `__sinf`, `__expf`, ... | `sin`, `sqrt`, `fmin`, ... / `fast::sin`, `fast::exp`, ... |
| `float4`, `make_float4`, `uint3`, ... | `float4`, `float4(...)`, `uint3`, ... |
| `__popc`, `__clz`, `__ffs`, `__brev`, `__ldg` | `popcount`, `clz`, 1-based `ctz` helper, `reverse_bits`, plain load |
| `__threadfence[_block]` | `atomic_thread_fence` (needs `--metal-version 3.2`) |

## Limitations

- **Host code is not translated.** Use the generated Swift launchers and port
  the allocation and copies yourself (`MTLBuffer` with `.storageModeShared`
  plays the role of `cudaMallocManaged`).
- **No double precision** on Apple GPUs: `double` becomes `float` (with a warning).
- **3-component vectors** (`float3`, ...) are 16 bytes in Metal and 12 in CUDA;
  CUDAM warns when buffer layouts differ.
- Not supported yet (CUDAM stops and says so): templates, cuDNN / cuBLAS,
  overloaded functions, textures, dynamic parallelism, `atomicInc/Dec`, `cbrtf`, `erff` and other
  math functions Metal lacks, `__device__` global variables, function pointers.
- Warp code assumes 32 threads per warp: check that your GPU's
  `threadExecutionWidth` is 32.
- `printf` is removed (with a warning) and `assert` is compiled out, as in a
  release CUDA build.

## Development

```bash
pip install -e ".[test]"
pytest
```

`tests/kernels/` holds real CUDA kernels. Every generated `.metal` file is
compiled as C++ by libclang against a stub of the Metal API
(`tests/msl_check.py`), which catches malformed code and wrong calls on any OS.
On macOS, CI also compiles the output with Apple's Metal and Swift compilers,
runs every test kernel on the runner's GPU through the generated launchers and
compares the results with a CPU reference (`tests/gpu/main.swift`).

Layout:

```
cudam/
  parser/       libclang → AST (cuda_prelude.py declares the CUDA built-ins)
  translator/   AST → MSL, plus the description of each kernel's bindings
  generator/    Swift launchers
  cli.py        `cudam translate`
legacy/         earlier modules (cuDNN mapper, ObjC generator, optimizers,
                native interop, templates) not wired into the pipeline yet
```

## Roadmap

1. Translate host code (`cudaMalloc`/`cudaMemcpy`/launches) into Swift.
2. Templates.
3. cuDNN → Metal Performance Shaders (see `legacy/translator/cudnn_mapper.py`).
4. Compare results and performance with the same kernels on NVIDIA hardware.

## Contributing

Fork, create a branch, open a pull request. Bug reports with a small `.cu`
file that fails are the most useful thing you can send.

⚠️ **DISCLAIMER**: I'm working on this project and multiple other ones in my
free time, on the side of my studies and work, so be kind. Many features are
not implemented yet. Feel free to contribute.

## Legal Disclaimer

This project is created for **educational purposes** only and is not intended for commercial use. I do not own or claim to own any rights to Apple's M1 architecture, Metal, Metal Performance Shaders (MPS), or NVIDIA's CUDA and cuDNN libraries. All trademarks, logos, and brand names are the property of their respective owners.

The purpose of this project is to provide developers with a tool to aid in learning about and experimenting with code translation between CUDA and Metal, and to explore the GPU capabilities of different architectures. **No warranties** are made regarding the completeness, reliability, or accuracy of the code and translations generated by this project. Use of this project is **at your own risk**.

By using or contributing to this project, you acknowledge and agree that this is an independent work and is not affiliated with, endorsed by, or associated with Apple, NVIDIA, or any other company mentioned.
