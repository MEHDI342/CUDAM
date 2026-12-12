"""End to end: .cu file → Metal source, checked for syntax and API use."""

import pytest

from conftest import KERNELS, requires_libclang

pytestmark = requires_libclang

ALL_KERNEL_FILES = sorted(p.name for p in KERNELS.glob("*.cu"))


def translate(name):
    import cudam

    return cudam.translate_file(str(KERNELS / name))


@pytest.mark.parametrize("name", ALL_KERNEL_FILES)
def test_generated_metal_is_well_formed(name):
    from msl_check import check_msl

    result = translate(name)
    assert result.kernels, "no kernel translated"
    assert check_msl(result.metal_source) == []


def test_vector_add():
    result = translate("vector_add.cu")
    expected_kernel = """kernel void vectorAdd(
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
}"""
    assert expected_kernel in result.metal_source
    assert result.warnings == []
    assert [k.name for k in result.kernels] == ["vectorAdd"]


def test_reduction_uses_threadgroup_memory():
    source = translate("reduction.cu").metal_source
    assert "threadgroup float* sdata [[threadgroup(0)]]" in source
    assert "threadgroup float cache[256];" in source
    assert "for (uint s = blockDim.x / 2; s > 0; s >>= 1) {" in source


def test_histogram_atomics():
    result = translate("histogram.cu")
    source = result.metal_source
    assert "device atomic_uint* hist [[buffer(1)]]" in source
    assert "threadgroup atomic_uint local[256];" in source
    # Plain reads and writes of atomic memory go through atomic_load/store.
    assert "atomic_store_explicit(&local[threadIdx.x], 0, memory_order_relaxed);" in source
    assert "atomic_load_explicit(&local[threadIdx.x], memory_order_relaxed)" in source
    assert "threadgroup atomic_int blockCount;" in source
    assert "cudam_atomicCAS(&slots[i % 16], -1, i)" in source


def test_warp_intrinsics():
    source = translate("warp.cu").metal_source
    assert "v += cudam_shfl_down(v, uint(offset), cudam_lane, warpSize);" in source
    assert "uint warpSize [[threads_per_simdgroup]]" in source
    assert "0xffffffff" not in source


def test_constant_memory_and_device_functions():
    result = translate("polynomial.cu")
    source = result.metal_source
    assert "constant float bias = 0.5f;" in source
    assert "inline float horner(float x, int degree, constant float* coeffs)" in source
    assert "constant float* coeffs [[buffer(4)]]" in source
    assert "constant ::Params& p [[buffer(2)]]" in source
    assert "struct Params" in source
    assert "fast::exp(-x)" in source and "fmin(fmax(x, 0.0f), 1.0f)" in source
    assert "+ ::bias" in source  # not metal::bias
    symbol = result.kernels[0].bindings[-1]
    assert (symbol.name, symbol.kind) == ("coeffs", "symbol")


def test_names_that_clash_with_the_metal_library():
    source = translate("name_clashes.cu").metal_source
    assert "::dot(" in source and "::clamp(" in source and "::saturate(" in source
    assert "float exp = metal::exp(" in source
    assert "metal::saturate(" in source  # __saturatef, not the user's saturate()


def test_tiled_matmul_and_misc():
    source = translate("matmul.cu").metal_source
    assert "threadgroup float As[16][16];" in source
    assert "acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];" in source
    assert "points[i] = float4(p.x / len, p.y / len, p.z / len, (float)(i));" in source
    assert "default:" in source and "} while (j < 3 && !(flags[i] & (1 << j)));" in source
