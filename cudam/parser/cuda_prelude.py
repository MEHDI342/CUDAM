"""
Declarations injected before the user's CUDA source so libclang can parse it
without a CUDA toolkit installed.

Clang only knows ``__global__``, ``threadIdx``, ``atomicAdd``... through the
toolkit headers. We parse in device-only mode with ``-nocudainc`` and provide
just enough declarations here for the code to type-check. Nothing here is
translated: the parser skips every cursor that comes from this file.
"""

PRELUDE_FILENAME = "__cudam_prelude.h"

_VECTOR_BASES = {
    "char": "signed char", "uchar": "unsigned char",
    "short": "short", "ushort": "unsigned short",
    "int": "int", "uint": "unsigned int",
    "long": "long", "ulong": "unsigned long",
    "longlong": "long long", "ulonglong": "unsigned long long",
    "float": "float", "double": "double",
}

_FIELDS = ["x", "y", "z", "w"]


def _vector_types() -> str:
    lines = []
    for short, base in _VECTOR_BASES.items():
        for n in (1, 2, 3, 4):
            name = f"{short}{n}"
            fields = ", ".join(_FIELDS[:n])
            params = ", ".join(f"{base} {f}" for f in _FIELDS[:n])
            lines.append(f"struct {name} {{ {base} {fields}; }};")
            lines.append(
                f"__host__ __device__ {name} make_{name}({params});"
            )
    return "\n".join(lines)


_MATH_UNARY = [
    "sqrt", "rsqrt", "cbrt", "exp", "exp2", "exp10", "expm1", "log", "log2",
    "log10", "log1p", "sin", "cos", "tan", "asin", "acos", "atan", "sinh",
    "cosh", "tanh", "asinh", "acosh", "atanh", "fabs", "floor", "ceil",
    "trunc", "round", "rint", "erf", "erfc", "tgamma", "lgamma",
]
_MATH_BINARY = ["pow", "fmin", "fmax", "fmod", "atan2", "hypot", "copysign", "fdim"]


def _math_functions() -> str:
    lines = []
    for f in _MATH_UNARY:
        lines.append(f"__device__ float {f}f(float);")
        lines.append(f"__device__ double {f}(double);")
    for f in _MATH_BINARY:
        lines.append(f"__device__ float {f}f(float, float);")
        lines.append(f"__device__ double {f}(double, double);")
    for f in ["sin", "cos", "tan", "exp", "exp10", "log", "log2", "log10"]:
        lines.append(f"__device__ float __{f}f(float);")
    lines += [
        "__device__ float __powf(float, float);",
        "__device__ float __fdividef(float, float);",
        "__device__ float __saturatef(float);",
        "__device__ float fmaf(float, float, float);",
        "__device__ double fma(double, double, double);",
        "__device__ void sincosf(float, float*, float*);",
        "__device__ int abs(int);",
        "__device__ int min(int, int);",
        "__device__ unsigned int min(unsigned int, unsigned int);",
        "__device__ float min(float, float);",
        "__device__ int max(int, int);",
        "__device__ unsigned int max(unsigned int, unsigned int);",
        "__device__ float max(float, float);",
        "__device__ int __popc(unsigned int);",
        "__device__ int __popcll(unsigned long long);",
        "__device__ int __clz(int);",
        "__device__ int __ffs(int);",
        "__device__ unsigned int __brev(unsigned int);",
        "__device__ int __mul24(int, int);",
        "__device__ unsigned int __umul24(unsigned int, unsigned int);",
        "__device__ int __float2int_rn(float);",
        "__device__ int __float2int_rz(float);",
        "__device__ float __int2float_rn(int);",
        "__device__ bool isnan(float);",
        "__device__ bool isinf(float);",
        "__device__ bool isfinite(float);",
    ]
    return "\n".join(lines)


def _atomics() -> str:
    lines = []
    for t in ["int", "unsigned int", "unsigned long long", "float"]:
        for f in ["atomicAdd", "atomicExch"]:
            lines.append(f"__device__ {t} {f}({t}*, {t});")
    for t in ["int", "unsigned int"]:
        for f in ["atomicSub", "atomicMin", "atomicMax", "atomicAnd", "atomicOr", "atomicXor"]:
            lines.append(f"__device__ {t} {f}({t}*, {t});")
        lines.append(f"__device__ {t} atomicCAS({t}*, {t}, {t});")
    lines.append("__device__ unsigned int atomicInc(unsigned int*, unsigned int);")
    lines.append("__device__ unsigned int atomicDec(unsigned int*, unsigned int);")
    return "\n".join(lines)


_PRELUDE_HEAD = r"""#pragma once
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#define __managed__ __attribute__((managed))
#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))
#define __forceinline__ __inline__ __attribute__((always_inline))
#define __noinline__ __attribute__((noinline))
#define __restrict__ __restrict
#define __align__(n) __attribute__((aligned(n)))
#define CUDART_PI_F 3.141592654f
#define NULL 0

typedef __SIZE_TYPE__ size_t;
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
"""

_PRELUDE_TAIL = r"""
struct dim3 {
    unsigned int x, y, z;
    __host__ __device__ dim3(unsigned int x = 1, unsigned int y = 1, unsigned int z = 1);
};

extern __device__ const uint3 threadIdx;
extern __device__ const uint3 blockIdx;
extern __device__ const dim3 blockDim;
extern __device__ const dim3 gridDim;
extern __device__ const int warpSize;

__device__ void __syncthreads();
__device__ int __syncthreads_count(int);
__device__ int __syncthreads_and(int);
__device__ int __syncthreads_or(int);
__device__ void __syncwarp(unsigned int mask = 0xffffffff);
__device__ void __threadfence();
__device__ void __threadfence_block();
__device__ void __threadfence_system();

template <class T> __device__ T __shfl_sync(unsigned int mask, T var, int srcLane, int width = 32);
template <class T> __device__ T __shfl_up_sync(unsigned int mask, T var, unsigned int delta, int width = 32);
template <class T> __device__ T __shfl_down_sync(unsigned int mask, T var, unsigned int delta, int width = 32);
template <class T> __device__ T __shfl_xor_sync(unsigned int mask, T var, int laneMask, int width = 32);
template <class T> __device__ T __shfl(T var, int srcLane, int width = 32);
template <class T> __device__ T __shfl_up(T var, unsigned int delta, int width = 32);
template <class T> __device__ T __shfl_down(T var, unsigned int delta, int width = 32);
template <class T> __device__ T __shfl_xor(T var, int laneMask, int width = 32);
__device__ unsigned int __ballot_sync(unsigned int mask, int predicate);
__device__ int __all_sync(unsigned int mask, int predicate);
__device__ int __any_sync(unsigned int mask, int predicate);
__device__ unsigned int __activemask();
__device__ unsigned int __ballot(int predicate);
__device__ int __all(int predicate);
__device__ int __any(int predicate);

template <class T> __device__ T __ldg(const T* ptr);
extern "C" __device__ int printf(const char*, ...);
extern "C" __device__ void __assertfail(const char*);
#define assert(e) ((void)0)
"""


def build_prelude() -> str:
    return "\n".join(
        [_PRELUDE_HEAD, _vector_types(), _PRELUDE_TAIL, _math_functions(), _atomics()]
    )


CUDA_PRELUDE = build_prelude()
