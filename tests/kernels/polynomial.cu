#include <math.h>

struct Params {
    float scale;
    int degree;
};

__constant__ float coeffs[8];
__constant__ float bias = 0.5f;

__device__ __forceinline__ float horner(float x, int degree)
{
    float acc = 0.0f;
    for (int k = degree; k >= 0; --k) {
        acc = acc * x + coeffs[k];
    }
    return acc;
}

__device__ float clampUnit(float x) { return fminf(fmaxf(x, 0.0f), 1.0f); }

__global__ void evaluate(const float* xs, float* ys, Params p, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = xs[i] * p.scale;
    float y = 0.0f;
    for (int k = p.degree; k >= 0; k--) y = y * x + coeffs[k];
    ys[i] = clampUnit(sqrtf(fabsf(y)) + __expf(-x) + bias);
}
