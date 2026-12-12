// Ordinary CUDA names that also exist in the metal:: namespace.
struct ray {
    float3 origin;
    float3 direction;
};

__constant__ float level = 2.0f;

__device__ float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ float clamp(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }
__device__ float saturate(float x) { return clamp(x, 0.0f, 1.0f) * 10.0f; }

__global__ void shade(const float* xs, float* out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    ray r;
    r.origin = make_float3(xs[i], 1.0f, 2.0f);
    r.direction = make_float3(1.0f, level, 0.5f);
    float exp = expf(-xs[i]);
    out[i] = saturate(dot(r.origin, r.direction) - 3.0f) + __saturatef(exp);
}
