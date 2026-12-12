__device__ float warpReduceSum(float v)
{
    for (int offset = 16; offset > 0; offset /= 2)
        v += __shfl_down_sync(0xffffffff, v, offset);
    return v;
}

__global__ void warpSums(const float* in, float* out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = warpReduceSum(in[i]);
    if ((threadIdx.x % warpSize) == 0)
        out[i / warpSize] = v;
    unsigned int mask = __ballot_sync(0xffffffff, v > 0.0f);
    if (threadIdx.x == 0 && __popc(mask) == 0) out[0] = -1.0f;
}

// Out-of-range lanes keep their own value.
__global__ void shiftLanes(const int* in, int* down, int* up)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    down[i] = __shfl_down_sync(0xffffffff, in[i], 3);
    up[i] = __shfl_up_sync(0xffffffff, in[i], 5);
}
