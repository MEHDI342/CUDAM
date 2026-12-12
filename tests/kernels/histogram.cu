#define BINS 256

// Per-block histogram in shared memory, merged into the global one with atomics.
__global__ void histogram(const unsigned char* data, unsigned int* hist, int n)
{
    __shared__ unsigned int local[BINS];
    local[threadIdx.x] = 0;
    __syncthreads();

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        atomicAdd(&local[data[i]], 1u);
    }
    __syncthreads();

    atomicAdd(&hist[threadIdx.x], local[threadIdx.x]);
}

__global__ void countPositive(const float* values, int* count, int n)
{
    __shared__ int blockCount;
    if (threadIdx.x == 0) blockCount = 0;
    __syncthreads();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && values[i] > 0.0f) atomicAdd(&blockCount, 1);
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(count, blockCount);
}

__global__ void claimSlot(int* slots, int* owner, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int previous = atomicCAS(&slots[i % 16], -1, i);
        owner[i] = previous;
    }
}
