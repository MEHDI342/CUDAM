// Classic CUDA vector addition: c = a + b.
#include <cstdio>
#include <cuda_runtime.h>

__global__ void vectorAdd(const float *a, const float *b, float *c, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}

int main()
{
    const int n = 1 << 20;
    const size_t bytes = n * sizeof(float);
    float *a, *b, *c;
    cudaMallocManaged(&a, bytes);
    cudaMallocManaged(&b, bytes);
    cudaMallocManaged(&c, bytes);
    for (int i = 0; i < n; ++i) {
        a[i] = 1.0f;
        b[i] = 2.0f;
    }

    const int block = 256;
    const int grid = (n + block - 1) / block;
    vectorAdd<<<grid, block>>>(a, b, c, n);
    cudaDeviceSynchronize();

    printf("c[0] = %f\n", c[0]);
    cudaFree(a);
    cudaFree(b);
    cudaFree(c);
    return 0;
}
