%%writefile thread_hierarchy.cu
#include <stdio.h>
#include <cuda_runtime.h>

#define N 128  // keep small for readable output

__global__ void kernel1(int *A, int *B, int *C, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        C[i] = A[i] + B[i];
        printf("Block %d, Thread %d -> Global index %d, C[%d]=%d\n",
               blockIdx.x, threadIdx.x, i, i, C[i]);
    }
}

int main() {
    int A[N], B[N], C[N];
    for (int i = 0; i < N; ++i) {
        A[i] = i;
        B[i] = 2 * i;
    }

    int *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, N * sizeof(int));
    cudaMalloc(&d_B, N * sizeof(int));
    cudaMalloc(&d_C, N * sizeof(int));

    cudaMemcpy(d_A, A, N * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B, N * sizeof(int), cudaMemcpyHostToDevice);

    printf("\n===== Launch 1: kernel1<<<1, %d>>> (1 block, %d threads) =====\n", N, N);
    kernel1<<<1, N>>>(d_A, d_B, d_C, N);
    cudaDeviceSynchronize();

    printf("\n===== Launch 2: kernel1<<<%d, 32>>> (%d blocks, 32 threads per block) =====\n", N/32, N/32);
    kernel1<<<N/32, 32>>>(d_A, d_B, d_C, N);
    cudaDeviceSynchronize();

    cudaMemcpy(C, d_C, N * sizeof(int), cudaMemcpyDeviceToHost);

    printf("\nVerification (first 8 results):\n");
    for (int i = 0; i < 8; ++i)
        printf("C[%d] = %d\n", i, C[i]);

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    return 0;
}
