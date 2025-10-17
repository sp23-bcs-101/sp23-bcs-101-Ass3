%%writefile sync_demo.cu
#include <stdio.h>
#include <cuda_runtime.h>

#define N 1024
#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d -> %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while(0)

__global__ void kernel1(int *A, int *B, int *C, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        // Artificial delay to make execution visibly slower
        for (int j = 0; j < 10000; ++j) { }
        C[i] = A[i] + B[i];
    }
}

__global__ void kernel2(int *C, int *D, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        for (int j = 0; j < 10000; ++j) { }
        D[i] = C[i] * C[i];
    }
}

void run_with_sync(bool use_sync) {
    printf("\n=============================\n");
    if (use_sync)
        printf("Running WITH cudaDeviceSynchronize() ✅\n");
    else
        printf("Running WITHOUT cudaDeviceSynchronize() ⚠️\n");
    printf("=============================\n");

    size_t bytes = N * sizeof(int);
    int *h_A = (int*)malloc(bytes);
    int *h_B = (int*)malloc(bytes);
    int *h_C = (int*)malloc(bytes);
    int *h_D = (int*)malloc(bytes);

    for (int i = 0; i < N; ++i) {
        h_A[i] = i;
        h_B[i] = 2 * i;
    }

    int *d_A, *d_B, *d_C, *d_D;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));
    CUDA_CHECK(cudaMalloc(&d_D, bytes));

    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    // Launch kernels
    kernel1<<<blocks, threads>>>(d_A, d_B, d_C, N);
    kernel2<<<blocks, threads>>>(d_C, d_D, N);

    if (use_sync) {
        // Force CPU to wait for GPU to finish both kernels
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    // Copy results back immediately
    CUDA_CHECK(cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_D, d_D, bytes, cudaMemcpyDeviceToHost));

    // Display first few results
    printf("Sample Results (first 8):\n");
    for (int i = 0; i < 8; ++i)
        printf("i=%d | C=%d  D=%d\n", i, h_C[i], h_D[i]);

    // Cleanup
    CUDA_CHECK(cudaFree(d_A)); CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C)); CUDA_CHECK(cudaFree(d_D));
    free(h_A); free(h_B); free(h_C); free(h_D);
}

int main() {
    run_with_sync(false);  // Case 1: Without synchronization
    run_with_sync(true);   // Case 2: With synchronization
    return 0;
}
