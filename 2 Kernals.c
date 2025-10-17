%%writefile kernels_example.cu
#include <stdio.h>
#include <cuda_runtime.h>

#define N 1024

// CUDA error checking macro
#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d -> %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while(0)

// kernel1: C[i] = A[i] + B[i]
__global__ void kernel1(int *A, int *B, int *C, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        C[i] = A[i] + B[i];
}

// kernel2: D[i] = C[i] * C[i]
__global__ void kernel2(int *C, int *D, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        D[i] = C[i] * C[i];
}

int main(void) {
    size_t bytes = N * sizeof(int);

    // Host allocations
    int *h_A = (int*)malloc(bytes);
    int *h_B = (int*)malloc(bytes);
    int *h_C = (int*)malloc(bytes);
    int *h_D = (int*)malloc(bytes);

    // Initialize input data
    for (int i = 0; i < N; ++i) {
        h_A[i] = i;
        h_B[i] = 2 * i;
    }

    // Device allocations
    int *d_A, *d_B, *d_C, *d_D;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));
    CUDA_CHECK(cudaMalloc(&d_D, bytes));

    // Copy host → device
    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

    // Configure grid and block
    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    printf("Launching kernel1: C = A + B ...\n");
    kernel1<<<blocks, threads>>>(d_A, d_B, d_C, N);
    CUDA_CHECK(cudaDeviceSynchronize());

    printf("Launching kernel2: D = C * C ...\n");
    kernel2<<<blocks, threads>>>(d_C, d_D, N);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Copy results back to host
    CUDA_CHECK(cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_D, d_D, bytes, cudaMemcpyDeviceToHost));

    // Verify a few results
    printf("\nSample Results:\n");
    for (int i = 0; i < 8; ++i) {
        printf("i=%d | A=%d  B=%d  C=%d  D=%d\n", i, h_A[i], h_B[i], h_C[i], h_D[i]);
    }

    // Verify correctness
    int errors = 0;
    for (int i = 0; i < N; ++i) {
        int c = h_A[i] + h_B[i];
        int d = c * c;
        if (h_C[i] != c || h_D[i] != d) {
            errors++;
            if (errors <= 5)
                printf("Mismatch at %d -> got C=%d, D=%d but expected C=%d, D=%d\n",
                        i, h_C[i], h_D[i], c, d);
        }
    }

    if (errors == 0)
        printf("\n Verification PASSED for all %d elements!\n", N);
    else
        printf("\n Verification FAILED for %d elements!\n", errors);

    // Cleanup
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_D));
    free(h_A); free(h_B); free(h_C); free(h_D);

    return 0;
}
