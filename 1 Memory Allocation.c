

//  Memory Allocation
%%writefile mem_copy_example.cu
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define N 1024

// Error-checking macro
#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d -> %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while(0)

int main(void) {
    size_t bytes = N * sizeof(int);

    // Allocate host memory
    int *h_A = (int*)malloc(bytes);
    int *h_B = (int*)malloc(bytes);

    // Initialize arrays
    for (int i = 0; i < N; ++i) {
        h_A[i] = i;
        h_B[i] = 2 * i;
    }

    printf("Host A[0..7]: ");
    for (int i = 0; i < 8; ++i) printf("%d ", h_A[i]);
    printf("\nHost B[0..7]: ");
    for (int i = 0; i < 8; ++i) printf("%d ", h_B[i]);
    printf("\n");

    // Allocate device memory
    int *d_A, *d_B;
    CUDA_CHECK(cudaMalloc((void**)&d_A, bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_B, bytes));
    printf("Device memory allocated successfully.\n");

    // Copy from host → device
    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));
    printf("Host → Device copy completed.\n");

    // Verify copy: copy back to host
    int *h_A_back = (int*)malloc(bytes);
    int *h_B_back = (int*)malloc(bytes);
    CUDA_CHECK(cudaMemcpy(h_A_back, d_A, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_B_back, d_B, bytes, cudaMemcpyDeviceToHost));

    printf("Verification (Device → Host):\nA[0..7]: ");
    for (int i = 0; i < 8; ++i) printf("%d ", h_A_back[i]);
    printf("\nB[0..7]: ");
    for (int i = 0; i < 8; ++i) printf("%d ", h_B_back[i]);
    printf("\n");

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    free(h_A); free(h_B); free(h_A_back); free(h_B_back);

    printf("✅ Memory allocation and transfer successful.\n");
    return 0;
}