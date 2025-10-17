%%writefile reduction_sum.cu
#include <stdio.h>
#include <cuda_runtime.h>

#define N 1024
#define THREADS 256

// Kernel to compute C[i] = A[i] + B[i], D[i] = C[i]*C[i]
__global__ void computeCD(int *A, int *B, int *C, int *D, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        C[i] = A[i] + B[i];
        D[i] = C[i] * C[i];
    }
}

// Kernel to compute sum of D[] using shared memory reduction
__global__ void sumReduction(int *D, int n, int *result) {
    __shared__ int sdata[THREADS];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load from global to shared memory
    sdata[tid] = (i < n) ? D[i] : 0;
    __syncthreads();

    // Reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s)
            sdata[tid] += sdata[tid + s];
        __syncthreads();
    }

    // First thread in each block adds its block's sum to global result
    if (tid == 0)
        atomicAdd(result, sdata[0]);
}

int main() {
    size_t bytes = N * sizeof(int);
    int *h_A = (int*)malloc(bytes);
    int *h_B = (int*)malloc(bytes);
    int *h_C = (int*)malloc(bytes);
    int *h_D = (int*)malloc(bytes);
    int h_sum = 0;

    // Initialize host arrays
    for (int i = 0; i < N; ++i) {
        h_A[i] = i;
        h_B[i] = 2 * i;
    }

    // Device memory
    int *d_A, *d_B, *d_C, *d_D, *d_sum;
    cudaMalloc(&d_A, bytes);
    cudaMalloc(&d_B, bytes);
    cudaMalloc(&d_C, bytes);
    cudaMalloc(&d_D, bytes);
    cudaMalloc(&d_sum, sizeof(int));

    cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice);
    cudaMemset(d_sum, 0, sizeof(int));  // initialize sum = 0

    int blocks = (N + THREADS - 1) / THREADS;

    // Step 1: Compute C and D
    computeCD<<<blocks, THREADS>>>(d_A, d_B, d_C, d_D, N);
    cudaDeviceSynchronize();

    // Step 2: Compute sum of D[] using shared memory + atomicAdd
    sumReduction<<<blocks, THREADS>>>(d_D, N, d_sum);
    cudaDeviceSynchronize();

    // Copy results back
    cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_D, d_D, bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_sum, d_sum, sizeof(int), cudaMemcpyDeviceToHost);

    // Display some results
    printf("Sample values of D[]:\n");
    for (int i = 0; i < 8; ++i)
        printf("D[%d] = %d\n", i, h_D[i]);

    printf("\n Total sum of all D elements = %d\n", h_sum);

    // Verify on CPU
    long long cpu_sum = 0;
    for (int i = 0; i < N; ++i)
        cpu_sum += h_D[i];
    printf("🧮 CPU computed sum = %lld\n", cpu_sum);

    if (cpu_sum == h_sum)
        printf(" GPU reduction result matches CPU!\n");
    else
        printf(" Mismatch between CPU and GPU result!\n");

    // Cleanup
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C); cudaFree(d_D); cudaFree(d_sum);
    free(h_A); free(h_B); free(h_C); free(h_D);

    return 0;
}
