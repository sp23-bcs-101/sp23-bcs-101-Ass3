%%writefile streams_safe_event.cu
#include <stdio.h>
#include <cuda_runtime.h>
#define N 1024
#define CUDA_CHECK(call) do { cudaError_t err = call; if (err != cudaSuccess){ fprintf(stderr,"CUDA error %s:%d: %s\n", __FILE__,__LINE__, cudaGetErrorString(err)); exit(EXIT_FAILURE);} } while(0)

__global__ void kernel1(int *A, int *B, int *C, int n){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n) C[i] = A[i] + B[i];
}
__global__ void kernel2(int *C, int *D, int n){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n) D[i] = C[i] * C[i];
}

int main(){
    size_t bytes = N * sizeof(int);
    int *h_A = (int*)malloc(bytes);
    int *h_B = (int*)malloc(bytes);
    int *h_C = (int*)malloc(bytes);
    int *h_D = (int*)malloc(bytes);
    for(int i=0;i<N;i++){ h_A[i]=i; h_B[i]=2*i; }

    int *d_A,*d_B,*d_C,*d_D;
    CUDA_CHECK(cudaMalloc(&d_A,bytes));
    CUDA_CHECK(cudaMalloc(&d_B,bytes));
    CUDA_CHECK(cudaMalloc(&d_C,bytes));
    CUDA_CHECK(cudaMalloc(&d_D,bytes));

    CUDA_CHECK(cudaMemcpy(d_A,h_A,bytes,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B,h_B,bytes,cudaMemcpyHostToDevice));

    int threads=256;
    int blocks=(N+threads-1)/threads;

    cudaStream_t stream1, stream2;
    cudaEvent_t event_done;
    CUDA_CHECK(cudaStreamCreate(&stream1));
    CUDA_CHECK(cudaStreamCreate(&stream2));
    CUDA_CHECK(cudaEventCreate(&event_done));

    printf("Launching kernel1 on stream1...\n");
    kernel1<<<blocks,threads,0,stream1>>>(d_A,d_B,d_C,N);

    // Record event when kernel1 completes
    CUDA_CHECK(cudaEventRecord(event_done, stream1));

    // Make stream2 wait for kernel1's event
    CUDA_CHECK(cudaStreamWaitEvent(stream2, event_done, 0));

    printf("Launching kernel2 on stream2 (after event)...\n");
    kernel2<<<blocks,threads,0,stream2>>>(d_C,d_D,N);

    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_C,d_C,bytes,cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_D,d_D,bytes,cudaMemcpyDeviceToHost));

    printf("\nSample Results:\n");
    for(int i=0;i<8;i++)
        printf("i=%d | A=%d  B=%d  C=%d  D=%d\n",i,h_A[i],h_B[i],h_C[i],h_D[i]);

    printf("\n✅ Safe execution completed with proper stream dependency!\n");

    CUDA_CHECK(cudaFree(d_A)); CUDA_CHECK(cudaFree(d_B)); CUDA_CHECK(cudaFree(d_C)); CUDA_CHECK(cudaFree(d_D));
    CUDA_CHECK(cudaStreamDestroy(stream1)); CUDA_CHECK(cudaStreamDestroy(stream2)); CUDA_CHECK(cudaEventDestroy(event_done));
    free(h_A); free(h_B); free(h_C); free(h_D);
    return 0;
}
