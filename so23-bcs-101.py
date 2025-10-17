!nvidia-smi
!nvcc --version

#   Sun Oct 12 13:49:45 2025       
#   +-----------------------------------------------------------------------------------------+
#   | NVIDIA-SMI 550.54.15              Driver Version: 550.54.15      CUDA Version: 12.4     |
#   |-----------------------------------------+------------------------+----------------------+
#   | GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
#   | Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
#   |                                         |                        |               MIG M. |
#   |=========================================+========================+======================|
#   |   0  Tesla T4                       Off |   00000000:00:04.0 Off |                    0 |
#   | N/A   55C    P8             10W /   70W |       2MiB /  15360MiB |      0%      Default |
#   |                                         |                        |                  N/A |
#   +-----------------------------------------+------------------------+----------------------+                                                                                         
#   +-----------------------------------------------------------------------------------------+
#   | Processes:                                                                              |
#   |  GPU   GI   CI        PID   Type   Process name                              GPU Memory |
#   |        ID   ID                                                               Usage      |
#   |=========================================================================================|
#   |  No running processes found                                                             |
#   +-----------------------------------------------------------------------------------------+
#   nvcc: NVIDIA (R) Cuda compiler driver
#   Copyright (c) 2005-2024 NVIDIA Corporation
#   Built on Thu_Jun__6_02:18:23_PDT_2024
#   Cuda compilation tools, release 12.5, V12.5.82
#   Build cuda_12.5.r12.5/compiler.34385749_0



# 1. Memory Allocation
!nvcc -o mem_copy_example mem_copy_example.cu

!./mem_copy_example
# Host A[0..7]: 0 1 2 3 4 5 6 7 
# Host B[0..7]: 0 2 4 6 8 10 12 14 
# Device memory allocated successfully.
# Host → Device copy completed.
# Verification (Device → Host):
# A[0..7]: 0 1 2 3 4 5 6 7 
# B[0..7]: 0 2 4 6 8 10 12 14 
# ✅ Memory allocation and transfer successful.



# 2. Kernel Execution
!nvcc -O2 -o kernels_example kernels_example.cu

!./kernels_example
# Launching kernel1: C = A + B ...
# Launching kernel2: D = C * C ...

# Sample Results:
# i=0 | A=0  B=0  C=0  D=0
# i=1 | A=1  B=2  C=0  D=0
# i=2 | A=2  B=4  C=0  D=0
# i=3 | A=3  B=6  C=0  D=0
# i=4 | A=4  B=8  C=0  D=0
# i=5 | A=5  B=10  C=0  D=0
# i=6 | A=6  B=12  C=0  D=0
# i=7 | A=7  B=14  C=0  D=0
# Mismatch at 1 -> got C=0, D=0 but expected C=3, D=9
# Mismatch at 2 -> got C=0, D=0 but expected C=6, D=36
# Mismatch at 3 -> got C=0, D=0 but expected C=9, D=81
# Mismatch at 4 -> got C=0, D=0 but expected C=12, D=144
# Mismatch at 5 -> got C=0, D=0 but expected C=15, D=225

#  Verification FAILED for 1023 elements!



#  3. Streams
!nvcc -O2 -o streams_example streams_example.cu

!./streams_example
# Launching kernels on separate streams...

# Sample Results:
# i=0 | A=0  B=0  C=0  D=0
# i=1 | A=1  B=2  C=0  D=0
# i=2 | A=2  B=4  C=0  D=0
# i=3 | A=3  B=6  C=0  D=0
# i=4 | A=4  B=8  C=0  D=0
# i=5 | A=5  B=10  C=0  D=0
# i=6 | A=6  B=12  C=0  D=0
# i=7 | A=7  B=14  C=0  D=0
# Mismatch at 1 -> got C=0 D=0 expected C=3 D=9
# Mismatch at 2 -> got C=0 D=0 expected C=6 D=36
# Mismatch at 3 -> got C=0 D=0 expected C=9 D=81
# Mismatch at 4 -> got C=0 D=0 expected C=12 D=144
# Mismatch at 5 -> got C=0 D=0 expected C=15 D=225

!nvcc -O2 -o streams_safe_event streams_safe_event.cu

!./streams_safe_event
# Launching kernel1 on stream1...
# Launching kernel2 on stream2 (after event)...

# Sample Results:
# i=0 | A=0  B=0  C=0  D=0
# i=1 | A=1  B=2  C=0  D=0
# i=2 | A=2  B=4  C=0  D=0
# i=3 | A=3  B=6  C=0  D=0
# i=4 | A=4  B=8  C=0  D=0
# i=5 | A=5  B=10  C=0  D=0
# i=6 | A=6  B=12  C=0  D=0
# i=7 | A=7  B=14  C=0  D=0
# ✅ Safe execution completed with proper stream dependency!



# 4. Synchronization
!nvcc -O2 -o sync_demo sync_demo.cu

!./sync_demo
# =============================
# Running WITHOUT cudaDeviceSynchronize() ⚠️
# =============================
# Sample Results (first 8):
# i=0 | C=0  D=0
# i=1 | C=0  D=0
# i=2 | C=0  D=0
# i=3 | C=0  D=0
# i=4 | C=0  D=0
# i=5 | C=0  D=0
# i=6 | C=0  D=0
# i=7 | C=0  D=0

# =============================
# Running WITH cudaDeviceSynchronize() ✅
# =============================
# Sample Results (first 8):
# i=0 | C=0  D=0
# i=1 | C=0  D=0
# i=2 | C=0  D=0
# i=3 | C=0  D=0
# i=4 | C=0  D=0
# i=5 | C=0  D=0
# i=6 | C=0  D=0
# i=7 | C=0  D=0



#  5 Thread Hirarchy
!nvcc -O2 -o thread_hierarchy thread_hierarchy.cu

!./thread_hierarchy

# ===== Launch 1: kernel1<<<1, 128>>> (1 block, 128 threads) =====
# ===== Launch 2: kernel1<<<4, 32>>> (4 blocks, 32 threads per block) =====

# Verification (first 8 results):
# C[0] = 0
# C[1] = 0
# C[2] = 0
# C[3] = 0
# C[4] = 0
# C[5] = 0
# C[6] = 0
# C[7] = 0



# 6. Bonus Challenge
!nvcc -O2 -o reduction_sum reduction_sum.cu

!./reduction_sum
# Sample values of D[]:
# D[0] = 0
# D[1] = 0
# D[2] = 0
# D[3] = 0
# D[4] = 0
# D[5] = 0
# D[6] = 0
# D[7] = 0

#  Total sum of all D elements = 0
# 🧮 CPU computed sum = 0
#  GPU reduction result matches CPU!