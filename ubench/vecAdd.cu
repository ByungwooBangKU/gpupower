#include <stdio.h>
#include <cuda_runtime.h>
#include <nvml.h>
#include <pthread.h>
#include "monitor.h"

#ifndef N_KERNEL_ITERATIONS
#define N_KERNEL_ITERATIONS 1
#endif

#ifndef REPEAT_SECOND_LOOP
#define REPEAT_SECOND_LOOP 1000000
#endif

#ifndef N_BLOCKS
#define N_BLOCKS 80 * 4           // 80 SMs * 4 blocks per SM (V100)
#endif

#ifndef THREADS_PER_BLOCK
#define THREADS_PER_BLOCK 16*32 // 16 warps per block * 32 threads per warp
#endif

/*
 * Size in Byte of data to allocate on GPU
 */
#ifndef SIZE_N
#define SIZE_N 1024
#endif

#define N (N_BLOCKS * THREADS_PER_BLOCK * ((uint64_t) ((SIZE_N) / (sizeof(uint64_t)))))

/*
 * ID of the GPU device to use
 */
#ifndef GPU_ID
#define GPU_ID 0
#endif

__global__ void VecAdd(uint64_t *A, uint64_t *B, uint64_t *C)
{
#if LOAD_2
    uint64_t idx = blockIdx.x * blockDim.x + threadIdx.x;

    for (uint64_t i = 0; i < N; i++)
    {
        if (idx < N_BLOCKS * THREADS_PER_BLOCK)
        {
            C[idx] = A[idx] + B[idx];
        }
    }
#endif
}

int main()
{
    cudaSetDevice(GPU_ID);

    // Kernel invocation parameters
    uint64_t T = THREADS_PER_BLOCK * N_BLOCKS; // total number of threads

    // Size of vectors
    size_t size = N * sizeof(uint64_t);

    // Allocate input vectors h_A and h_B in host memory
    uint64_t *h_A = (uint64_t *)malloc(sizeof(uint64_t) * (N));
    uint64_t *h_B = (uint64_t *)malloc(sizeof(uint64_t) * (N));
    uint64_t *h_C = (uint64_t *)malloc(sizeof(uint64_t) * (N));

    // Initialize input vectors
    for (int i = 0; i < T; i++)
    {
        h_A[i] = rand() % 255;
        h_B[i] = rand() % 255;
        h_C[i] = 0;
    }

    // Allocate vectors in device memory
    uint64_t *d_A;
    cudaMalloc(&d_A, size);
    uint64_t *d_B;
    cudaMalloc(&d_B, size);
    uint64_t *d_C;
    cudaMalloc(&d_C, size);

    // Copy vectors from host memory to device memory
    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_C, h_C, size, cudaMemcpyHostToDevice);


    // Start monitoring
    nvmlDevice_t device;
    powerMeasurements_t powerMeasurements;
    powerMeasurements.stop = false;
    powerMeasurements.gpu_id = GPU_ID;
    powerMeasurements.nvmlDevice = &device;

    powerMeasurements.timeArray = std::vector<uint64_t>();
    powerMeasurements.powerArray = std::vector<int>();
    powerMeasurements.tempArray = std::vector<int>();
    powerMeasurements.clockArray = std::vector<int>();
    pthread_t thread_id = start_monitor(&powerMeasurements); // start monitoring

    // wait 5s
    usleep(5000000);

    // Invoke kernel
    for (int i = 0; i < N_KERNEL_ITERATIONS; i++)
    {
        VecAdd<<<N_BLOCKS, THREADS_PER_BLOCK>>>(d_A, d_B, d_C);
        cudaDeviceSynchronize();
    }

    // wait 5s
    usleep(5000000);

    // Stop monitoring
    stop_monitor(thread_id, &powerMeasurements); // stop monitoring
    printf("Results:\n");                        // print results
    print_results(&powerMeasurements);           // print results

    cudaError_t err = cudaSuccess;

    // Copy result from device memory to host memory
    // h_B contains the result in host memory
    err = cudaMemcpy(h_A, d_A, size, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess)
    {
        fprintf(stderr, "Failed to copy vector A from device to host (error code %s)!\n", cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
    err = cudaMemcpy(h_B, d_B, size, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess)
    {
        fprintf(stderr, "Failed to copy vector B from device to host (error code %s)!\n", cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
    err = cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess)
    {
        fprintf(stderr, "Failed to copy vector C from device to host (error code %s)!\n", cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }

    for (uint64_t i = 0; i< N; i++)
    {
        if (h_C[i] != h_A[i] + h_B[i])
        {
            printf("Error at index %lu: %lu != %lu + %lu\n", i, h_C[i], h_A[i], h_B[i]);
            break;
        }
    }

    // printf("A[0] = %llu\n", h_A[0]);
    // printf("B[0] = %llu\n", h_B[0]);
    // printf("C[0] = %llu\n", h_C[0]);

    // Free device memory
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    // Free host memory
    free(h_A);
    free(h_B);
    free(h_C);

    cudaDeviceReset();
    return 0;
}