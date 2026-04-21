#include <stdio.h>
#include <stdlib.h>
#include <vector>
#include <numeric>
#include <time.h>
#include <iostream>
#include <fstream>
#include <unistd.h>

#include <cuda_runtime.h>
#include <nvml.h>

#include <pthread.h>

#include "monitor.h"

// #define DELAY_MS 15
// #define DELAY_MS 0

#define NLOOPS 10000000

// Constants (depending on the GPU)
const int NUMBER_OF_SM = 1; // 1 SM
const int WARP_SIZE = 32;   // 32 threads per warp

// Kernel definition
__global__ void VecAdd(int *A, int *B, int *C)
{
    int idx = blockDim.x * blockDim.y + threadIdx.x;

    for (int i = 0; i < NLOOPS; i++)
    {
        C[idx] = A[idx] + B[idx];
    }
}

int main()
{

    // Kernel invocation parameters
    int blocksPerGrid = NUMBER_OF_SM * 4;    // 2 blocks per SM (160 blocks)
    int threadsPerBlock = WARP_SIZE * 8;     // 8 warps per block (256 threads)
    int T = threadsPerBlock * blocksPerGrid; // total number of threads (40960)

    // Size of vectors
    size_t size = T * sizeof(int);

    // Allocate input vectors h_A and h_B in host memory
    int *h_A = (int *)malloc(size);
    int *h_B = (int *)malloc(size);
    int *h_C = (int *)malloc(size);

    // Initialize input vectors
    for (int i = 0; i < T; i++)
    {
        h_A[i] = 255;
        h_B[i] = 255;
        h_C[i] = 255;
    }

    // Allocate vectors in device memory
    int *d_A;
    cudaMalloc(&d_A, size);
    int *d_B;
    cudaMalloc(&d_B, size);
    int *d_C;
    cudaMalloc(&d_C, size);

    // Copy vectors from host memory to device memory
    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_C, h_C, size, cudaMemcpyHostToDevice);

    // Start monitoring
    nvmlDevice_t device;
    powerMeasurements_t powerMeasurements;
    powerMeasurements.stop = false;
    powerMeasurements.nvmlDevice = &device;

    powerMeasurements.timeArray = std::vector<uint64_t>();
    powerMeasurements.powerArray = std::vector<int>();
    powerMeasurements.tempArray = std::vector<int>();
    powerMeasurements.clockArray = std::vector<int>();

    pthread_t thread_id = start_monitor(&powerMeasurements); // start monitoring

    // Invoke kernel
    for (int i = 0; i < 2; i++)
    {
        VecAdd<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C);
        cudaDeviceSynchronize();
        // wait 1s
        usleep(1000000);
    }

    // Stop monitoring
    stop_monitor(thread_id, &powerMeasurements); // stop monitoring
    printf("Results:\n");                        // print results
    // for (int i = 0; i < powerMeasurements.powerArray.size(); i++)
    // {
    //     printf("Power: %f W\n", powerMeasurements.powerArray[i]);
    // }
    print_results(&powerMeasurements); // print results

    // Copy result from device memory to host memory
    // h_B contains the result in host memory
    cudaMemcpy(h_A, d_A, size, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_B, d_B, size, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);

    // Free device memory
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    // Free host memory
    free(h_A);
    free(h_B);
    free(h_C);
}