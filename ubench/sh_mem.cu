#include <stdio.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>
#include <random>
#include <algorithm>
#include <list>
#include <assert.h>

#include "cuda_runtime.h"
#include "cuda_profiler_api.h"
#include "monitor.h"

/*
 * ID of the GPU device to use
 */
#ifndef GPU_ID
#define GPU_ID 0
#endif

/*
 * Size in Byte of data to allocate on GPU
 */
#ifndef SIZE_N
#define SIZE_N 1024
#endif

#define N N_BLOCKS * SIZE_N / sizeof(uint64_t)

/*
 * If defined, perform a second load round
 */
#ifndef LOAD_2
#define LOAD_2 0
#endif

/*
 * Number of iterations of the second load round
 */
#ifndef REPEAT_SECOND_LOOP
#define REPEAT_SECOND_LOOP 1
#endif

/*
 * Select caching options
 *   1: cahe enabled at L1 and L2
 *   2: cahe enabled only at L2,
 *   others: disable both L1 and L2 caching
 */
#ifndef LOAD_FROM
#define LOAD_FROM 1
#endif
#if LOAD_FROM == 1
#define LD_PTX " ld.global.ca.u64"
#elif LOAD_FROM == 2
#define LD_PTX " ld.global.cg.u64"
#else
#define LD_PTX " ld.global.cv.u64"
#endif

/*
 * Stride size between accesses (in number of elements)
 */
#ifndef STRIDE_SIZE
#define STRIDE_SIZE 4
#endif

/*
 * Number of kernel launches
 */
#ifndef N_KERNEL_ITERATIONS
#define N_KERNEL_ITERATIONS 1
#endif

#ifndef N_BLOCKS
#define N_BLOCKS 1
#endif

#ifndef THREADS_PER_BLOCK
#define THREADS_PER_BLOCK 1
#endif

#ifndef RANDOM_ACCESS
#define RANDOM_ACCESS 0
#endif

#ifndef VERBOSE
#define VERBOSE 0
#endif

#ifndef DELAY_US
#define DELAY_US 5000000
#endif

#ifndef MONITOR
#define MONITOR 1
#endif

/*
 * If defined, measure latency (in clock cycles) of the second loop
 */
#ifndef MEASURE_LATENCY
#define MEASURE_LATENCY 0 // 1 to get latency measurements
#endif

__global__ void load_data(uint64_t *my_array
#if MEASURE_LATENCY
    , uint64_t *latency
#endif
);

int main()
{
    static_assert(STRIDE_SIZE >= THREADS_PER_BLOCK, "Stride size must be more than the number of threads per block");

    cudaSetDevice(GPU_ID);

#if VERBOSE
    printf("Total threads: %d (%d blocks of %d threads)\n",
        N_BLOCKS * THREADS_PER_BLOCK, N_BLOCKS, THREADS_PER_BLOCK);
    printf("Total table size: %lu elements (%lu bytes)\n", N, N * sizeof(uint64_t));
#endif

    cudaDeviceReset();

    // Start monitoring
#if MONITOR
    nvmlDevice_t device;
    powerMeasurements_t powerMeasurements;
    powerMeasurements.nvmlDevice = &device;
    powerMeasurements.gpu_id = GPU_ID;
    powerMeasurements.stop = false;

    pthread_t thread_id = start_monitor(&powerMeasurements); // start monitoring
#endif
    usleep(DELAY_US);
    // Set shared memory carveout to 0
    cudaFuncSetAttribute(load_data, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaDeviceSetLimit(cudaLimitMaxL2FetchGranularity, 32);
    cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);

    // Get shared memory carveout to check
    cudaFuncAttributes attr;
    cudaFuncGetAttributes(&attr, load_data);
#if VERBOSE
    printf("Shared memory carveout: %lu\n", attr.sharedSizeBytes);
#endif

    /* allocate arrays on CPU */
    uint64_t N_bytes = (uint64_t)N * sizeof(uint64_t);
    uint64_t *h_a = (uint64_t *)malloc(N_bytes);
    if (h_a == NULL)
    {
        printf("malloc of size %lu failed!\n", N_bytes);
        return 1;
    }

    /* allocate arrays on GPU */
    uint64_t *d_a, *d_latency;
    cudaError_t error_id;
    error_id = cudaMalloc((void **)&d_a, N_bytes);
    if (error_id != cudaSuccess)
    {
        printf("%s\n", cudaGetErrorString(error_id));
    }
    error_id = cudaMalloc((void **)&d_latency, sizeof(uint64_t));
    if (error_id != cudaSuccess)
    {
        printf("%s\n", cudaGetErrorString(error_id));
    }

#if VERBOSE
    printf("Total table size: %lu elements (%lu bytes)\n", N, N * sizeof(uint64_t));
#endif
    /* CPU element initialization with fine-grained p-chase. */
    size_t subtabSize = SIZE_N / sizeof(uint64_t); // in number of elements

#if VERBOSE
    printf("Thread subtable size: %lu elements (%d bytes)\n", subtabSize, SIZE_N);
#endif

#if RANDOM_ACCESS
    // Randomize access pattern inside a subtable
    uint64_t n_steps = subtabSize / STRIDE_SIZE; // Number of steps per subtable
    printf("Number of steps per subtab: %lu\n", n_steps);
    uint64_t *start_addr = NULL; // Start address of the subtable
    // Initialize the table with the randomized indices
    uint64_t steps_taken = 0; // Number of steps taken in the subtable
    // uint64_t indices[n_steps]; // Array of indices
    // uint64_t visited[n_steps] = {0}; // Array of visited indices
    // std::list<uint64_t> subtab_addrs((size_t)n_steps); // List of subtable addresses
    // std::list<uint64_t>::iterator subtab_it = subtab_addrs.begin();
    uint64_t subtab_addrs[n_steps] = {0}; // Array of shuffled subtable addresses
    uint64_t shuffled_subtab_addrs[n_steps] = {0}; // Array of shuffled subtable addresses
    std::list<uint64_t> indices((size_t)n_steps); // List of indices
    auto indices_it = indices.begin();
    bool test = false;
    srand(time(NULL));
    for (uint64_t i = 0; i < (uint64_t)N; i++)
    {
        // If the address is the start of a subtable
        if (i % subtabSize == 0)
        {
            // Get start address
            start_addr = d_a + (i / subtabSize) * (SIZE_N / sizeof(uint64_t));
            // Initialize subtable addresses
            // subtab_addrs.clear();
            indices.clear();
            // subtab_addrs.begin();
            indices.begin();
            for (uint64_t j = 0; j < n_steps; j++) subtab_addrs[j] = (uint64_t)(start_addr + (j*STRIDE_SIZE));
            for (uint64_t j = 0; j < n_steps; j++) shuffled_subtab_addrs[j] = 0;
            for (uint64_t j = 0; j < n_steps; j++) indices.push_back(j);
            if (VERBOSE && test) {
                printf("Start subtable address array:\n");
                for (uint64_t j = 0; j < n_steps; j++) {
                    printf("[%lu]: %lu\n", j, subtab_addrs[j]);
                }
                printf("Start shuffle subtable address array:\n");
                for (uint64_t j = 0; j < n_steps; j++) {
                    printf("[%lu]: %lu\n", j, shuffled_subtab_addrs[j]);
                }
                printf("Start indices list:\n");
                uint64_t count = 0;
                for (auto it = indices.begin(); it != indices.end(); it++) {
                    printf("[%lu]: %lu\n", count, *it);
                    count++;
                }
            }
            // for (uint64_t j = 0; j < n_steps; j++) subtab_addrs[j] = (uint64_t)(start_addr + (j*STRIDE_SIZE));

            // Initialize indices array
            // for (uint64_t j = 0; j < n_steps; j++) indices[j] = (j + 1) % n_steps;

            uint64_t previous_index = 0;
            for (uint64_t j = 0; j < n_steps-1; j++) {
                // choose a random address in subtab_addrs (except the first one)
                uint64_t random_index = (uint64_t) ((rand() % (indices.size()-1)) + 1);
                indices_it = indices.begin();
                std::advance(indices_it, random_index);
                uint64_t k = *indices_it; // Get the random index value

                // Get the address at index k (from subtab_addrs)
                // subtab_it = subtab_addrs.begin();
                // std::advance(subtab_it, k);

                if (VERBOSE && test) {
                    if (random_index == 0) {
                        printf("[ERROR] Random index is 0!\n");
                free(h_a);
                cudaFree(d_a);
                        return 1;
                    }
                    printf("it%lu: %lu -> %lu (size: %lu) [%lu]\n", j, random_index, k, indices.size(), subtab_addrs[k]);
                }

                if (subtab_addrs[k] == (uint64_t)(start_addr)) {
                    printf("[ERROR] Random address is the start address!\n");
                free(h_a);
                cudaFree(d_a);
                    return 1;
                }

                // Add the address to shuffled_subtab_addrs
                shuffled_subtab_addrs[previous_index] = subtab_addrs[k];
                previous_index = k;

                // Remove the address from subtab_addrs and indices
                // subtab_addrs.erase(subtab_it);
                indices.erase(indices_it);
            }
            if (indices.size() != 1) {
                printf("[ERROR] Indices list size is not equal to 1 (%lu)!\n", indices.size());
                free(h_a);
                cudaFree(d_a);
                return 1;
            }
            if (shuffled_subtab_addrs[previous_index] != 0) {
                printf("[ERROR] Last address is not 0!\n");
                for (uint64_t j = 0; j < n_steps; j++) {
                    printf("[%lu]: %lu\n", j, shuffled_subtab_addrs[j]);
                }
                free(h_a);
                cudaFree(d_a);
                return 1;
            }
            shuffled_subtab_addrs[previous_index] = (uint64_t)(start_addr);
            if (VERBOSE && test) {
                printf("End shuffle subtable address array:\n");
                for (uint64_t j = 0; j < n_steps; j++) {
                    printf("[%lu]: %lu -> %lu\n", j, subtab_addrs[j], shuffled_subtab_addrs[j]);
                }
                printf("End indices list:\n");
                uint64_t count = 0;
                for (auto it = indices.begin(); it != indices.end(); it++) {
                    printf("[%lu]: %lu\n", count, *it);
                    count++;
                }
            }
        }

        // if we are at a stride boundary
        if (i % STRIDE_SIZE == 0)
        {
            h_a[i] = shuffled_subtab_addrs[steps_taken];
            // Set the next address to load
            if (steps_taken == (n_steps - 1))
            {
                steps_taken = 0;
                test = false;
            }
            else
            {
                steps_taken++;
            }
        }
    }
#else
    for (uint64_t i = 0; i < (uint64_t)N; i++)
    {
        h_a[i] = (uint64_t)(d_a + (((i + STRIDE_SIZE) % subtabSize) + ((i / subtabSize) * subtabSize)));
    }
#endif

    /* copy array elements from CPU to GPU */
    error_id = cudaMemcpy(d_a, h_a, N_bytes, cudaMemcpyHostToDevice);
    if (error_id != cudaSuccess)
    {
        printf("%s\n", cudaGetErrorString(error_id));
    }

    cudaDeviceSynchronize();

    /* launch kernel */
    dim3 Db(THREADS_PER_BLOCK, 1, 1);
    dim3 Dg(N_BLOCKS, 1, 1);

    usleep(DELAY_US); // Sleep 5s to measure idle power
    cudaProfilerStart();

    for (int i = 0; i < N_KERNEL_ITERATIONS; i++)
    {
        load_data<<<Dg, Db>>>(d_a
#if MEASURE_LATENCY
                              , d_latency
#endif
        );
        cudaDeviceSynchronize();
    }

    usleep(DELAY_US); // Sleep 5s to measure idle power

#if MEASURE_LATENCY
    uint64_t ret_lat;
    cudaMemcpy(&ret_lat, d_latency, sizeof(uint64_t), cudaMemcpyDeviceToHost);
    printf("latency.sum clock %lu\n", ret_lat);
#endif

    error_id = cudaGetLastError();
    if (error_id != cudaSuccess)
    {
        printf("Error kernel is %s\n", cudaGetErrorString(error_id));
    }

    /* copy results from GPU to CPU */
    cudaDeviceSynchronize();

    /* free memory on GPU */
    cudaFree(d_a);

    /*free memory on CPU */
    free(h_a);

    cudaDeviceReset();

    cudaProfilerStop();

    usleep(DELAY_US);

#if MONITOR
    // Stop monitoring
    stop_monitor(thread_id, &powerMeasurements); // stop monitoring
    printf("Results:\n");                        // print results
    print_results(&powerMeasurements);           // print results
#endif
    return 0;
}

__global__ void load_data(uint64_t *my_array
#if MEASURE_LATENCY
    , uint64_t *latency
#endif
)
{
    // Get thread ID and block ID
    uint64_t tid = threadIdx.x;
    uint64_t bid = blockIdx.x;

    // Compute start address of the subtable for this thread
    uint64_t subtabSize = SIZE_N / sizeof(uint64_t); // in number of elements
    uint64_t *start_addr = my_array + (bid * subtabSize); //+ tid;

#if VERBOSE
    uint64_t *temp = start_addr;
    // if (tid == 0 && bid == 0)
    // {
    printf("b%lut%lu: start_addr: %lu\n", bid, tid, (uint64_t) start_addr);
        // temp = start_addr;
        // do {
        //     printf("%lu -> %lu\n", (uint64_t) temp, (uint64_t)(*temp));
        //     temp = (uint64_t*)(*temp);
        // } while (temp != start_addr || temp < (start_addr + subtabSize));
    // }
#endif

    // Move array to shared memory
    __shared__ uint64_t shared_array[SIZE_N / sizeof(uint64_t)];
    start_addr = shared_array; //+ (bid * SIZE_N / sizeof(uint64_t)); // + tid;
    for (uint64_t i = 0; i < subtabSize; i++)
    {
        shared_array[i] = (uint64_t)(start_addr + (((i + STRIDE_SIZE) % subtabSize) + ((i / subtabSize) * subtabSize)));
        // *temp = (uint64_t)(start_addr + (((i + STRIDE_SIZE) % subtabSize) + ((i / subtabSize) * subtabSize)));
        // temp = (uint64_t*)*temp;
    }
    __syncthreads();

    // Compute start address of the subtable for this thread
    start_addr = shared_array + tid; // + (bid * SIZE_N / sizeof(uint64_t));

#if VERBOSE
    // if (tid == 1 && bid == 0)
    // {
        printf("b%lut%lu: shared start_addr: %lu -> %lu\n", bid, tid, (uint64_t) start_addr, (uint64_t)(*start_addr));
        temp = start_addr;
        do {
            printf("b%lut%lu: %lu -> %lu\n", bid, tid, (uint64_t) temp, (uint64_t)(*temp));
            temp = (uint64_t*)(*temp);
        } while (temp != start_addr);
    // }

    printf("starting loop\n");
#endif

    asm volatile(
        "\n{\n"
        ".reg .pred %p;\n"
        ".reg .u64 %tmp;\n"
        "mov.u64 %tmp, %0;\n"

        "$warmup_loop:\n"
        "ld.u64 %tmp, [%tmp];\n"
        "setp.ne.u64 %p, %tmp, %0;\n" // Stop when next address to load is start address
        "@%p bra $warmup_loop;\n"
        // "bar.sync 0;\n" // arrive, wait for others to arrive

#if LOAD_2
        ".reg .u32 %k;\n"             // Count second loop iterations
        "mov.u32 %k, 0;\n"

#if MEASURE_LATENCY
        ".reg .u64 %start;\n"
        ".reg .u64 %stop;\n"
        "mov.u64 %start, %clock64;\n"
#endif
        "mov.u64 %tmp, %0;\n\n"

        "\n$start:\n"
        "ld.u64 %tmp, [%tmp];\n"
        "ld.u64 %tmp, [%tmp];\n"
        "ld.u64 %tmp, [%tmp];\n"
        "ld.u64 %tmp, [%tmp];\n"
        "ld.u64 %tmp, [%tmp];\n"
        "ld.u64 %tmp, [%tmp];\n"
        "ld.u64 %tmp, [%tmp];\n"
        "ld.u64 %tmp, [%tmp];\n"

        "ld.u64 %tmp, [%tmp];\n"
        "ld.u64 %tmp, [%tmp];\n"
        "ld.u64 %tmp, [%tmp];\n"
        "ld.u64 %tmp, [%tmp];\n"
        "ld.u64 %tmp, [%tmp];\n"
        "ld.u64 %tmp, [%tmp];\n"
        "ld.u64 %tmp, [%tmp];\n"
        "ld.u64 %tmp, [%tmp];\n"
        "bar.sync 0;\n" // arrive, wait for others to arrive
        "setp.ne.u64 %p, %tmp, %0;\n" // Stop when next address to load is start address
        "@%p bra $start;\n"
        "add.u32 %k, %k, 1;\n"
#if MEASURE_LATENCY
        "setp.lt.u32 %p, %k, %2;\n"   // Stop if loop counter is equal to REPEAT_SECOND_LOOP
#else
        "setp.lt.u32 %p, %k, %1;\n"
#endif
        "@%p bra $start;\n"

#if MEASURE_LATENCY
        "mov.u64 %stop, %clock64;\n"
        "sub.u64 %stop, %stop, %start;\n"
        "st.global.u64 [%1], %stop;\n"
#endif
#endif
        "}" : "+l"(start_addr)
#if MEASURE_LATENCY
        , "+l"(latency)
#endif
        : "n"(REPEAT_SECOND_LOOP));
}
