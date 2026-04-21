#include <stdio.h>
#include <stdint.h>
#include <stdio.h>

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

#define N (uint64_t)((uint64_t)N_BLOCKS * (uint64_t)SIZE_N / sizeof(uint64_t))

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
    printf("Total table size: %lu elements (%lu bytes)\n", (uint64_t)N, (uint64_t)N * sizeof(uint64_t));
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
    cudaFuncSetAttribute(load_data, cudaFuncAttributePreferredSharedMemoryCarveout, 0);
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
    uint64_t total_tabsize = N_bytes + sizeof(uint64_t); // +1 to store the chase offset
    uint64_t *h_a = (uint64_t *)malloc(total_tabsize);
    if (h_a == NULL)
    {
        printf("malloc of size %lu failed!\n", total_tabsize);
        return 1;
    }

    /* allocate arrays on GPU */
    uint64_t *d_a;
    cudaError_t error_id;
    error_id = cudaMalloc((void **)&d_a, total_tabsize);
    if (error_id != cudaSuccess)
    {
        printf("%s\n", cudaGetErrorString(error_id));
    }
#if MEASURE_LATENCY
    uint64_t *d_latency;
    error_id = cudaMalloc((void **)&d_latency, sizeof(uint64_t));
    if (error_id != cudaSuccess)
    {
        printf("%s\n", cudaGetErrorString(error_id));
    }
#endif

#if VERBOSE
    printf("Total table size: %lu elements (%lu bytes)\n", (uint64_t)N, (uint64_t)N * sizeof(uint64_t));
#endif

    /* CPU element initialization with fine-grained p-chase. */
    size_t subtabSize = SIZE_N / sizeof(uint64_t); // in number of elements

#if VERBOSE
    printf("Thread subtable size: %lu elements (%d bytes)\n", subtabSize, SIZE_N);
#endif

    // Store the chase offset
    h_a[(uint64_t)N] = 1;

    for (uint64_t i = 0; i < (uint64_t)N; i++)
    {
        h_a[i] = ((uint64_t)(d_a + (((i + STRIDE_SIZE) % subtabSize) + ((i / subtabSize) * subtabSize)))) - h_a[(uint64_t)N]; // -1 to add the chase offset in the kernel
    }

    /* copy array elements from CPU to GPU */
    error_id = cudaMemcpy(d_a, h_a, total_tabsize, cudaMemcpyHostToDevice);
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

    for (uint32_t i = 0; i < N_KERNEL_ITERATIONS; i++)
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
    uint64_t *start_addr = my_array + tid + (bid * SIZE_N / sizeof(uint64_t));
    //printf("%d,%lu\n", tid, (uint64_t)start_addr);
    uint64_t chase_offset = my_array[(uint64_t)N]; // Prevent to be computed at compile time
    if (chase_offset != 1) {
        printf("Error: chase_offset is not 1\n");
        return;
    }
    //printf("\nmy load offset: %lu start_addr: %lu\n", chase_offset, (uint64_t)start_addr);
    //printf("n accesses: %lu\n", SIZE_N/(STRIDE_SIZE*sizeof(uint64_t)));
    

    //printf("\nThread %d: [ %lu ; %lu]\n", tid, (uint64_t)start_addr, ((uint64_t)start_addr) + SIZE_N);

   // uint64_t *chase_start = (uint64_t *)(((uint64_t)start_addr) - 1);
   //printf("chase_offset: %lu\n", chase_offset);

/*
    uint64_t *chase = start_addr;
    //printf("chase: %lu\n", (uint64_t) chase);
    chase = ( uint64_t *)(((uint64_t) chase) - 1);
    //printf("chase: %lu\n", (uint64_t) chase);

    uint64_t it = 0;
    do {
        chase = (uint64_t *)(((uint64_t)chase) + chase_offset);
        chase = (uint64_t *) *chase;
        it++;
    } while (chase != start_addr);
    //printf("lu: %lu\n", it);

    it = 0;
    uint32_t k = 0;
    do {
        chase = start_addr;
        chase = ( uint64_t *)(((uint64_t) chase) - 1);
        do {
            chase = (uint64_t *)(((uint64_t)chase) + chase_offset);
            chase = (uint64_t *) *chase;
            chase = (uint64_t *)(((uint64_t)chase) + chase_offset);
            chase = (uint64_t *) *chase;
            chase = (uint64_t *)(((uint64_t)chase) + chase_offset);
            chase = (uint64_t *) *chase;
            chase = (uint64_t *)(((uint64_t)chase) + chase_offset);
            chase = (uint64_t *) *chase;
            chase = (uint64_t *)(((uint64_t)chase) + chase_offset);
            chase = (uint64_t *) *chase;
            chase = (uint64_t *)(((uint64_t)chase) + chase_offset);
            chase = (uint64_t *) *chase;
            chase = (uint64_t *)(((uint64_t)chase) + chase_offset);
            chase = (uint64_t *) *chase;
            chase = (uint64_t *)(((uint64_t)chase) + chase_offset);
            chase = (uint64_t *) *chase;

            chase = (uint64_t *)(((uint64_t)chase) + chase_offset);
            chase = (uint64_t *) *chase;
            chase = (uint64_t *)(((uint64_t)chase) + chase_offset);
            chase = (uint64_t *) *chase;
            chase = (uint64_t *)(((uint64_t)chase) + chase_offset);
            chase = (uint64_t *) *chase;
            chase = (uint64_t *)(((uint64_t)chase) + chase_offset);
            chase = (uint64_t *) *chase;
            chase = (uint64_t *)(((uint64_t)chase) + chase_offset);
            chase = (uint64_t *) *chase;
            chase = (uint64_t *)(((uint64_t)chase) + chase_offset);
            chase = (uint64_t *) *chase;
            chase = (uint64_t *)(((uint64_t)chase) + chase_offset);
            chase = (uint64_t *) *chase;
            chase = (uint64_t *)(((uint64_t)chase) + chase_offset);
            chase = (uint64_t *) *chase;
            it++;
        } while (chase != start_addr);
        k++;
        //printf("2lu: %lu\n", it);
    } while (k < REPEAT_SECOND_LOOP);
    printf("3lu: %lu\n", it);

    return;
*/

    asm volatile(
        "\n{\n"
        ".reg .pred %p;\n"
        ".reg .u64 %tmp;\n"
        ".reg .u64 %offset_start;\n"
        ".reg .u64 %toadd;\n"
        "mov.u64 %tmp, %0;\n" // get offset Start address
        "mov.u64 %toadd, %1;\n" // Chase offset
        "add.s64 %tmp, %tmp, -1;\n" // Start address - 1
        "mov.u64 %offset_start, %tmp;\n" // Store start address

        "\n$warmup_loop:\n"
        "add.u64 %tmp, %tmp, %toadd;\n" // Add chase offset
        LD_PTX " %tmp, [%tmp];\n" // Load data
        "setp.ne.u64 %p, %tmp, %offset_start;\n" // Stop when next address to load is start address
        "@%p bra $warmup_loop;\n"
        "bar.sync 0;\n" // arrive, wait for others to arrive

#if LOAD_2
        ".reg .u32 %k;\n"             // Count second loop iterations
        "mov.u32 %k, 0;\n"

#if MEASURE_LATENCY
        ".reg .u64 %start;\n"
        ".reg .u64 %stop;\n"
        "mov.u64 %start, %clock64;\n"
#endif
        "\n$repeat:\n"
        "mov.u64 %tmp, %0;\n" // get Start address
        "add.s64 %tmp, %tmp, -1;\n" // set Start address - 1

        "\n$start:\n"
        "add.u64 %tmp, %tmp, %toadd;\n"
        LD_PTX " %tmp, [%tmp];\n"
        "add.u64 %tmp, %tmp, %toadd;\n"
        LD_PTX " %tmp, [%tmp];\n"
        "add.u64 %tmp, %tmp, %toadd;\n"
        LD_PTX " %tmp, [%tmp];\n"
        "add.u64 %tmp, %tmp, %toadd;\n"
        LD_PTX " %tmp, [%tmp];\n"
        "add.u64 %tmp, %tmp, %toadd;\n"
        LD_PTX " %tmp, [%tmp];\n"
        "add.u64 %tmp, %tmp, %toadd;\n"
        LD_PTX " %tmp, [%tmp];\n"
        "add.u64 %tmp, %tmp, %toadd;\n"
        LD_PTX " %tmp, [%tmp];\n"
        "add.u64 %tmp, %tmp, %toadd;\n"
        LD_PTX " %tmp, [%tmp];\n"

        "add.u64 %tmp, %tmp, %toadd;\n"
        LD_PTX " %tmp, [%tmp];\n"
        "add.u64 %tmp, %tmp, %toadd;\n"
        LD_PTX " %tmp, [%tmp];\n"
        "add.u64 %tmp, %tmp, %toadd;\n"
        LD_PTX " %tmp, [%tmp];\n"
        "add.u64 %tmp, %tmp, %toadd;\n"
        LD_PTX " %tmp, [%tmp];\n"
        "add.u64 %tmp, %tmp, %toadd;\n"
        LD_PTX " %tmp, [%tmp];\n"
        "add.u64 %tmp, %tmp, %toadd;\n"
        LD_PTX " %tmp, [%tmp];\n"
        "add.u64 %tmp, %tmp, %toadd;\n"
        LD_PTX " %tmp, [%tmp];\n"
        "add.u64 %tmp, %tmp, %toadd;\n"
        LD_PTX " %tmp, [%tmp];\n"
        "bar.sync 0;\n" // arrive, wait for others to arrive
        "setp.ne.u64 %p, %tmp, %offset_start;\n" // Stop when next address to load is start address
        "@%p bra $start;\n"
        "add.u32 %k, %k, 1;\n"
#if MEASURE_LATENCY
        "setp.lt.u32 %p, %k, %3;\n"   // Stop if loop counter is equal to REPEAT_SECOND_LOOP
#else
        "setp.lt.u32 %p, %k, %2;\n"  // Stop if loop counter is equal to REPEAT_SECOND_LOOP
#endif
        "@%p bra $repeat;\n"

#if MEASURE_LATENCY
        "mov.u64 %stop, %clock64;\n"
        "sub.u64 %stop, %stop, %start;\n"
        "st.global.u64 [%2], %stop;\n"
#endif
#endif
        "}" : "+l"(start_addr), "+l"(chase_offset)
#if MEASURE_LATENCY
        , "+l"(latency)
#endif
        : "n"(REPEAT_SECOND_LOOP));// : "memory");
}
