#include <stdio.h>
#include <stdint.h>
#include <stdio.h>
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

#define N (N_BLOCKS * THREADS_PER_BLOCK * ((uint64_t) ((SIZE_N) / (sizeof(uint64_t)))))

/*
 * If defined, perform a second load round
 */
#ifndef LOAD_2
#define LOAD_2 0
#endif

/*
 * Number of iterations of the second write round
 */
#ifndef REPEAT_SECOND_LOOP
#define REPEAT_SECOND_LOOP 1
#endif

/*
 * Select caching options
 *   1: cache enabled at L1 and L2
 *   2: cache enabled only at L2,
 *   others: disable both L1 and L2 caching
 */
#ifndef STORE_FROM
#define STORE_FROM 1
#endif
#if STORE_FROM == 1
#define ST_PTX " st.global.u64" // " st.global.wb.u64"
#elif STORE_FROM == 2
#define ST_PTX " st.global.cg.u64"
#else
#define ST_PTX " st.global.wt.u64"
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

__global__ void store_data(uint64_t *my_array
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
    cudaFuncSetAttribute(store_data, cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    cudaDeviceSetLimit(cudaLimitMaxL2FetchGranularity, 32);
    cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);

    // Get shared memory carveout to check
    cudaFuncAttributes attr;
    cudaFuncGetAttributes(&attr, store_data);
#if VERBOSE
    printf("Shared memory carveout: %lu\n", attr.sharedSizeBytes);
#endif

    /* allocate arrays on CPU */
    uint64_t *h_a = (uint64_t *)malloc(sizeof(uint64_t) * (N));
    if (h_a == NULL)
    {
        printf("malloc of size %lu failed!\n", sizeof(uint64_t) * (N));
        return 1;
    }
    memset(h_a, 0, sizeof(uint64_t) * (N));

    /* allocate arrays on GPU */
    uint64_t *d_a, *d_latency;
    cudaError_t error_id;
    error_id = cudaMalloc((void **)&d_a, sizeof(uint64_t) * (N));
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
    size_t subtabSize = SIZE_N / sizeof(uint64_t);
    
#if VERBOSE
    printf("Thread subtable size: %lu elements (%d bytes)\n", subtabSize, SIZE_N);
#endif

    for (uint64_t i = 0; i < N; i++)
    {
        h_a[i] = (uint64_t)(d_a + ((i + STRIDE_SIZE) % subtabSize + (i / subtabSize) * subtabSize));
    }
    h_a[N-1] = STRIDE_SIZE * sizeof(uint64_t);

    /* copy array elements from CPU to GPU */
    error_id = cudaMemcpy(d_a, h_a, sizeof(uint64_t) * N, cudaMemcpyHostToDevice);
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

    for (uint64_t i=0; i<N; i+=STRIDE_SIZE)
    {
        assert(h_a[i] != 1);
    }

    for (int i = 0; i < N_KERNEL_ITERATIONS; i++)
    {
        store_data<<<Dg, Db>>>(d_a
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
    cudaMemcpy(h_a, d_a, sizeof(uint64_t) * (N), cudaMemcpyDeviceToHost);

    printf("Results:\n");
    int res = 5;
    /* Ensure data has correctly been modified */
    for (uint64_t i=0; res && (i<N); i+=STRIDE_SIZE)
    {
        //if (h_a[i]-((u_int64_t)h_a) != i*sizeof(uint64_t))
        if (h_a[i] != ((uint64_t)(&d_a[i])))
        {
            printf("Error at index %lu: o:%lu, t:%lu\n", i, h_a[i], ((uint64_t)(&d_a[i])));
            res--;
        }
    }

    /* free memory on GPU */
    cudaFree(d_a);

    /*free memory on CPU */
    free(h_a);

    cudaDeviceReset();

    cudaProfilerStop();

#if MONITOR
    // Stop monitoring
    stop_monitor(thread_id, &powerMeasurements); // stop monitoring
    printf("Results:\n");                        // print results
    print_results(&powerMeasurements);           // print results
#endif

    return 0;
}

__global__ void store_data(uint64_t *my_array
#if MEASURE_LATENCY
    , uint64_t *latency
#endif
)
{
    // Get thread ID
    uint64_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    // Compute start address of the subtable for this thread
    uint64_t *start_addr = my_array + (tid * SIZE_N / sizeof(uint64_t));
    uint64_t *end_addr = start_addr + (SIZE_N / sizeof(uint64_t));
    uint64_t stride = my_array[N-1];

    asm volatile(
        "\n{\n"
        ".reg .pred %p;\n"
        ".reg .u64 %tmp;\n"
        ".reg .u64 %addr;\n"

        ".reg .u32 %nloop2;\n"
        ".reg .u64 %offset;\n"
        ".reg .u64 %tostore;\n"
#if MEASURE_LATENCY
        ".reg .u64 %start;\n"
        ".reg .u64 %stop;\n"
        "mov.u64 %nloop2, %4;\n"
        "mov.u64 %offset, %3;\n"
#else
        "mov.u32 %nloop2, %3;\n"
        "mov.u64 %offset, %2;\n"
#endif
        "mov.u64 %addr, %0;\n\n"
/*
        "$warmup_loop:\n"
        "st.global.u64 [%addr], %addr;\n"
        "add.u64 %addr, %addr, %offset;\n"
        "setp.lt.u64 %p, %addr, %1;\n" // Stop when next address to load is start address
        "@%p bra $warmup_loop;\n"
*/
#if LOAD_2
        ".reg .u32 %k;\n"             // Count second loop iterations
        "mov.u32 %k, 0;\n"
#if MEASURE_LATENCY
        "mov.u64 %start, %clock64;\n"
#endif
        "\n$loop2:\n"
        "mov.u64 %addr, %0;\n\n"
        "$start:\n"

        //"add.u64 %tostore, %addr, %addr;\n"
        "st.volatile.u64 [%addr], %addr;\n"
        "add.u64 %addr, %addr, %offset ;\n"

        "setp.lt.u64 %p, %addr, %1;\n" // Stop when next address to load is start address
        "@%p bra $start;\n"
        "add.u32 %k, %k, 1;\n"
        "setp.lt.u32 %p, %k, %nloop2;\n"   // Stop if loop counter is equal to REPEAT_SECOND_LOOP
        "@%p bra $loop2;\n"

#if MEASURE_LATENCY
        "mov.u64 %stop, %clock64;\n"
        "sub.u64 %stop, %stop, %start;\n"
        "st.global.u64 [%1], %stop;\n"
#endif
#endif

        "}" : "+l"(start_addr), "+l"(end_addr)
#if MEASURE_LATENCY
        , "+l"(latency)
#endif
        , "+l"(stride) : "n"(REPEAT_SECOND_LOOP));
}
