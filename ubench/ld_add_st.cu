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

#define N (N_BLOCKS * THREADS_PER_BLOCK * ((uint64_t) ((SIZE_N) / (sizeof(uint64_t)))))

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

#ifndef STORE_FROM
#define STORE_FROM 1
#endif
#if STORE_FROM == 1
#define ST_PTX " st.global.wb.u64"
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
    cudaSetDevice(GPU_ID);

    printf("Total threads: %d (%d blocks of %d threads)\n",
        N_BLOCKS * THREADS_PER_BLOCK, N_BLOCKS, THREADS_PER_BLOCK);

    // Initialize a table of SIZE_N elements for each thread
    // const uint64_t N = N_BLOCKS * THREADS_PER_BLOCK * ((uint64_t) ((SIZE_N) / (sizeof(uint64_t))));
    printf("Total table size: %lu elements (%lu bytes)\n", N, N * sizeof(uint64_t));

    cudaDeviceReset();

    // Set shared memory carveout to 0
    cudaFuncSetAttribute(load_data, cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    cudaDeviceSetLimit(cudaLimitMaxL2FetchGranularity, 32);
    cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);

    // Get shared memory carveout to check
    cudaFuncAttributes attr;
    cudaFuncGetAttributes(&attr, load_data);
    printf("Shared memory carveout: %lu\n", attr.sharedSizeBytes);

    /* allocate arrays on CPU */
    uint64_t *h_a = (uint64_t *)malloc(sizeof(uint64_t) * (N) * 2);

    /* allocate arrays on GPU */
    cudaError_t error_id;
    uint64_t *d_a;
    error_id = cudaMalloc((void **)&d_a, sizeof(uint64_t) * (N) * 2);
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

    /* CPU element initialization with fine-grained p-chase. */
    size_t subtabSize = SIZE_N / sizeof(uint64_t);
    printf("Thread subtable size: %lu elements (%d bytes)\n", subtabSize, SIZE_N);
    for (uint64_t i = 0; i < N; i++)
    {
        h_a[i] = ((uint64_t)d_a) + sizeof(uint64_t) * ((i + STRIDE_SIZE) % N);
        if ((i+1) % subtabSize == 0)
        {
            h_a[i+1-STRIDE_SIZE] = (uint64_t)(d_a + (i / subtabSize) * (SIZE_N / sizeof(uint64_t)));
        }
        //printf("h_a[%lu] = %lu\n", i, h_a[i]);
        // h_a[i] = h_a[i] - 1;
        //printf("h_a[%lu] = %lu\n", i, h_a[i]);
    }
    h_a[N-1] = 1;

    /* copy array elements from CPU to GPU */
    error_id = cudaMemcpy(d_a, h_a, sizeof(uint64_t) * N * 2, cudaMemcpyHostToDevice);
    if (error_id != cudaSuccess)
    {
        printf("%s\n", cudaGetErrorString(error_id));
    }

    cudaDeviceSynchronize();

    /* launch kernel */
    dim3 Db(THREADS_PER_BLOCK, 1, 1);
    dim3 Dg(N_BLOCKS, 1, 1);

    // Start monitoring
    nvmlDevice_t device;
    powerMeasurements_t powerMeasurements;
    powerMeasurements.nvmlDevice = &device;
    powerMeasurements.gpu_id = GPU_ID;
    powerMeasurements.stop = false;
    pthread_t thread_id = start_monitor(&powerMeasurements); // start monitoring

    cudaProfilerStart();
    usleep(5000000); // Sleep 5s to measure idle power

    for (uint32_t i = 0; i < N_KERNEL_ITERATIONS; i++)
    {
        load_data<<<Dg, Db>>>(d_a
#if MEASURE_LATENCY
                              , d_latency
#endif
        );
        cudaDeviceSynchronize();
    }

    usleep(5000000); // Sleep 5s to measure idle power
    cudaProfilerStop();

    // Stop monitoring
    stop_monitor(thread_id, &powerMeasurements); // stop monitoring
    printf("Results:\n");                        // print results
    print_results(&powerMeasurements);           // print results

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

    int res = 1;
    /* Ensure data has correctly been modified */
    for (uint64_t i=0; res && (i<N); i+=STRIDE_SIZE)
    {
        //if (h_a[i]-((u_int64_t)h_a) != i*sizeof(uint64_t))
        if (h_a[i] == 0)
        {
            printf("Error at index %lu: %lu\n", i, h_a[i]);
            res = 0;
        }
    }

    /* free memory on GPU */
    cudaFree(d_a);

    /*free memory on CPU */
    free(h_a);

    cudaDeviceReset();
    return 0;
}

__global__ void load_data(uint64_t *my_array
#if MEASURE_LATENCY
    , uint64_t *latency
#endif
)
{
    // Get thread ID
    uint64_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    // Compute start address of the subtable for this thread
    uint64_t *start_addr = &my_array[0] + (tid * SIZE_N / sizeof(uint64_t));
    uint64_t chase_offset = my_array[N_BLOCKS * THREADS_PER_BLOCK * ((uint64_t) ((SIZE_N) / (sizeof(uint64_t)))) -1];
    uint64_t stride = chase_offset * sizeof(uint64_t);
    //printf("\nmy load offset: %lu\n", chase_offset);
    
    // Get address of the second table
    uint64_t *start_res = start_addr + N;

    /*
    //printf("\nThread %d: start_addr = %lu\n", tid, (uint64_t)start_addr);

    uint64_t *chase = start_addr;
    chase = (uint64_t *)(((uint64_t)chase) - 1);
    //printf("chase: %lu\n", (uint64_t)chase);
    do {
        chase = (uint64_t *)(((uint64_t)chase) + 1);
        chase = (uint64_t *)*chase;
        //printf("chase: %lu\n", (uint64_t)chase);
    } while (chase != start_addr);
    return;
    */

    asm volatile(
        "\n{\n"
        ".reg .pred %p;\n"
        ".reg .u64 %tmp;\n"
        ".reg .u64 %toadd;\n"
        ".reg .u64 %res_addr;\n"
        ".reg .u64 %start_addr;\n"
        ".reg .u64 %end;\n"
        ".reg .u64 %store_start;\n"
        ".reg .u32 %repeats;\n"
        ".reg .u64 %tot_size;\n"

        "mov.u64 %tmp, %0;\n"
        "mov.u64 %start_addr, %0;\n"
        "mov.u64 %end, %1;\n"
        "mov.u64 %store_start, %2;\n"
        "mov.u64 %toadd, %3;\n"

#if MEASURE_LATENCY
        "mov.u32 %repeats, %5;\n"
        "mov.u64 %tot_size, %6;\n"
#else
        "mov.u32 %repeats, %4;\n"
        "mov.u64 %tot_size, %5;\n"
#endif
        // "add.s64 %tmp, %tmp, -1;\n"

        "mov.u64 %res_addr, %store_start;\n"
        "\n$warmup_loop:\n"
        LD_PTX " %tmp, [%tmp];\n"
        "st.global.u64 [%res_addr], %res_addr;\n"
        "add.u64 %res_addr, %res_addr, %toadd;\n"
        "setp.ne.u64 %p, %tmp, %start_addr;\n" // Stop when next address to load is start address
        "@%p bra $warmup_loop;\n"

#if LOAD_2
        ".reg .u32 %k;\n"             // Count second loop iterations
        "mov.u32 %k, 0;\n"

#if MEASURE_LATENCY
        ".reg .u64 %start;\n"
        ".reg .u64 %stop;\n"
        "mov.u64 %start, %clock64;\n"
#endif

        "\n$repeat:\n"
        "mov.u64 %tmp, %start_addr;\n"
        "mov.u64 %res_addr, %store_start;\n"

        "\n$start:\n"
        LD_PTX " %tmp, [%tmp];\n"
        "st.global.u64 [%res_addr], %tmp;\n"
        "add.u64 %res_addr, %res_addr, %toadd;\n"
        LD_PTX " %tmp, [%tmp];\n"
        "st.global.u64 [%res_addr], %tmp;\n"
        "add.u64 %res_addr, %res_addr, %toadd;\n"
        LD_PTX " %tmp, [%tmp];\n"
        "st.global.u64 [%res_addr], %tmp;\n"
        "add.u64 %res_addr, %res_addr, %toadd;\n"
        LD_PTX " %tmp, [%tmp];\n"
        "st.global.u64 [%res_addr], %tmp;\n"
        "add.u64 %res_addr, %res_addr, %toadd;\n"
        LD_PTX " %tmp, [%tmp];\n"
        "st.global.u64 [%res_addr], %tmp;\n"
        "add.u64 %res_addr, %res_addr, %toadd;\n"
        LD_PTX " %tmp, [%tmp];\n"
        "st.global.u64 [%res_addr], %tmp;\n"
        "add.u64 %res_addr, %res_addr, %toadd;\n"
        LD_PTX " %tmp, [%tmp];\n"
        "st.global.u64 [%res_addr], %tmp;\n"
        "add.u64 %res_addr, %res_addr, %toadd;\n"
        LD_PTX " %tmp, [%tmp];\n"
        "st.global.u64 [%res_addr], %tmp;\n"
        "add.u64 %res_addr, %res_addr, %toadd;\n"

        LD_PTX " %tmp, [%tmp];\n"
        "st.global.u64 [%res_addr], %tmp;\n"
        "add.u64 %res_addr, %res_addr, %toadd;\n"
        LD_PTX " %tmp, [%tmp];\n"
        "st.global.u64 [%res_addr], %tmp;\n"
        "add.u64 %res_addr, %res_addr, %toadd;\n"
        LD_PTX " %tmp, [%tmp];\n"
        "st.global.u64 [%res_addr], %tmp;\n"
        "add.u64 %res_addr, %res_addr, %toadd;\n"
        LD_PTX " %tmp, [%tmp];\n"
        "st.global.u64 [%res_addr], %tmp;\n"
        "add.u64 %res_addr, %res_addr, %toadd;\n"
        LD_PTX " %tmp, [%tmp];\n"
        "st.global.u64 [%res_addr], %tmp;\n"
        "add.u64 %res_addr, %res_addr, %toadd;\n"
        LD_PTX " %tmp, [%tmp];\n"
        "st.global.u64 [%res_addr], %tmp;\n"
        "add.u64 %res_addr, %res_addr, %toadd;\n"
        LD_PTX " %tmp, [%tmp];\n"
        "st.global.u64 [%res_addr], %tmp;\n"
        "add.u64 %res_addr, %res_addr, %toadd;\n"
        LD_PTX " %tmp, [%tmp];\n"
        "st.global.u64 [%res_addr], %tmp;\n"
        "add.u64 %res_addr, %res_addr, %toadd;\n"
        "setp.ne.u64 %p, %tmp, %start_addr;\n" // Stop when next address to load is start address
        "@%p bra $start;\n"
        "add.u32 %k, %k, 1;\n"
        "setp.lt.u32 %p, %k, %repeats;\n"   // Stop if loop counter is equal to REPEAT_SECOND_LOOP
        "@%p bra $repeat;\n"

#if MEASURE_LATENCY
        "mov.u64 %stop, %clock64;\n"
        "sub.u64 %stop, %stop, %start;\n"
        "st.global.u64 [%4], %stop;\n"
#endif

#endif
        "}" : "+l"(start_addr), "+l"(chase_offset), "+l"(start_res), "+l"(stride)
#if MEASURE_LATENCY
        , "+l"(latency)
#endif
        : "n"(REPEAT_SECOND_LOOP), "n"(N) : "memory");
}
