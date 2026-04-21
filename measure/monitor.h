
#ifndef MONITOR_H
#define MONITOR_H
#include <stdio.h>
#include <stdlib.h>
#include <vector>
#include <chrono>

#include <numeric>
#include <time.h>
#include <iostream>
#include <fstream>
#include <unistd.h>

#include <cuda_runtime.h>
#include <nvml.h>

#include <pthread.h>

typedef struct
{
    bool stop = false;
    uint32_t gpu_id = 0;
    nvmlDevice_t *nvmlDevice = NULL;

    std::vector<uint64_t> timeArray;
    std::vector<int> powerArray;
    std::vector<int> tempArray;
    std::vector<int> clockArray;
} powerMeasurements_t;

pthread_t start_monitor(powerMeasurements_t *powerMeasurements);
void stop_monitor(pthread_t thread_id, powerMeasurements_t *powerMeasurements);
void *monitor(void *);
void print_results(powerMeasurements_t *powerMeasurements);

#endif