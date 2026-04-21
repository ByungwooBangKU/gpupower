#include "monitor.h"

#define SENS_PERIOD_MS 4

uint64_t timeSinceEpochMillisec()
{
    using namespace std::chrono;
    return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

void print_results(powerMeasurements_t *powerMeasurements)
{
    // Print sampling stats
    printf("Samples: %lu\n", powerMeasurements->powerArray.size());
    float duration = powerMeasurements->timeArray.back() - powerMeasurements->timeArray.front();
    printf("Sampling rate: %f Hz\n", powerMeasurements->powerArray.size() / duration);
    printf("Duration: %f s\n", duration);

    // Print power consumption stats
    float sum = std::accumulate(powerMeasurements->powerArray.begin(), powerMeasurements->powerArray.end(), 0.0);
    float mean = sum / powerMeasurements->powerArray.size();
    printf("Mean Power Consumption: %f W\n", mean / 1000);
    float energy = (sum / powerMeasurements->powerArray.size()) * duration;
    printf("Energy Consumption: %f J\n", energy / 1000);

    // Write power consumption to file
    FILE *fp;
    char filename[100];
    sprintf(filename, "power_%d.log", powerMeasurements->gpu_id);
    fp = fopen(filename, "w");

    fprintf(fp, "Time (s),Power (mW),Temperature(°C),GPU clock speed (MHz)\n");
    for (unsigned int i = 0; i < powerMeasurements->powerArray.size(); i++)
    {
        fprintf(fp, "%f,%d,%d,%d\n",
            (powerMeasurements->timeArray[i] - powerMeasurements->timeArray[0])/ (float)1000,
            powerMeasurements->powerArray[i],
            powerMeasurements->tempArray[i],
            powerMeasurements->clockArray[i]);
    }
    fclose(fp);
    sleep(1);
}

// Start monitoring
pthread_t start_monitor(powerMeasurements_t *powerMeasurements)
{
    nvmlReturn_t result;

    // Initialize NVML library
    result = nvmlInit();
    if (NVML_SUCCESS != result)
    {
        printf("Failed to initialize NVML: %s\n", nvmlErrorString(result));
        exit(1);
    }

    // Get device handle
    result = nvmlDeviceGetHandleByIndex(powerMeasurements->gpu_id, powerMeasurements->nvmlDevice);
    if (NVML_SUCCESS != result)
    {
        printf("Failed to get handle for device 0: %s\n", nvmlErrorString(result));
        exit(1);
    }

    // Show device name
    char name[NVML_DEVICE_NAME_BUFFER_SIZE];
    result = nvmlDeviceGetName(*(powerMeasurements->nvmlDevice), name, NVML_DEVICE_NAME_BUFFER_SIZE);
    if (result != NVML_SUCCESS)
    {
        printf("Failed to get device name: %s\n", nvmlErrorString(result));
        exit(1);
    }
    else
    {
        printf("Device name: %s\n", name);
    }
    
    // Create monitoring thread
    pthread_t thread_id;
    int ret;
    ret = pthread_create(&thread_id, NULL, monitor, powerMeasurements);
    if (ret != 0)
    {
        printf("Failed to create thread\n");
        exit(1);
    }
    else
    {
        printf("Created monitoring thread\n");
    }

    return thread_id;
}

// Stop monitoring
void stop_monitor(pthread_t thread_id, powerMeasurements_t *powerMeasurements)
{
    powerMeasurements->stop = true;
    pthread_join(thread_id, NULL);
    nvmlShutdown();
}

// Monitor thread
void *monitor(void *args)
{
    nvmlReturn_t result;
    powerMeasurements_t *powerMeasurements = (powerMeasurements_t *)args;
    // nvmlDevice_t *nvmlDevice = powerMeasurements->nvmlDevice;
    unsigned int power = 0;
    unsigned int temp = 0;
    unsigned int clockMHz = 0;

    unsigned int lastPower = 0;
    uint64_t lastWriteTime = 0;
    uint64_t time;

    printf("Monitoring thread started\n");
    while (!powerMeasurements->stop)
    {
        // Get power usage
        result = nvmlDeviceGetPowerUsage(*(powerMeasurements->nvmlDevice), &power);
        if (result != NVML_SUCCESS)
        {
            printf("len: %ld\n", powerMeasurements->powerArray.size());
            printf("Failed to get power usage: %s\n", nvmlErrorString(result));
            continue;
        }

        // Get temperature
        result = nvmlDeviceGetTemperature(*(powerMeasurements->nvmlDevice), NVML_TEMPERATURE_GPU, &temp);
        if (result != NVML_SUCCESS)
        {
            printf("Failed to get temperature: %s\n", nvmlErrorString(result));
            continue;
        }

        // Get clock speed
        result = nvmlDeviceGetClock(*(powerMeasurements->nvmlDevice), NVML_CLOCK_GRAPHICS, NVML_CLOCK_ID_CURRENT, &clockMHz);
        if (result != NVML_SUCCESS)
        {
            printf("Failed to get gpu clock speed: %s\n", nvmlErrorString(result));
            continue;
        }

        // Add to array (time, power, temperature, clock)
        time = timeSinceEpochMillisec();

        if ((lastPower != power)
            && ( (time-lastWriteTime) >= SENS_PERIOD_MS )
//            || (powerMeasurements->powerArray.size() == 0)
        )
        {
            // Add to array (power,  and time)
            powerMeasurements->powerArray.push_back(power);
            powerMeasurements->tempArray.push_back(temp);
            powerMeasurements->clockArray.push_back(clockMHz);
            powerMeasurements->timeArray.push_back(time);

            lastWriteTime = time;
            lastPower = power;
        }
        usleep((SENS_PERIOD_MS * 1000)/2);
    }

    pthread_exit(NULL);
}