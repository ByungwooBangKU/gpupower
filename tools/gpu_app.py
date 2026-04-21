from typing import List, Union


class Device:
    class PerformanceLevel:
        def __init__(
            self, name, max_performance, metrics_names=None, metrics_weights=None
        ):
            """
            Parameters
            ----------
            name : str
                Name of the performance level
            max_performance : float
                Maximum performance of the performance level in GFLOP/s
            metrics_names : list of str
                List of the NCU metrics used to measure the achieved performance
            metrics_weights : list of float, optional
                List of weights for the metrics, by default None
            """
            self.name = name
            self.max_performance = max_performance  # in GFLOP/s
            self._metrics_names = metrics_names
            self._metrics_weights = metrics_weights

        @property
        def metrics_names(self):
            return self._metrics_names

        @metrics_names.setter
        def metrics_names(self, value):
            if not isinstance(value, list):
                raise TypeError("metrics_names must be a list")
            self._metrics_names = value

        @property
        def metrics_weights(self):
            if self._metrics_names is None:
                raise ValueError("metrics_names must be set before metrics_weights")
            if self._metrics_weights is None:
                return [1] * len(self._metrics_names)
            return self._metrics_weights

    class MemoryLevel:
        def __init__(self, name, max_bandwidth, metric_name=None):
            """
            Parameters
            ----------
            name : str
                Name of the memory level
            max_bandwidth : float
                Maximum bandwidth of the memory level in GB/s
            metric_name : str
                Name of the NCU metric used to measure the memory intensity
            """
            self.name = name
            self.max_bandwidth = max_bandwidth
            self._metric_name = metric_name

        @property
        def metric_name(self):
            return self._metric_name

        @metric_name.setter
        def metric_name(self, value):
            if not isinstance(value, str):
                raise TypeError("metric_name must be a string")
            self._metric_name = value

        def __str__(self) -> str:
            return f"{self.name} ({self.max_bandwidth} GB/s)"

    def __init__(
        self,
        device_name="v100",
        compute_capability="7.0",
        performance_levels=None,
        memory_levels=None,
    ):
        self.device_id = 0
        self.name = device_name
        self.compute_capability = compute_capability
        if performance_levels is None:
            performance_levels = []
        if memory_levels is None:
            memory_levels = []
        self.performance_levels = performance_levels
        self.memory_levels = memory_levels

    @property
    def performance_metrics(self):
        return [
            metric
            for level in self.performance_levels
            for metric in level.metrics_names
        ]

    @property
    def performance_metrics_weights(self):
        return [
            weight
            for level in self.performance_levels
            for weight in level.metrics_weights
        ]

    @property
    def memory_metrics(self):
        return [level.metric_name for level in self.memory_levels]

    @property
    def max_bandwidth(self):
        return max([level.max_bandwidth for level in self.memory_levels])

    @property
    def max_performance(self):
        return max([level.max_performance for level in self.performance_levels])


class Kernel:
    class Result:
        def __init__(self, name, unit, value):
            self.name = name
            self.unit = unit
            self.value = value

        def __str__(self) -> str:
            return f"{self.name} ({self.unit}): {self.value}"

    def __init__(self, index, name, context, stream, device):
        self.index = index
        self.name = name
        self.context = context
        self.stream = stream
        self.results = []
        self.date: str = None
        self.device = device
        self._duration = None

        self.grid_dims = None
        self.block_dims = None

    def add_result(self, name, unit, value):
        if "regex" in name:
            return
        if "cycle/" in unit:  # normalize to cycles/second
            if unit == "cycle/nsecond":
                norm_value = float(value) * 1e9
            elif unit == "cycle/usecond":
                norm_value = float(value) * 1e6
            elif unit == "cycle/msecond":
                norm_value = float(value) * 1e3
            elif unit == "cycle/second":
                norm_value = float(value)
            norm_unit = "cycle/second"
        elif "byte_per_second" in unit:
            norm_value = float(value)
            norm_unit = "byte_per_second"
        elif "second" in unit:  # normalize to seconds
            if unit == "second":
                norm_value = float(value)
            elif unit == "msecond":
                norm_value = float(value) / 1e3
            elif unit == "usecond":
                norm_value = float(value) / 1e6
            elif unit == "nsecond":
                norm_value = float(value) / 1e9
            norm_unit = "second"
        elif "byte_per_block" in unit:
            norm_value = float(value)
            norm_unit = "byte_per_block"
        elif "byte" in unit:  # normalize to bytes
            if unit == "byte":
                norm_value = float(value)
            elif unit == "Kbyte":
                norm_value = float(value) * 1024
            elif unit == "Mbyte":
                norm_value = float(value) * 1024 * 1024
            elif unit == "Gbyte":
                norm_value = float(value) * 1024 * 1024 * 1024
            norm_unit = "byte"
        else:  # convert to float
            try:
                norm_value = float(value)
            except ValueError:
                norm_value = value
            norm_unit = unit
        try:
            self.results.append(self.Result(name, norm_unit, norm_value))
        except UnboundLocalError as err:
            print(err)
            print(name, unit, value)
            exit(1)

    def __str__(self) -> str:
        return (
            f"Kernel #{self.index}: {self.name} ({len(self.results)} metrics measured)"
        )

    def get_result(self, name):
        """
        Get the result with the given name.
        """
        result = list(filter(lambda result: result.name == name, self.results))
        if len(result) > 1:
            raise ValueError(f"Multiple results with name {name} found.")
        if len(result) == 0:
            raise ValueError(f"No result with name {name} found.")
        if result is not None:
            return result[0]
        else:
            raise ValueError(f"No result with name {name} found.")

    @property
    def result_names(self):
        return [result.name for result in self.results]

    @property
    def metrics(self):
        return [result.name for result in self.results]

    @property
    def duration(self):
        return self._duration

    @duration.getter
    def duration(self):
        """Returns the kernel duration"""
        # TODO return or standardize the unit of time
        if self._duration is None:
            if "gpu__time_duration.sum" in self.result_names:
                self._duration = float(
                    list(
                        filter(
                            lambda result: result.name == "gpu__time_duration.sum",
                            self.results,
                        )
                    )[0].value
                )
            elif (
                "sm__cycles_elapsed.avg" in self.result_names
                and "sm__cycles_elapsed.avg.per_second" in self.result_names
            ):
                self._duration = float(
                    list(
                        filter(
                            lambda result: result.name == "sm__cycles_elapsed.avg",
                            self.results,
                        )
                    )[0].value
                ) / float(
                    list(
                        filter(
                            lambda result: result.name
                            == "sm__cycles_elapsed.avg.per_second",
                            self.results,
                        )
                    )[0].value
                )
        return self._duration

    @property
    def flop_count(self):
        """
        Returns the flop count of the kernel in FLOPs.
        """
        needed_metrics = self.device.performance_metrics
        metrics_weights = self.device.performance_metrics_weights

        # Compute flop count
        flop_count = 0
        zip_list = zip(needed_metrics, metrics_weights)
        for metric_name, weight in zip_list:
            # Check if metric is present
            if metric_name not in self.metrics:
                raise ValueError(
                    f"Metric {metric_name} not found in kernel {self.name}"
                )
            # Add metric value to flop count (weighted)
            flop_count += (
                float(
                    list(
                        filter(lambda result: result.name == metric_name, self.results)
                    )[0].value
                )
                * weight
            )
        return flop_count

    @property
    def memory_intensity(self):
        """
        Returns the memory intensity of the kernel in bytes.
        """
        if self.device is None:
            raise ValueError("Device not set for kernel")

        needed_metrics = self.device.memory_metrics

        # Compute memory accesses
        memory_intensity = {}  # dictionary to store the results
        for index, metric_name in enumerate(needed_metrics):
            # Check if metric is present
            if metric_name not in self.metrics:
                raise ValueError(
                    f"Metric {metric_name} not found in kernel {self.name}"
                )
            # Add metric value to memory intensity dict (in bytes)
            temp = list(
                filter(lambda result: metric_name == result.name, self.results)
            )[0]
            if temp.unit != "byte":
                raise ValueError(
                    f"Metric {metric_name} has unit {temp.unit} instead of byte"
                )
            memory_intensity[self.device.memory_levels[index].name] = float(temp.value)

        # dictionary with memory levels as keys and memory intensity in bytes as values
        return memory_intensity

    @property
    def arithmetic_intensity(self):
        """
        Returns the arithmetic intensity of the kernel in FLOPs/byte.
        """
        return {
            level: self.flop_count / value
            for level, value in self.memory_intensity.items()
        }

    @property
    def performance(self):
        """
        Returns the performance of the kernel in FLOPs/s.
        """
        if self.duration is None:
            raise ValueError(
                f"Duration not set for kernel {self.name}."
                "Kernel duration is required to compute performance."
            )
        return self.flop_count / self.duration


class Application:
    def __init__(self, name, devices):
        self.name = name
        self.devices = devices
        self.kernels: List[Kernel] = []

    def __str__(self) -> str:
        return f"Application: {self.name} ({len(self.kernels)} kernels)"

    def add_kernel(self, kernel: Kernel, device_id: int = None):
        """
        Add a kernel to the application.
        """
        if self.devices:
            if len(self.devices) > 1 and device_id is None:
                raise ValueError(
                    "Multiple devices found but no device id specified for kernel"
                )
            if len(self.devices) == 1:
                device_id = 0

            kernel.device = self.devices[device_id]
        else:
            kernel.device = None
        self.kernels.append(kernel)

    def get_formatted_kernels(self):
        # Replace the kernel names to make them more similar to the JSON trace
        for kernel in self.kernels:
            kernel.name = kernel.name.replace("(bool)0", "false")
            kernel.name = kernel.name.replace("(bool)1", "true")
            kernel.name = kernel.name.replace("(int)", "")
            kernel.name = kernel.name.replace("<unnamed>", "(anonymous namespace)")
            kernel.name = kernel.name.replace("char *", "char*")
            kernel.name = kernel.name.replace("<T1>", "<float>")
            kernel.name = kernel.name.replace("<T2>", "<float>")
            kernel.name = kernel.name.replace("<T3>", "<float>")
            kernel.name = kernel.name.replace("const T1 *", "float const*")
            kernel.name = kernel.name.replace("const T2 *", "float const*")
            kernel.name = kernel.name.replace("const T3 *", "float const*")
            kernel.name = kernel.name.replace("T1 *", "float*")
            kernel.name = kernel.name.replace("T2 *", "float*")
            kernel.name = kernel.name.replace("T3 *", "float*")
            kernel.name = kernel.name.replace("T1", "float")
            kernel.name = kernel.name.replace("T2", "float")
            kernel.name = kernel.name.replace("T3", "float")
        return self.kernels

    def merge(self, apps: List["Application"]):
        """
        Merge multiple applications into a single application.
        """
        if len(apps) == 0:
            raise ValueError("No applications to merge")

        # Check if all applications have the same number of kernels
        if len(set([len(app.kernels) for app in apps] + [len(self.kernels)])) > 1:
            raise ValueError("Applications have different number of kernels")

        # Merge metrics of the kernels
        for i, original_kernel in enumerate(self.kernels):  # for each kernel
            for app in apps:  # for each application to merge
                new_kernel = app.kernels[i]
                # for each metric of the new kernel
                for new_metric in new_kernel.results:
                    # if the metric is not in the original kernel, add it
                    if new_metric.name not in original_kernel.result_names:
                        original_kernel.add_result(
                            new_metric.name, new_metric.unit, new_metric.value
                        )
                    else:  # if the metric is already in the original kernel, average the values
                        original_metric = original_kernel.get_result(new_metric.name)
                        if isinstance(original_metric.value, str):
                            continue
                        original_metric.value = (
                            original_metric.value + new_metric.value
                        ) / 2

    @property
    def memory_levels(self, device_id: int = None):
        if len(self.devices) > 1 and device_id is None:
            raise ValueError(
                "Multiple devices found but no device id specified for target device"
            )
        elif len(self.devices) == 1:
            device_id = 0

        if self.devices[device_id].memory_levels is None:
            raise ValueError("Memory levels not set for target device")
        return self.devices[device_id].memory_levels

    @property
    def flop_count(self):
        return sum(kernel.flop_count for kernel in self.kernels)

    @property
    def memory_intensity(self):
        temp = {}
        for memory_level in self.memory_levels:
            temp[memory_level.name] = sum(
                kernel.memory_intensity[memory_level.name] for kernel in self.kernels
            )
        return temp

    @property
    def arithmetic_intensity(self):
        temp = {}
        for memory_level in self.memory_levels:
            # Calculate arithmetic intensity as average
            # of arithmetic intensities of kernels
            temp[memory_level.name] = sum(
                kernel.arithmetic_intensity[memory_level.name]
                for kernel in self.kernels
            ) / len(self.kernels)
        return temp

    @property
    def duration(self):
        # the sum of the durations of the kernels
        try:
            duration = sum(kernel.duration for kernel in self.kernels)
        except TypeError:
            duration = None
        return duration

    @property
    def performance(self):
        if self.duration is None:
            raise ValueError(
                f"Duration not set for kernel {self.name}."
                "Kernel duration is required to compute performance."
            )
        return self.flop_count / self.duration
