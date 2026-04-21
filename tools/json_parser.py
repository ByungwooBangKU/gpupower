import json
import os
import time
import re
import warnings
from typing import List
from itertools import takewhile

import numpy as np
import pandas as pd

from .gpu_app import Device, Application, Kernel
from .ncu_parser import NCUParser

# from .ncu_trace import NCUTrace
from .utils import SUPPORTED_LAYERS, SUPPORTED_BACKWARD_LAYERS


class Event:
    """
    A class to represent an event from a Trace.
    A event is represented by its name, a timestamp,
    a duration, a Thread ID and a Process ID.
    """

    def __init__(self, name, categories, phase, timestamp, pid, tid, args=None):
        self.name = name
        self.categories = categories
        self.phase = phase
        self.timestamp = timestamp
        self.pid = pid
        self.tid = tid
        self.args = args

        self.layer_type = None
        self._is_layer_event = False

        self._duration = None
        self.flow_id = None

        self.raw_event = None

    def __eq__(self, __value: object) -> bool:
        if isinstance(__value, Event):
            if (
                __value.name == self.name
                and __value.categories == self.categories
                and __value.phase == self.phase
                and __value.timestamp == self.timestamp
                and __value.pid == self.pid
                and __value.tid == self.tid
                and __value.args == self.args
            ):
                return True
        return False

    @property
    def is_flow(self):
        return self.flow_id is not None

    @property
    def is_layer_event(self):
        return self._is_layer_event

    def is_gpu_event(self, trace):
        return trace._get_process_by_id(self.pid).is_gpu_process

    @is_layer_event.setter
    def is_layer_event(self, value):
        self._is_layer_event = value

    @property
    def layer_id(self):
        return self._layer_id

    @layer_id.setter
    def layer_id(self, value):
        self._layer_id = value

    @property
    def is_memory(self):
        return self.name == "[memory]"

    @property
    def duration(self):
        duration_unit = 1  # Default duration unit is microseconds
        if self._duration is None:
            return 0
        return self._duration * duration_unit

    @duration.setter
    def duration(self, value):
        self._duration = value

    @property
    def end_timestamp(self):
        return self.timestamp + self.duration

    def get_raw_duration(self):
        return self._duration if self._duration is not None else 0


class Layer:
    def __init__(
        self, name, layer_type, layer_id, layer_event: Event, is_backward=False
    ):
        self.name = name
        self.layer_type = layer_type
        self.layer_id = layer_id
        self._events = [layer_event]

        self.backwards = []

        self._parent_layers = []
        self._child_layers = []

        self._inner_events = []

        self.layer_event = layer_event

    @property
    def duration(self):
        return self.layer_event.duration

    def add_parent(self, parent_layer_id):
        self._parent_layers.append(parent_layer_id)

    @property
    def parent_layers(self):
        return self._parent_layers

    @property
    def child_layers(self):
        return self._child_layers


class Trace:
    """
    A class that takes a TensorFlow or PyTorch Profiler trace
    and parses it to create a list of Events.
    """

    class Process:
        """
        A class to represent a process.
        A process is represented by its name and a list of Threads.
        """

        def __init__(self, pid, name=""):
            self.process_id = pid
            self.name = name
            self.labels = []
            self.threads = []
            self.sort_index = None

        @property
        def is_gpu_process(self):
            if "GPU" in self.name:
                return True
            for label in self.labels:
                if "GPU" in label:
                    return True
            return False

        def get_events(self):
            events = []
            for thread in self.threads:
                events.extend(thread.events)
            return events

        def __str__(self):
            return f"Process {self.process_id}: {self.name}"

    class Thread:
        """
        A class to represent a thread.
        A thread is represented by its name and a list of Events.
        """

        def __init__(self, tid, name=None):
            self.thread_id = tid
            self.name = name
            self.sort_index = None
            self._events = []

        def __str__(self):
            return f"Thread {self.thread_id}: {self.name}"

        def add_event(self, event: Event):
            # Verify event type
            if not isinstance(event, Event):
                raise TypeError("event must be of type Event")
            self._events.append(event)

        @property
        def events(self):
            return self._events

        def get_events(self):
            return self._events

    def __init__(
        self,
        target_file,
        memory_trace_file=None,
        ncu_report_file=None,
        filter_step=None,
        filter_thread=None,
        verbose=False,
    ) -> None:
        """Initializes a Trace object.

        Args:
            target_file (str): Path to the *.trace.json file
            to parse. Needs to be produced by TensorFlow Profiler
            or PyTorch Profiler.
        """

        ##############################################
        # INTERNAL VARIABLES
        ##############################################
        # File name
        self._filename = target_file

        # Memory trace file
        self._memory_trace_file = memory_trace_file
        if self._memory_trace_file is not None:
            self._memory_events = self._parse_memory_trace_file(self._memory_trace_file)
        else:
            self._memory_events = None

        # NCU report file
        self._ncu_report_file = ncu_report_file

        # Filters
        self._filter_step = filter_step
        self._filter_thread = filter_thread

        # Verbosity
        self._verbose = verbose

        # List of processes in the trace
        self.processes: List[Trace.Process] = []

        # Other internal variables
        self.layers: List[Layer] = []
        self._layers_names = None
        self._trace_time_unit = 1e-6  # Default time unit is microseconds
        self.time_unit = 1e-6  # Default time unit is microseconds
        self._time_ratio = self._trace_time_unit / self.time_unit
        self._total_time = None
        self._global_energy = None
        self._kernel_energy = []

        ##############################################
        # PARSE TRACE FILE
        ##############################################

        # Raw data
        with open(target_file, "r", encoding="utf8") as file:
            try:
                data = json.loads(file.read())
            except json.decoder.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON file ({target_file}).") from exc
        self._raw_events = data["traceEvents"]  # Save raw events

        # Raw power traces
        self._df_global = None
        self._df_kernel = None

        # Device properties
        self.devices: List[Device] = []  # List of devices in the trace
        if "deviceProperties" in data.keys():
            device_properties = data["deviceProperties"]
            for device in device_properties:
                self.devices.append(
                    Device(
                        device_name=device["name"],
                        compute_capability=f"{device['computeMajor']}"
                        f".{device['computeMinor']}",
                    )
                )
        # elif self.verbose:
        #     warnings.warn("Device properties not found in the trace file. ")

        # Memory profile
        self._profile_memory = False
        if "profile_memory" in data.keys():
            if data["profile_memory"] == 1:
                self._profile_memory = True

        # Remove empty events
        for event in self._raw_events:
            if len(event.keys()) == 0:
                self._raw_events.remove(event)

        # Parse metadata for processes and threads
        self._parse_metadata()
        # Parse events
        self._parse_events()

    def _get_formatted_gpu_events(self, filter_strings) -> List[Event]:
        """
        Returns the GPU events from the JSON trace
        after removing events with filter_strings in the name
        """
        # Get the GPU events from the JSON trace
        json_gpu_events = self._get_gpu_events()
        # Sort the GPU events by timestamp
        json_gpu_events.sort(key=lambda x: x.timestamp)
        # Remove events with filter_strings in the name
        for filter_string in filter_strings:
            json_gpu_events = [
                event for event in json_gpu_events if filter_string not in event.name
            ]
        return json_gpu_events

    def add_global_power_trace(self, global_power_trace):
        """Adds a global power trace to the execution trace.

        Args:
            global_power_trace (str): Path to the power trace file
            in CSV format. Needs to be produced by ADAC power monitor;
            or formatted with following columns:
            'sample_id,time,power,temperature,clock,total_mem,used_mem,free_mem'
            with the following units:
            'NO_UNIT,UNIX_TIME_US,MW,DEGREES_C,MHZ,BYTES,BYTES,BYTES'
        """
        # Load the CSV file
        df = pd.read_csv(global_power_trace)
        # Add the data to the trace
        self._df_global = df
        # Compute total energy
        timeseries = np.subtract(df["time"], df["time"].min())  # Align values to 0
        timeseries = np.divide(timeseries, 1e6)  # convert to seconds
        power_values = np.divide(df["power"], 1e3)  # convert to W
        # Add total energy metric to trace
        self._global_energy = np.trapz(power_values, timeseries)
        return self._global_energy

    def add_ncu_metrics_from_trace(self, ncu_trace):
        """Adds metrics from an Nsight Compute trace to the JSON trace."""

        def get_correspondence_matrix(app_kernels, json_gpu_events, verbose=False):
            # Iterate over the kernels and the events
            correspondence_matrix = np.zeros((len(app_kernels), len(json_gpu_events)))
            for k_index, kernel in enumerate(app_kernels):
                if verbose:
                    print(
                        f"\rMatching kernels with trace: {k_index+1}/{len(app_kernels)}",
                        end="",
                    )
                for event_index, json_gpu_event in enumerate(json_gpu_events):
                    # Check for the grid and block dimensions of events
                    # that match the kernel dimensions
                    try:
                        # if "grid" in json_gpu_event.args.keys():
                        #     key_grid = "grid"
                        #     key_block = "block"
                        # else:
                        #     key_grid = "occupancy_min_grid_size"
                        #     key_block = "occupancy_suggested_block_size"
                        if kernel.name in json_gpu_event.name:
                            if (
                                (kernel.duration - (json_gpu_event.duration * 1000))
                                / kernel.duration
                            ) < 0.5:
                                correspondence_matrix[k_index, event_index] = 1
                    except KeyError as err:
                        print(json_gpu_event.args)
                        raise KeyError from err
            if verbose:
                print()

            # Tables to keep track of affected events / kernels
            affected_kernels = []
            affected_events = []

            # Iterate over the matrix and find the maximum similarity score
            for k_index, kernel in enumerate(app_kernels):
                if verbose:
                    print(
                        f"\rAttributing events to kernels: {k_index+1}/{len(app_kernels)}",
                        end="",
                    )
                for col_index, correspondence in enumerate(
                    correspondence_matrix[k_index, :]
                ):
                    if correspondence == 1:
                        if (k_index in affected_kernels) or (
                            col_index in affected_events
                        ):
                            correspondence_matrix[k_index, col_index] = 0
                        else:
                            affected_kernels.append(k_index)
                            affected_events.append(col_index)
            if verbose:
                print()
            return correspondence_matrix

        def fill_events_with_ncu_metrics(
            app_kernels: List[Kernel], gpu_events: List[Event], match_matrix
        ):
            # Tables to list the unmatched events / kernels
            unmatched_events = []
            unmatched_kernels = []

            # Match gpu events to kernels
            for e_index, event in enumerate(gpu_events):
                try:
                    k_index = np.where(match_matrix[:, e_index] == 1)[0][0]
                    app_kernel = app_kernels[k_index]
                    # Add NCU metrics to event
                    for metric in app_kernel.metrics:
                        if metric not in event.args:
                            event.args[metric] = []
                        event.args[metric].append(app_kernel.get_result(metric))
                except IndexError:
                    unmatched_events.append((e_index, event))
                except ValueError:
                    unmatched_events.append((e_index, event))

            # Match kernels to gpu events (verification)
            for k_index, kernel in enumerate(app_kernels):
                try:
                    e_index = np.where(match_matrix[k_index, :] == 1)[0][0]
                except IndexError:
                    unmatched_kernels.append((k_index, kernel))

        # Parse the ncu trace
        ncu_trace = NCUParser(ncu_trace)
        app = ncu_trace.parse()
        app_kernels = app.get_formatted_kernels()
        gpu_kernels = self._get_formatted_gpu_events(
            filter_strings=["Memcpy", "Memset"]
        )
        # Match the kernels
        corr_matrix = get_correspondence_matrix(
            app_kernels=app_kernels,
            json_gpu_events=gpu_kernels,
            verbose=self._verbose,
        )
        # Add all metrics to args
        fill_events_with_ncu_metrics(app_kernels, gpu_kernels, corr_matrix)

    def export(self, outfilename: str):
        """Exports the trace to a JSON file."""
        return 0  # TODO implement this

    def get_ml_ops(self):
        return [event for event in self.events if event.name == "EagerExecute"]

    def get_kernels_from_ml_op(self, ml_op):
        # Short path, if kernels already were loaded for this op
        if "kernels" in ml_op.args:
            return ml_op.args["kernels"]
        # Else, look for kernels for this op
        ml_kernels = []
        children = self._get_child_events(ml_op)
        gpu_process_ids = [process.process_id for process in self._get_gpu_processes()]
        for child in children:
            if child.pid in gpu_process_ids:
                ml_kernels.append(child)
            else:
                try:
                    dest = self._get_destination(child)
                    if dest.pid in gpu_process_ids:
                        ml_kernels.append(dest)
                except ValueError:
                    pass
        # Save kernels to the op args
        ml_op.args["kernels"] = ml_kernels
        return ml_kernels

    def add_repeat_power_trace(
        self, power_trace_path, json_trace_path, loop_duration_ms=-1
    ):
        # Load json trace
        json_repeat_trace = Trace(json_trace_path)
        # Get all repeated kernels launch events (EagerExecute)
        repeat_kernels = [
            event for event in json_repeat_trace.events if event.name == "EagerExecute"
        ]
        # Compare to originally profiled kernels
        origin_kernels = self.get_ml_ops()
        if len(repeat_kernels) != len(origin_kernels):
            raise ValueError(
                "The number of GPU kernels is not the same between traces!\n"
                f"Repeat trace: {len(repeat_kernels)}\n"
                f"Origin trace: {len(origin_kernels)}"
            )

        # Load power trace and sort values
        df = pd.read_csv(power_trace_path)
        time_values = df["time"].values
        power_values = df["power"].values
        temp_values = df["temperature"].values
        clock_values = df["clock"].values
        raw_time_values, raw_power_values, raw_temp_values, raw_clock_values = zip(
            *sorted(zip(time_values, power_values, temp_values, clock_values))
        )

        # NOTE
        # trace timestamp is in ns
        # power timestamp is in us

        # Get repeat loop time from arg or avg
        if loop_duration_ms < 0:
            loop_duration_ms = (
                np.nanmean([event.duration for event in repeat_kernels]) / 1e3
            )

        # Attribute power samples to ops
        for k_index, k_event in enumerate(repeat_kernels):
            k_ts = int(k_event.args["timestamp"])
            k_start = k_ts / 1e3
            k_end = k_start + k_event.duration
            k_df = df[df["time"].between(k_start, k_end)]
            # if the clock goes down annotate as throttled
            is_throttle = (k_df["clock"].diff() < 0).any()

            # Save samples and info to original kernel
            origin_kernels[k_index].args["samples"] = k_df
            origin_kernels[k_index].args["is_throttled"] = is_throttle

            if self.verbose:
                print(
                    k_event.args["eager_op"],
                    "\t",
                    f"{len(k_df)} samples\t",
                    f"{k_df['power'].mean() / 1e3:.2f}W\t",
                    f"Is throttled: {is_throttle}",
                )

    @property
    def max_allocated_memory(self) -> int:
        """Returns the maximum allocated memory of the trace."""
        if self._memory_trace_file is None:
            return max(
                event.args["Total Allocated"] for event in self._get_memory_events()
            )
        return max(
            int(mem_event["aggregationStats"]["heapAllocatedBytes"])
            for mem_event in self._memory_events
        )

    def _parse_memory_trace_file(self, mem_trace_file) -> list:
        """Returns a list of the allocated memory at each timestamp."""
        # Get raw data from the JSON file
        with open(mem_trace_file, "r", encoding="utf8") as file:
            try:
                data = json.loads(file.read())
            except json.JSONDecodeError as err:
                warnings.warn(str(err))
                return None

        mem_event_list = []

        # Return memory events as a list
        memory_profile = data["memoryProfilePerAllocator"]
        if len(memory_profile) > 1:
            warnings.warn(
                "More than one GPU allocator found in the memory trace file. "
                "Merging all the allocators into one trace."
            )
        for key, item in memory_profile.items():
            if "gpu" in key.lower() and "host" not in key.lower():
                mem_event_list.extend(item["memoryProfileSnapshots"])
        return mem_event_list

    @property
    def time_unit(self):
        """
        Returns the time unit of the trace. (Default: microseconds)
        Can be changed by setting the time_unit property.
        """
        return self._time_unit

    @time_unit.setter
    def time_unit(self, value):
        if value == "ns":
            self.time_unit = 1e-9
        elif value == "us":
            self.time_unit = 1e-6
        elif value == "ms":
            self.time_unit = 1e-3
        elif value == "s":
            self.time_unit = 1
        else:
            self._time_unit = value
        self._time_ratio = self._trace_time_unit / self._time_unit

    @property
    def verbose(self):
        """Returns the verbosity of the trace."""
        return self._verbose

    @verbose.setter
    def verbose(self, value):
        self._verbose = value

    @property
    def memory_events(self):
        """Returns a list of all memory events in the trace."""
        if self._memory_trace_file is not None:
            return self._memory_events
        if self._profile_memory:
            return self._get_memory_events()
        raise ValueError("Memory events not found in the trace file. ")

    @property
    def gpu_memory_events(self):
        """Returns a list of all GPU memory events in the trace."""
        if self._profile_memory:
            return self._get_memory_events(device="gpu")
        raise ValueError("Memory events not found in the trace file. ")

    @property
    def threads(self):
        """Returns a list of all threads in the trace."""
        threads = []
        for process in self.processes:
            threads.extend(process.threads)
        return threads

    @property
    def total_time(self):
        """Returns the total time of the trace."""
        if self._total_time:
            return self._total_time * self._time_ratio
        # span_thread = self._get_span_thread()
        # if span_thread is not None:  # PyTorch Profiler
        #     self._total_time = span_thread.events[0].duration
        # else:  # TensorFlow Profiler
        self._total_time = self._get_total_time()
        return self._total_time * self._time_ratio

    def _get_total_time(self):
        # Get timed events
        timed_events = self._get_timed_events()
        # Filter out Pytorch Profiler events
        # timed_events = list(
        #     filter(lambda event: "PyTorch Profiler" not in event.name, timed_events)
        # )
        # Return total time
        min_ts = min(timed_events, key=lambda event: event.timestamp).timestamp
        max_ts_event = max(
            timed_events, key=lambda event: event.timestamp + event.duration
        )
        max_ts = max_ts_event.timestamp + max_ts_event.duration
        return max_ts - min_ts

    def _get_timed_events(self):
        timed_events = [event for event in self.events if event.timestamp is not None]
        timed_events = [event for event in timed_events if event.pid != "Spans"]
        return sorted(timed_events, key=lambda event: event.timestamp)

    @property
    def gpu_time(self):
        """Returns the total GPU time of the trace."""
        gpu_events = self._get_gpu_events()
        if len(gpu_events) == 0:
            warnings.warn(
                "GPU events not found in the trace file. " f"{self._filename}"
            )
            return 0
        ticks = []
        for id, g_event in enumerate(gpu_events):
            ticks.append((g_event.timestamp, 1, id))
            ticks.append((g_event.end_timestamp, 0, id))

        ticks = sorted(ticks, key=lambda tick: (tick[0], tick[1]))
        start_timestamp = ticks[0][0]
        ticks = [(tick[0] - start_timestamp, tick[1], tick[2]) for tick in ticks]
        ticks = sorted(ticks, key=lambda tick: (tick[0], tick[1]))

        gpu_time = 0
        if not ticks[0][1] == 1:
            raise ValueError(ticks[0])
        gpu_is_active = True
        last_start = 0
        active_ids = [ticks[0][2]]
        for tick in ticks[1:]:
            if tick[1] == 1:
                active_ids.append(tick[2])
                if not gpu_is_active:
                    gpu_is_active = True
                    last_start = tick[0]
                else:
                    continue
            else:
                active_ids.remove(tick[2])
                if gpu_is_active:
                    if len(active_ids) == 0:
                        gpu_is_active = False
                        gpu_time += tick[0] - last_start
                else:
                    continue

        return gpu_time * self._time_ratio

    @property
    def start_timestamp(self):
        """
        Returns the timestamp of the first event in the trace.
        """
        span_thread = self._get_span_thread()
        if span_thread is not None:  # PyTorch Profiler
            return self._get_span_thread().events[0].timestamp
        timed_events = self._get_timed_events()
        return min(timed_events, key=lambda event: event.timestamp).timestamp

    def _get_span_thread(self) -> Thread:
        try:
            return self._get_thread_by_id("Spans", "PyTorch Profiler")
        except AttributeError:
            return None

    def _get_process_by_id(self, process_id) -> Process:
        for process in self.processes:
            if process.process_id == process_id:
                return process
        return None

    def _get_thread_by_id(self, process_id, thread_id) -> Thread:
        process = self._get_process_by_id(process_id)
        for thread in process.threads:
            if thread.thread_id == thread_id:
                return thread
        return None

    def _get_thread_by_name(self, process_id, thread_name) -> Thread:
        process = self._get_process_by_id(process_id)
        for thread in process.threads:
            if thread.name == thread_name:
                return thread
        return None

    def _get_memory_events(self, device=None):
        memory_events = list(
            filter(lambda event: event.name == "[memory]", self.events)
        )
        if device is not None:
            if device == "gpu":
                memory_events = list(
                    filter(lambda event: event.args["Device Type"] == 1, memory_events)
                )
        return memory_events

    def _parse_metadata(self):
        try:
            metadata_events = list(
                filter(lambda event: event["ph"] == "M", self._raw_events)
            )
        except KeyError as exc:
            raise ValueError("Metadata events not found in the trace file. ") from exc

        # Search for process metadata
        for raw_event in list(
            filter(lambda event: "process" in event["name"], metadata_events)
        ):
            # Find the process or create a new one
            process = self._get_process_by_id(raw_event["pid"])
            if process is None:
                process = self.Process(pid=raw_event["pid"])
                # Add the process to the trace
                self.processes.append(process)

            # Add the metadata to the process
            if raw_event["name"] == "process_name":  # process_name
                process.name = raw_event["args"]["name"]
            elif raw_event["name"] == "process_labels":  # process_labels
                process.labels.append(raw_event["args"]["labels"])
            elif raw_event["name"] == "process_sort_index":  # process_sort_index
                process.sort_index = raw_event["args"]["sort_index"]

        # Search for thread metadata
        for raw_event in list(
            filter(lambda event: "thread" in event["name"], metadata_events)
        ):
            # Find the thread or create a new one
            thread = self._get_thread_by_id(raw_event["pid"], raw_event["tid"])
            if thread is None:
                thread = self.Thread(tid=raw_event["tid"])
                # Add the thread to the process
                process = self._get_process_by_id(raw_event["pid"])
                process.threads.append(thread)

            # Add the metadata to the thread
            if raw_event["name"] == "thread_name":  # thread_name
                thread.name = raw_event["args"]["name"]
            elif raw_event["name"] == "thread_sort_index":  # thread_sort_index
                thread.sort_index = raw_event["args"]["sort_index"]

    def _parse_events(self):
        # Filter out metadata events
        events = list(filter(lambda event: event["ph"] != "M", self._raw_events))
        events = list(filter(lambda event: event["name"][0] != "$", events))

        # Convert timestamps to int
        for event in events:
            if "ts" in event.keys():
                event["ts"] = int(event["ts"])

        # (Filter) Remove events before the filter step
        if self._filter_step is not None:
            try:
                filter_event = list(
                    filter(lambda event: self._filter_step == event["name"], events)
                )[0]
                print(
                    "Filtering out events before event: ",
                    self._filter_step,
                    "at ts:",
                    filter_event["ts"],
                )
                events = list(
                    filter(lambda event: event["ts"] >= filter_event["ts"], events)
                )
            except Exception as exc:
                warnings.warn(f"Event {self._filter_step} not found in the trace.")
                raise ValueError(
                    f"Event {self._filter_step} not found in the trace."
                ) from exc

        # (Filter) Keep only events from the specified CPU thread
        if self._filter_thread is not None:
            thread = self._get_thread_by_name(501, self._filter_thread)
            events = list(
                filter(
                    lambda event: (
                        event["tid"] == thread.thread_id  # event is in the thread
                        or event["pid"] == 1  # event is gpu event
                    ),
                    events,
                )
            )

        for idx, raw_event in enumerate(events):
            if self._verbose:
                print(f"\rParsing {self._filename}: {idx}/{len(events)-1}", end="")
            try:
                # Create a new event
                new_event = Event(
                    name=raw_event["name"],
                    categories=raw_event["cat"] if "cat" in raw_event.keys() else "",
                    phase=raw_event["ph"],
                    timestamp=raw_event["ts"],
                    pid=raw_event["pid"],
                    tid=raw_event["tid"],
                    args=raw_event["args"] if "args" in raw_event.keys() else {},
                )
                # Get the events flow id and duration
                if "f" in new_event.phase or "s" in new_event.phase:
                    new_event.flow_id = raw_event["id"]
                if "dur" in raw_event.keys():
                    new_event.duration = raw_event["dur"]
                # Add the event to the corresponding thread
                try:
                    self._get_thread_by_id(new_event.pid, new_event.tid).add_event(
                        new_event
                    )
                # If the thread does not exist, create it
                except AttributeError as attr_err:
                    if not raw_event["pid"] in [
                        process.process_id for process in self.processes
                    ]:
                        process = self.Process(pid=raw_event["pid"])
                        thread = self.Thread(tid=raw_event["tid"])
                        thread.add_event(new_event)
                        process.threads.append(thread)
                        self.processes.append(process)
                    elif not raw_event["tid"] in [
                        thread.thread_id for thread in self.threads
                    ]:
                        thread = self.Thread(tid=raw_event["tid"])
                        thread.add_event(new_event)
                        process = self._get_process_by_id(raw_event["pid"])
                        process.threads.append(thread)
                    else:
                        warnings.warn(
                            "Event not parsed because of AttributeError"
                            f"Event: {raw_event}"
                            f"Attribute: {attr_err}"
                        )
            # If the event is not well formatted, skip it and warn the user
            except KeyError as key_err:
                warnings.warn(
                    "Event not parsed because of KeyError"
                    f"Event: {raw_event}"
                    f"Key: {key_err}"
                )
        if self._verbose:
            print()

    def _get_events(self):
        events = []
        for process in self.processes:
            for thread in process.threads:
                events.extend(thread.get_events())
        return events

    @property
    def _module_events(self):
        """Returns a list of all the events in the trace."""
        return self._get_module_events()

    def _get_module_events(self):
        module_events = [event for event in self.events if "nn.Module: " in event.name]
        return module_events

    @property
    def events(self):
        """Returns a list of all the events in the trace."""
        return self._get_events()

    @property
    def layers_names(self):
        """Returns a list of all the layers in the trace."""
        if self._layers_names is None:
            if "pt." in self._filename:
                self._layers_names = self._annotate_layers()
            else:
                self._layers_names = self._annotate_tf_layers()
        return self._layers_names

    def _annotate_tf_layers(self):
        layers_events = [
            event for event in self.events if "EagerLocalExecute:" in event.name
        ]
        layer_names = []
        for idx, event in enumerate(layers_events):
            if self._verbose:
                print(
                    f"\rAnnotating layers: {idx}/{len(layers_events)-1} events",
                    end="",
                )
            layer_name = event.name.replace("EagerLocalExecute: ", "")
            if layer_name not in layer_names:
                layer_names.append(layer_name)
            event.layer_type = layer_name
            if (
                "grad" in event.name.lower()
                or "backward" in event.name.lower()
                or "backprop" in event.name.lower()
            ):
                event.is_backward = True
            else:
                event.is_backward = False
        if self._verbose:
            print()
            print(f"Unannotated events: {len(self.events)-len(layers_events)}")
        return layer_names

    def _annotate_layers(self):
        """This function annotates the events of the trace with the layers
        of the network.
        """
        unannotated_events = []
        layer_names = []
        # Get all module events
        module_events = self._module_events

        # Find layers in module events
        for idx, event in enumerate(module_events):
            if self._verbose:
                start_time = time.time()
                print(
                    f"\r[.....] Annotating layers: {idx}/{len(module_events)-1} events",
                    end="",
                )
            # Get layer type and remove the ids
            layer_type = event.name.split(": ")[1]
            ids = re.findall(r"\d+", layer_type)
            for id in ids:
                layer_type = layer_type.replace(id, "")

            # Add the layer to the list of layers
            self.layers.append(
                Layer(
                    name=event.name.split(": ")[1],
                    layer_type=layer_type,
                    layer_id=idx,
                    layer_event=event,
                    is_backward=False,
                )
            )
            event.is_layer_event = True
            event.layer_id = idx
        if self._verbose:
            print(f"\r[{time.time()-start_time:.3g}s] Annotated layers\t\t\t\t\t")

        # Annotate the parent and child layers of each layer
        for l_index, layer in enumerate(self.layers):
            if self._verbose:
                start_time = time.time()
                print(
                    f"\r[.....] Finding parents and children of layer ({l_index}/{len(self.layers)-1})",
                    end="",
                )
            # Parents
            parent_events = self._get_parent_events(layer.layer_event)
            parent_events = list(
                filter(lambda event: event.is_layer_event, parent_events)
            )
            for parent_event in parent_events:
                layer.add_parent(parent_event.layer_id)
            # Children
            child_events = self._get_child_events(layer.layer_event)
            child_events = list(
                filter(lambda event: event.is_layer_event, child_events)
            )
            for child_event in child_events:
                layer.add_parent(child_event.layer_id)
        if self._verbose:
            print(
                f"\r[{time.time()-start_time:.3g}s] Found parents and children of layers\t\t\t\t\t"
            )

        # Find backward layers
        for l_index, layer in enumerate(self.layers):
            if self._verbose:
                start_time = time.time()
                print(
                    f"\r[.....] Annotating backward layers: ({l_index}/{len(self.layers)-1})",
                    end="",
                )
            # Find child with sequence id
            child_events = self._get_child_events(layer.layer_event)
            for child_event in child_events:
                if "Sequence number" not in child_event.args.keys():
                    continue
                back_event = self._get_destination(child_event, all=True)
                if len(back_event) > 1:
                    back_event = list(
                        filter(lambda event: "autograd" in event.name, back_event)
                    )[0]

                layer_type = back_event.name.split(": ")[1]
                ids = re.findall(r"\d+", layer_type)
                for id in ids:
                    layer_type = layer_type.replace(id, "")
                layer.backwards.append(
                    Layer(
                        name=back_event.name,
                        layer_type=layer_type,
                        layer_id=len(self.layers),
                        layer_event=back_event,
                        is_backward=True,
                    )
                )
                back_event.is_layer_event = True
                back_event.layer_id = layer.layer_id
                break
        if self._verbose:
            print(
                f"\r[{time.time()-start_time:.3g}s] Annotated backward layers\t\t\t\t\t"
            )

        # top_level_events = self.top_level_events
        # for idx, event in enumerate(top_level_events):
        #     if self._verbose:
        #         print(
        #             f"\rAnnotating layers: {idx}/{len(top_level_events)-1} events",
        #             end="",
        #         )
        #     if (
        #         "backward" in event.name
        #         or "Backward" in event.name
        #         or "grad" in event.name
        #     ):
        #         for layer_type, names in SUPPORTED_BACKWARD_LAYERS.items():
        #             if any(name in event.name for name in names):
        #                 event.layer_type = layer_type
        #                 event.is_backward = True
        #                 if layer_type not in layer_names:
        #                     layer_names.append(layer_type)
        #                 break
        #         else:
        #             event.layer_type = None
        #     else:
        #         for layer_type, names in SUPPORTED_LAYERS.items():
        #             if any(name in event.name for name in names):
        #                 event.layer_type = layer_type
        #                 event.is_backward = False
        #                 if layer_type not in layer_names:
        #                     layer_names.append(layer_type)
        #                 break
        #         else:
        #             event.layer_type = None
        #     if event.layer_type is None:
        #         unannotated_events.append(event)
        # if self._verbose:
        #     print()
        #     print(f"Unannotated events: {len(unannotated_events)}")
        #     for event in unannotated_events:
        #         print(event.name)
        return self.layers

    @property
    def top_level_events(self):
        """This function returns the top level events of the trace."""
        return self._get_top_level_events()

    def _get_top_level_events(self):
        """This function returns the top level events of the trace.
        Annotation events and metadata events are not considered top level events.
        """
        top_level_events = []
        # Annotation events (will be filtered out)
        annotations_names = [
            "DATA LOAD",
            "LR SCHEDULER",
            "FORWARD",
            "BACKWARD",
            "OPTIMIZER",
            "EMA",
            "LOGGING",
            "Iteration Start: PyTorch Profiler",
            "Record Window End",
        ]
        if self._verbose:
            print(f"Length of events: {len(self.events)}")

        # Filter out the flow events, annotation events and memory events
        if self._verbose:
            start_time = time.time()
            print("[.....] Filtering events", end="")
        events = (event for event in self.events if not event.is_flow)
        events = (event for event in events if event.name not in annotations_names)
        events = (event for event in events if "[memory]" not in event.name)
        events = (event for event in events if ".py" not in event.name)

        # Filter out the GPU events and cuda events
        events = (
            event
            for event in events
            if not self._get_process_by_id(event.pid).is_gpu_process
        )
        events = (event for event in events if "cuda" not in event.name)

        if self._verbose:
            print(f"\r[{time.time()-start_time:.3g}s] Filtered events")
        for idx, event in enumerate(events):
            if self._verbose:
                start_time = time.time()
                print(
                    f"\r[.....] Getting top level events: {idx}",
                    end="",
                )
            # Get the parent events of the current event
            # Filter out the cuda events
            # parent_events = list(
            #     filter(
            #         lambda evt: "cuda" not in evt.name, self._get_parent_events(event)
            #     )
            # )
            parent_generator = (
                event for event in self._get_parent_events(event, list_of_events=events)
            )
            parent_events = []
            exit_loop = False
            for evt in parent_generator:
                # If there are more than one parent events, exit the loop
                if len(parent_events) > 1:
                    exit_loop = True
                    break
                parent_events.append(evt)

            if not exit_loop:
                if len(parent_events) == 0:
                    top_level_events.append(event)
        if self._verbose:
            print(
                f"\r[{time.time()-start_time:.3g}s] Gathered top level events ({len(top_level_events)})"
            )
        return top_level_events

    def _get_flow_events(self):
        flow_events = list(filter(lambda event: event.is_flow, self._get_events()))
        return flow_events

    def _get_gpu_processes(self):
        return list(filter(lambda process: process.is_gpu_process, self.processes))

    def _get_gpu_events(self):
        gpu_processes = self._get_gpu_processes()
        gpu_kernel_events = []
        for process in gpu_processes:
            for thread in process.threads:
                if "stream" in thread.name.lower():
                    gpu_kernel_events.extend(thread.get_events())
        return list(filter(lambda event: not event.is_flow, gpu_kernel_events))

    def _get_parent_events(self, child_event: Event, list_of_events=None):
        if not isinstance(child_event, Event):
            raise TypeError(
                "Child event must be of type Event.",
                f"Found type {type(child_event)}.",
            )
        if child_event.is_flow:
            warnings.warn("Flow events do not have parent events.")
            return None

        if list_of_events is None:
            # Get all events from the same thread
            thread_events = self._get_thread_by_id(
                child_event.pid, child_event.tid
            ).get_events()
        else:
            thread_events = list_of_events

            # Filter events that are not flow events
            thread_events = list(
                filter(lambda event: not (event.is_flow), thread_events)
            )
            thread_events = list(
                filter(
                    lambda event: event.get_raw_duration() is not None, thread_events
                )
            )
            thread_events = list(
                filter(lambda event: event != child_event, thread_events)
            )

        # Filter events that are started before this event
        # and finished after this event
        parent_events = list(
            filter(
                lambda compared_event: compared_event.timestamp <= child_event.timestamp
                and (compared_event.timestamp + compared_event.get_raw_duration())
                >= (child_event.timestamp + child_event.get_raw_duration()),
                thread_events,
            )
        )
        return parent_events

    def _get_child_events(self, parent_event: Event):
        if not isinstance(parent_event, Event):
            raise TypeError(
                "Parent event must be of type Event.",
                f"Found type {type(parent_event)}.",
            )
        if parent_event.is_flow:
            raise ValueError("Flow events do not have child events.")

        # Get all events from the same thread
        thread_events = self._get_thread_by_id(
            parent_event.pid, parent_event.tid
        ).get_events()

        # Filter events that are not flow events
        thread_events = list(filter(lambda event: not (event.is_flow), thread_events))

        # Filter events that are started after this event
        # and finished before this event
        child_events = list(
            filter(
                lambda compared_event: compared_event.timestamp > parent_event.timestamp
                and (compared_event.timestamp + compared_event.get_raw_duration())
                < (parent_event.timestamp + parent_event.get_raw_duration()),
                thread_events,
            )
        )
        return child_events

    def _get_corresponding_flow_event(self, event: Event, direction="forward"):
        if direction not in ["forward", "backward"]:
            raise ValueError('Direction must be either "forward" or "backward".')

        # Find the corresponding flow event
        flow_events = self._get_flow_events()

        # If the event is a flow event, return the other flow event
        if event.is_flow:
            for flow_event in flow_events:
                if direction == "backward":
                    if event.flow_id == flow_event.flow_id and flow_event.phase == "s":
                        return flow_event
                elif direction == "forward":
                    if event.flow_id == flow_event.flow_id and flow_event.phase == "f":
                        return flow_event

        # If the event is not a flow event, find the corresponding flow event
        if "correlation" in event.args.keys():
            for flow_event in flow_events:
                if direction == "backward":
                    if (
                        event.args["correlation"] == flow_event.flow_id
                        and flow_event.phase == "s"
                    ):
                        return flow_event
                elif direction == "forward":
                    if (
                        event.args["correlation"] == flow_event.flow_id
                        and flow_event.phase == "f"
                    ):
                        return flow_event

        return None

    def _get_source(self, event: Event):
        all_events = self._get_events()
        # if there are flow events, use them
        if len(self._get_flow_events()) > 0:
            if not event.is_flow:
                _f_event = self._get_corresponding_flow_event(event, "backward")
            elif event.phase == "s":
                _f_event = event
            elif event.phase == "f":
                _f_event = self._get_corresponding_flow_event(event, "backward")

            if _f_event is not None:
                for tested_event in all_events:
                    if "correlation" in tested_event.args.keys():
                        if (
                            _f_event.flow_id == tested_event.args["correlation"]
                            and _f_event.timestamp == tested_event.timestamp
                        ):
                            return tested_event

        # if there are no flow events (TF), use the correlation_id
        for tested_event in all_events:
            if "correlation_id" in tested_event.args.keys():
                correlation_key = "correlation_id"
            elif "correlation" in tested_event.args.keys():
                correlation_key = "correlation"
            elif "Sequence number" in event.args.keys():
                correlation_key = "Sequence number"
            else:
                continue

            if (
                event.args[correlation_key] == tested_event.args[correlation_key]
                and event.timestamp > tested_event.timestamp
            ):
                return tested_event

        # If no source event is found, raise an error
        raise ValueError("No source event found.")

    def _get_destination(self, event: Event, all=False):
        all_events = self._get_events()
        # if there are flow events, use them
        if len(self._get_flow_events()) > 0:
            if not event.is_flow:
                _f_event = self._get_corresponding_flow_event(event, "forward")
            elif event.phase == "f":
                _f_event = event
            elif event.phase == "s":
                _f_event = self._get_corresponding_flow_event(event, "forward")

            if _f_event is not None:
                for evt in all_events:
                    if (
                        _f_event.flow_id == evt.args["correlation"]
                        and _f_event.timestamp == evt.timestamp
                    ):
                        return evt
                _f_event = None

        # if there are no flow events (TF), use the correlation_id
        if len(self._get_flow_events()) == 0 or _f_event is None:
            all_events = [event for event in all_events if not event.is_flow]
            all_events = [event2 for event2 in all_events if event2 != event]

            correlation_key = (
                "correlation_id"
                if "correlation_id" in event.args.keys()
                else (
                    "correlation"
                    if "correlation" in event.args.keys()
                    else (
                        "Sequence number"
                        if "Sequence number" in event.args.keys()
                        else None
                    )
                )
            )

            all_events = [
                event for event in all_events if correlation_key in event.args.keys()
            ]

            if all:
                all_events = list(
                    filter(
                        lambda evt: evt.args[correlation_key]
                        == event.args[correlation_key],
                        all_events,
                    )
                )
                return all_events

            for tested_event in all_events:
                if (
                    "correlation_id" in tested_event.args.keys()
                    and "correlation_id" in event.args.keys()
                ):
                    correlation_key = "correlation_id"
                elif (
                    "correlation" in tested_event.args.keys()
                    and "correlation" in event.args.keys()
                ):
                    correlation_key = "correlation"
                elif (
                    "Sequence number" in tested_event.args.keys()
                    and "Sequence number" in event.args.keys()
                ):
                    correlation_key = "Sequence number"
                else:
                    continue

                if (
                    event.args[correlation_key] == tested_event.args[correlation_key]
                    and event.timestamp < tested_event.timestamp
                    and event != tested_event
                    and not all
                ):
                    return tested_event

        # If no destination event is found, raise an error
        raise ValueError("No destination event found.")


if __name__ == "__main__":
    # Global variables
    FILEPATH = os.path.dirname(__file__)
    FILENAME = "/resnet50.pt.trace.json"
    # "resnet50.tf.trace.json" for TensorFlow
    # "resnet50.pt.trace.json" for PyTorch
    FILE = str(FILEPATH) + FILENAME
    trace = Trace(FILE)

    # Printing the number of flow events (should be 0 for TF)
    print(len(trace._get_flow_events()), "flow events")

    # Printing the number of processes, threads and events
    print(f"Found {len(trace.processes)} processes:")
    for index, proc in enumerate(trace.processes):
        print(f"- Process #{index}:{proc.name} has {len(proc.threads)} threads")
        for index2, thr in enumerate(proc.threads):
            print(f"  - Thread #{index2}:{thr.name} has {len(thr.events)} events")

    # Printing the number of GPU events
    print(len(trace._get_gpu_events()), "GPU events")

    # Printing the correspondence between GPU events and their source events
    for gpu_event in trace._get_gpu_events():  # for each GPU events
        if not gpu_event.is_flow:  # if the event is not a flow event
            # print the source event and the GPU event
            print(f"{trace._get_source(gpu_event).name} \n→ {gpu_event.name}")
            # print the parent events of the source event
            for index, parent in enumerate(
                trace._get_parent_events(trace._get_source(gpu_event))
            ):
                print(f"  {index} ⤴︎ {parent.name}")
