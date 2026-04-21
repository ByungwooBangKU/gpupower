import os
import re
import warnings
from datetime import datetime
from enum import Enum
from typing import List, Union

import matplotlib.pyplot as plt
import numpy as np

from .gpu_app import Application, Device, Kernel

# Before using this module, its path need to be added to PYTHONPATH
# For MICGPU: `export PYTHONPATH=$PYTHONPATH:/opt/nvidia/nsight-compute/2023.1.0/extras/python`
try:
    NCU_REPORT = True
    import sys

    if sys.platform == "darwin":
        sys.path.append("/Applications/NVIDIA Nsight Compute.app/Contents/MacOS/python")
    elif sys.platform in ("linux", "linux2"):
        sys.path.append("/opt/nvidia/nsight-compute/2023.1.0/extras/python")
    else:
        raise NotImplementedError("This platform is not supported by Nsight Compute.")
    import ncu_report
except ImportError as err:
    print(err)
    NCU_REPORT = False
    warnings.warn(
        "Could not import ncu_report module, you will not be able to parse .ncu-rep files."
        "Example: `export PYTHONPATH=$PYTHONPATH:/opt/nvidia/nsight-compute/2023.1.0/extras/python`"
    )


class MetricType(Enum):
    UNKNOWN = 0
    ANY = 1
    STRING = 2
    FLOAT = 3
    DOUBLE = 4
    UINT32 = 5
    UINT64 = 6


class NCUParser:
    def __init__(
        self,
        filepath: Union[str, os.PathLike, List[str], List[os.PathLike]],
        name: str = None,
        devices: Device = None,
        single_iter=-1,
        verbose=False,
    ) -> None:
        """Parses the output of Nsight Compute.
        Returns a list of kernels with their metrics.
        """

        # Name of the application
        self.name: str = name

        # Isolate a single training iteration
        self._single_iter = single_iter

        # Verbose mode
        self._verbose = verbose

        # Devices
        if devices is None:
            self.devices: List[Device] = []
            # warnings.warn(
            #     "Device is not set. You will need to set a device"
            #     " if you want to use the roofline tools."
            # )
        else:
            self.devices = devices

        # Multiple NCU files
        if isinstance(filepath, list):
            self._multiple_ncu_files = True
            self._filepaths = filepath
            self._filenames = [os.path.splitext(f)[0] for f in self._filepaths]
            self.file_name = self._filenames[0]
            self._file_extensions = [os.path.splitext(f)[1] for f in self._filepaths]
        else:
            self._multiple_ncu_files = False
            file_name, file_extension = os.path.splitext(filepath)
            self.filepath: str = filepath
            self.file_name: str = file_name
            self.file_extension: str = file_extension

    def parse(self) -> Application:
        """
        Parses the output of Nsight Compute.
        """
        if self._multiple_ncu_files:
            apps = []
            # Parse each file
            for index, fileextension in enumerate(self._file_extensions):
                if fileextension == ".ncu-rep":
                    apps.append(self._parse_ncu_report(filepath=self._filepaths[index]))
                else:
                    apps.append(self._parse_ncu_output(filepath=self._filepaths[index]))
            # Merge all apps into one
            app = apps[0]
            app.merge(apps[1:])
        else:
            if self.file_extension == ".ncu-rep":
                app: Application = self._parse_ncu_report()
            else:
                app: Application = self._parse_ncu_output()

        return app

    def _create_app(self):
        return (
            Application(self.name, self.devices)
            if self.name
            else Application(self.file_name, self.devices)
        )

    def _parse_ncu_report(self, filepath=None) -> Application:
        """Parses the report of Nsight Compute (.ncu-rep)
        Returns an Application object filled with kernels and their metrics.
        """
        if not NCU_REPORT:
            raise ImportError(
                "Could not import ncu_report module. Make sure its in the path."
            )
        if filepath is None:
            filepath = self.filepath
        app: Application = self._create_app()
        context = ncu_report.load_report(file_name=filepath)
        num_ranges = context.num_ranges()
        for r_index in range(num_ranges):
            raw_range = context.range_by_idx(r_index)
            num_actions = raw_range.num_actions()
            for a_index in range(num_actions):
                if self._verbose:
                    print(
                        f"\rParsing {self.file_name}: {a_index+1}/{num_actions}", end=""
                    )
                raw_action = raw_range.action_by_idx(a_index)
                new_kernel = Kernel(
                    index=a_index,
                    name=raw_action.name(),
                    context=r_index,
                    stream=0,
                    device=(
                        app.devices[0] if len(app.devices) > 0 else None
                    ),  # TODO find out what device it is
                )
                # Filter out empty metrics names
                metrics_names = list(raw_action.metric_names())
                metrics_names = [m_name.replace(" ", "") for m_name in metrics_names]
                metrics_names = [m_name for m_name in metrics_names if m_name != ""]
                metrics_names = [m_name for m_name in metrics_names if len(m_name) != 0]
                for m_name in metrics_names:
                    metric = raw_action.metric_by_name(m_name)
                    if metric is None:
                        print(type(m_name), len(m_name), metrics_names)
                        raise ValueError(
                            f"Metric {m_name} not found in file {self.filepath}."
                        )
                    new_kernel.add_result(
                        metric.name(),
                        metric.unit(),
                        metric.value() if metric.has_value() else 0,
                    )
                try:
                    new_kernel.grid_dims = [
                        int(raw_action.metric_by_name("launch__grid_dim_x").value()),
                        int(raw_action.metric_by_name("launch__grid_dim_y").value()),
                        int(raw_action.metric_by_name("launch__grid_dim_z").value()),
                    ]
                    new_kernel.block_dims = [
                        int(raw_action.metric_by_name("launch__block_dim_x").value()),
                        int(raw_action.metric_by_name("launch__block_dim_y").value()),
                        int(raw_action.metric_by_name("launch__block_dim_z").value()),
                    ]
                except AttributeError:
                    new_kernel.grid_dims = None
                    new_kernel.block_dims = None
                app.add_kernel(new_kernel)

            if self._verbose:
                print()

            # Isolate a single training iteration
            if self._single_iter >= 0:
                self._isolate_iteration(iter=self._single_iter, app=app)
        return app

    def _isolate_iteration(self, iter, app: Application):
        """
        This function is still experimental.
        Iterations should be isolated at profiling-time for now.
        """

        def pattern(seq, name):
            storage = {}
            for length in range(1, int(len(seq) / 2) + 1):
                valid_strings = {}
                for start in range(0, len(seq) - length + 1):
                    valid_strings[start] = tuple(seq[start : start + length])
                candidates = set(valid_strings.values())
                if len(candidates) != len(valid_strings):
                    print(f"\rFinding iteration pattern in {name} ({length})", end="")
                    storage = valid_strings
                else:
                    print(f"\nPattern for {name} is of length: {length-1}")
                    break
            return length - 1
            # return set(
            #     v
            #     for v in storage.values()
            #     if list(storage.values()).count(v) > 1
            # )

        # List grid and blocks dimensions
        list_grid = []
        list_block = []
        for kernel in app.kernels:
            list_grid.append(np.prod(np.array(kernel.grid_dims)))
            list_block.append(np.prod(np.array(kernel.block_dims)))

        # Find a pattern in grid and block sizes
        index_grid = pattern(list_grid, "grid")
        index_block = pattern(list_block, "block")
        iter_length = min(index_grid, index_block)  # Find the min value

        # Cut the app kernel list
        app.kernels = app.kernels[-iter_length:]

        if self._verbose:
            fig, axes = plt.subplots(2, 1)
            axes[0].bar(list(range(len(list_grid))), list_grid)
            axes[1].bar(list(range(len(list_block))), list_block)
            axes[0].axvline(len(list_grid) - iter_length - 0.5, color="red")
            axes[1].axvline(len(list_block) - iter_length - 0.5, color="red")
            axes[0].axvline(len(list_grid) - (iter_length * 2) - 0.5, color="red")
            axes[1].axvline(len(list_block) - (iter_length * 2) - 0.5, color="red")
            plt.savefig("grid_block.pdf")

    def _parse_ncu_output(self, filepath=None) -> Application:
        """Parses the console output of Nsight Compute
        Returns an Application object filled with kernels and their metrics.
        """
        if filepath is None:
            filepath = self.filepath
        app = self._create_app()
        kernel_index = 0
        with open(filepath, "r", encoding="utf-8") as file:
            lines = file.readlines()
            for index, line in enumerate(lines):
                if self._verbose:
                    print(f"\rParsing {self.file_name}: {index+1}/{len(lines)}", end="")
                # find beginning of kernel metrics list
                if ("----" in line) and ("Metric Name" not in lines[index + 1]):
                    lines[index] = ""  # remove first line

                    # Search for metric name in previous lines
                    if "Metric Name" in lines[index - 1]:
                        split_txt = lines[index - 4].split(",")
                    else:
                        split_txt = lines[index - 2].split(",")

                    # Search for date in next line
                    for split_idx, split in enumerate(split_txt):
                        if "Context" in split:
                            ctx_idx = split_idx
                        try:
                            # If date found, add kernel info to kernel dict
                            if bool(datetime.strptime(split, " %Y-%b-%d %H:%M:%S")):
                                kernel_index += 1
                                new_kernel = Kernel(
                                    index=kernel_index,
                                    name=",".join(split_txt[:ctx_idx]).lstrip(),
                                    context=split_txt[split_idx + 1][1:],
                                    stream=split_txt[split_idx + 2][1:-1],
                                    device=app.devices[0],  # TODO find out what device
                                )
                                new_kernel.date = split_txt[split_idx][1:]
                                break
                        except ValueError:
                            pass  # If date not found, continue searching
                    else:  # If date not found, use Context index
                        kernel_index += 1
                        try:
                            device_id = int(split_txt[ctx_idx + 2][1:])
                            c_capability = split_txt[ctx_idx + 3][1:]
                        except ValueError:
                            device_id = 0
                            c_capability = "0.0"

                        new_kernel = Kernel(
                            index=kernel_index,
                            name=",".join(split_txt[:ctx_idx]).lstrip(),
                            context=split_txt[ctx_idx][1:],
                            stream=split_txt[ctx_idx + 1][1:],
                            device=app.devices[device_id],
                        )

                    # Search for kernel dimensions in name
                    matches = re.findall(
                        r"\((\d+), (\d+), (\d+)\)x\((\d+), (\d+), (\d+)\)",
                        new_kernel.name,
                    )
                    if matches:
                        new_kernel.grid_dims = list(
                            int(value) for value in matches[0][:3]
                        )
                        new_kernel.block_dims = list(
                            int(value) for value in matches[0][3:]
                        )

                    # Parse kernel metrics from next line
                    for index2, metric_line in enumerate(lines[index + 1 :]):
                        if "----" in metric_line:  # find end of kernel metrics list
                            lines[index + index2 + 1] = ""  # remove line
                            break
                        # Parse metric line and add result to new_kernel
                        parts = metric_line.split()
                        if len(parts) == 3:
                            new_kernel.add_result(
                                parts[0], parts[1], parts[2].replace(",", "")
                            )
                        elif len(parts) == 2:
                            new_kernel.add_result(
                                parts[0], "", parts[1].replace(",", "")
                            )
                        else:
                            raise ValueError("Invalid metric line: " + metric_line)

                    # Add kernel to application
                    app.add_kernel(new_kernel, device_id=device_id)

            if self._verbose:
                print()

        return app
