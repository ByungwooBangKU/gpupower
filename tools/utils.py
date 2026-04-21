"""
This file contains utility functions for working with Nsight Compute reports (.ncu-rep).
"""

import sys
import warnings
from typing import List
import numpy as np

# Before using this module, its path need to be added to PYTHONPATH
# For MICGPU: `export PYTHONPATH=$PYTHONPATH:/opt/nvidia/nsight-compute/2023.1.0/extras/python`
try:
    NCU_REPORT = True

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

SUPPORTED_LAYERS = {
    "conv2d": ["conv2d", "convolution"],
    "bn": ["batch_norm"],
    "relu": ["relu"],
    "maxpool": ["max_pool2d"],
    "avgpool": ["avg_pool2d", "adaptive_avg_pool2d"],
    "fc": ["linear"],
    "softmax": ["softmax"],
    "cross_entropy": ["cross_entropy_loss"],
    "div": ["div"],
    "add": ["add"],
}

SUPPORTED_BACKWARD_LAYERS = {
    "conv2d_bw": ["ConvolutionBackward"],
    "bn_bw": ["BatchNormBackward", "CudnnBatchNormBackward"],
    "relu_bw": ["ReluBackward"],
    "maxpool_bw": ["MaxPool2DWithIndicesBackward"],
    "avgpool_bw": ["MeanBackward"],
    "fc_bw": ["AddmmBackward"],
    "softmax_bw": ["LogSoftmaxBackward"],
    "cross_entropy_bw": ["NllLossBackward"],
    "div_bw": ["DivBackward"],
    "add_bw": ["AddBackward"],
    "accumulate_grad": ["AccumulateGrad"],
}

def parse_ncu_report(filepath: str) -> List[dict]:
    """
    Parses the report of Nsight Compute (.ncu-rep) and returns a dict with the parsed information.

    Args:
        filepath (str): The path to the Nsight Compute report file (.ncu-rep).

    Returns:
        dict: A dictionary containing the parsed information from the Nsight Compute report.

    Raises:
        ValueError: If a metric is not found in the report file.

    """
    # Load the report
    context = ncu_report.load_report(file_name=filepath)

    # Create a list of kernels
    kernels = []

    # For all ranges
    num_ranges = context.num_ranges()
    for r_index in range(num_ranges):
        raw_range = context.range_by_idx(r_index)

        # For all actions in the range
        num_actions = raw_range.num_actions()
        for a_index in range(num_actions):
            raw_action = raw_range.action_by_idx(a_index)

            # Create a new kernel
            new_kernel = {
                "index": a_index,
                "name": raw_action.name(),
                "context": r_index,
            }

            # Get the metrics and filter out the empty ones
            metrics_names = list(raw_action.metric_names())
            metrics_names = [m_name.replace(" ", "") for m_name in metrics_names]
            metrics_names = [m_name for m_name in metrics_names if m_name != ""]
            metrics_names = [m_name for m_name in metrics_names if len(m_name) != 0]

            # For all metrics
            for m_name in metrics_names:
                metric = raw_action.metric_by_name(m_name)
                if metric is None:
                    print(type(m_name), len(m_name), metrics_names)
                    raise ValueError(f"Metric {m_name} not found in file {filepath}.")
                if "metrics" not in new_kernel:
                    new_kernel["metrics"] = {}
                if m_name not in new_kernel["metrics"]:
                    new_kernel["metrics"][m_name] = []
                new_kernel["metrics"][m_name].append(metric.value() if metric.has_value() else np.nan)
            try:
                new_kernel["grid_dims"] = [
                    int(raw_action.metric_by_name("launch__grid_dim_x").value()),
                    int(raw_action.metric_by_name("launch__grid_dim_y").value()),
                    int(raw_action.metric_by_name("launch__grid_dim_z").value()),
                ]
                new_kernel["block_dims"] = [
                    int(raw_action.metric_by_name("launch__block_dim_x").value()),
                    int(raw_action.metric_by_name("launch__block_dim_y").value()),
                    int(raw_action.metric_by_name("launch__block_dim_z").value()),
                ]
            except AttributeError:
                new_kernel["grid_dims"] = None
                new_kernel["block_dims"] = None

            # Append the new kernel
            kernels.append(new_kernel)

    return kernels