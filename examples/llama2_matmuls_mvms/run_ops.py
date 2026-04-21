#!/bin/python
"""
Script to run matrix multiplications (matmuls) using PyTorch.

This script allows you to run matrix multiplications on a GPU device using PyTorch.
It takes CLI arguments to specify GPU device ID, matrix sizes, delay, repeat count, ...
The script also supports enabling an energy monitor to measure power consumption of the execution.

Usage:
    python run_ops.py [-h] [-d DEVICE_ID] [-delay DELAY] [-mA MATRIXA] [-mB MATRIXB]
                      [-r REPEAT] [-0] [-o OUTPUT] [--monitor_path MONITOR_PATH]

Arguments:
    -h, --help                  Show the help message and exit.
    -d DEVICE_ID, --device_id   ID of the GPU device to use. (default: 0)
    -delay DELAY                Delay (ms) to wait before executing the operation. (default: 0)
    -mA MATRIXA                 Size of matrix A (can also be a vector by setting a dimension to 1).
    -mB MATRIXB                 Size of matrix B (can also be a vector by setting a dimension to 1).
    -r REPEAT                   Number of times to repeat the operation. (default: 1)
    -0, --no-monitor            Do not start the energy monitor.
    -o OUTPUT                   Power trace output file name. (default: test)
    --monitor_path MONITOR_PATH Path to the monitor executable. (default: ./build/run_monitor)
"""

import os
import signal
import argparse
import warnings
from time import sleep
import subprocess
import logging
import torch

# Arguments for the CLI
parser = argparse.ArgumentParser()
parser.add_argument(
    "-d",
    "--device_id",
    type=int,
    default=0,
    help="ID of the GPU device to use.",
)
parser.add_argument(
    "-delay",
    "--delay",
    type=int,
    default=0,
    help="Delay (ms) to wait before executing the operation.",
)
parser.add_argument(
    "-mA",
    "--matrixA",
    type=str,
    help="Size of matrix A (can also be a vector by setting a dimension to 1).",
)
parser.add_argument(
    "-mB",
    "--matrixB",
    type=str,
    help="Size of matrix B (can also be a vector by setting a dimension to 1).",
)
parser.add_argument(
    "-r",
    "--repeat",
    type=int,
    default=1,
    help="Number of times to repeat the operation.",
)
parser.add_argument(
    "-0",
    "--no-monitor",
    default=False,
    action="store_true",
    help="Do not start the energy monitor.",
)
parser.add_argument(
    "-o",
    "--output",
    default="test",
    type=str,
    help="Power trace output file name.",
)
parser.add_argument(
    "--monitor_path",
    default="./build/run_monitor",
    type=str,
    help="Path to monitor executable.",
)
parser.add_argument(
    "-json",
    "--do_json_profile",
    default=False,
    action="store_true",
    help="Do not start the energy monitor.",
)
args = parser.parse_args()

# Get GPU from device id
device = torch.device(f"cuda:{args.device_id}" if torch.cuda.is_available() else "cpu")
if device == "cpu":
    warnings.warn("No GPUs found. Device is set to CPU.")
torch.cuda.set_device(device)

# Parse matrix A and B sizes
matrixA_size = tuple(map(int, args.matrixA.split(",")))
matrixB_size = tuple(map(int, args.matrixB.split(",")))

# Allocate inputs to GPU
inpA = torch.rand(matrixA_size).to(device)
inpB = torch.rand(matrixB_size).to(device)

# Enable power monitor if needed
if not args.no_monitor:
    logging.info("Starting energy monitor")
    CMD = [args.monitor_path, str(args.device_id), args.output.replace(".csv", "")]
    p = subprocess.Popen(CMD)
    logging.info("Energy monitor started with PID %s", p.pid)

# Enable JSON profiler
if args.do_json_profile:
    profiler = torch.profiler.profile(
        use_cuda=True,
        profile_memory=True,
        record_shapes=True,
        with_stack=True,
        on_trace_ready=torch.profiler.tensorboard_trace_handler(
            dir_name="logs",
            worker_name=f"{args.output.replace('.csv', '').replace('/', '').replace('logs', '').replace('.', '')}_json",
        ),
    )
    profiler.start()

# Wait if needed
if args.delay > 0:
    sleep(args.delay / 1000)

# Execute MMM/MVM for X times
for _ in range(args.repeat):
    outp = torch.matmul(inpA, inpB)

# Wait for the GPU to be done
torch.cuda.synchronize()

# Wait if needed
if args.delay > 0:
    sleep(args.delay / 1000)

# Stop JSON profiler
if args.do_json_profile:
    profiler.stop()

# Stop the energy monitor
if not args.no_monitor:
    logging.info("Stopping energy monitor")
    os.kill(p.pid, signal.SIGINT)
