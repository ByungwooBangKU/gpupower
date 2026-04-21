#!/bin/python
"""
This script performs power profiling for a specified HuggingFace LLM on a GPU.

Usage:
    python llm.py [options]

Options:
    -d, --device_id <int>       ID of the GPU device to use. Default is 0.
    -delay, --delay <int>       Delay (ms) to wait before executing the inference.
                                Default is 500 ms.
    -r, --repeat <int>          Number of times to repeat the inference. Default is 1.
    -0, --no_monitor            Do not start the energy monitor. Default is False.
    --monitor_path <str>        Path to monitor executable.
                                Default is "../../monitor/build/run_monitor".
    -json, --do_json_profile    Enable JSON profiling. Default is False.
    --model <str>               HF LLM model to run. This argument is required.
    --cache_dir <str>           Directory to cache the model and tokenizer. Default is None.
    --log_dir <str>             Directory to save logs and profiles. Default is "logs".
    -ncu, --do_ncu_profile      Enable NCU profiling. Default is False.

Arguments:
    args.device_id (int): ID of the GPU device to use.
    args.delay (int): Delay in milliseconds before executing the inference.
    args.repeat (int): Number of times to repeat the inference.
    args.no_monitor (bool): Flag to disable the energy monitor.
    args.monitor_path (str): Path to the monitor executable.
    args.do_json_profile (bool): Flag to enable JSON profiling.
    args.model (str): Name of the LLM model to run.
    args.cache_dir (str): Directory to cache the model and tokenizer.
    args.log_dir (str): Directory to save logs and profiles.
    args.do_ncu_profile (bool): Flag to enable NCU profiling.
"""

import os
import argparse
from pathlib import Path
from time import sleep
import logging
import subprocess
import signal
import warnings
from time import time
import json

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, LlamaTokenizer
from datetime import datetime

from cuda import cuda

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
    default=500,
    help="Delay (ms) to wait before executing the inference.",
)
parser.add_argument(
    "-r",
    "--repeat",
    type=int,
    default=1,
    help="Number of times to repeat the inference.",
)
parser.add_argument(
    "-0",
    "--no_monitor",
    default=False,
    action="store_true",
    help="Do not start the energy monitor.",
)
parser.add_argument(
    "--monitor_path",
    default="../../monitor/build/run_monitor",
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
parser.add_argument(
    "--model",
    type=str,
    help="llm model to run",
    required=True,
)
parser.add_argument(
    "--cache_dir",
    type=str,
    help="Directory to cache the model and tokenizer.",
    default=None,
)
parser.add_argument(
    "--log_dir",
    type=str,
    help="Directory to save logs and profiles.",
    default="logs",
)
parser.add_argument(
    "-ncu",
    "--do_ncu_profile",
    default=False,
    action="store_true",
    help="Enable NCU profiling.",
)
parser.add_argument(
    "--max_trace_time",
    type=int,
    default=None,
    help="Maximum trace time for profiling in seconds.",
)
args = parser.parse_args()

# Get GPU from device id
cuid = "cuda:" + str(args.device_id)
device = torch.device(cuid) if torch.cuda.is_available() else "cpu"
if device == "cpu":
    warnings.warn("No GPUs found. Device is set to CPU.")
torch.cuda.set_device(device)

# Logs
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
model_basename = os.path.basename(args.model)
logfilepath = f"{args.log_dir}/{model_basename}_{args.device_id}_{timestamp}"
total_repeats = args.repeat

# Prepare input, loading model and tokenizer
# We chose an input of 128 tokens as it is around the average
# length of the samples used in MLPerf Inference llama2 benchmark
# (see https://mlcommons.org/2024/03/mlperf-llama2-70b/)
INPUT_SENTENCE = "Lorem ipsum dolor sit amet, consectetur adipiscing elit. Cras ut rhoncus augue, eu lobortis ligula. Sed non mi ultrices, euismod risus sit amet, placerat tortor. Mauris ac eleifend dui, sed elementum quam. Pellentesque eleifend, elit quis condimentum ornare, magna nisi lacinia enim, sit amet condimentum purus lacus eu lectus. Integer eget sapien in eros aliquam mattis ut in mi. Sed mattis turpis pulvinar malesuada rhoncus. In viverra test."

cache_dir = (
    args.cache_dir
    if args.cache_dir is not None
    else f"{Path(__file__).parent.resolve()}/.cache"
)
if "Llama-2" in args.model:
    mpt_tok = LlamaTokenizer.from_pretrained(
        args.model, low_cpu_mem_usage=True, cache_dir=cache_dir
    )
else:
    mpt_tok = AutoTokenizer.from_pretrained(
        args.model, low_cpu_mem_usage=True, cache_dir=cache_dir
    )
mpt_tok.pad_token = mpt_tok.eos_token
mpt_model = AutoModelForCausalLM.from_pretrained(
    args.model, device_map=cuid, low_cpu_mem_usage=True, cache_dir=cache_dir
)
mpt_prompt = mpt_tok(INPUT_SENTENCE, return_tensors="pt")  # tokenizer

# Preheat the GPU
if not args.do_ncu_profile:
    for _ in range(10):
        mpt_out = mpt_model(**mpt_prompt.to(cuid))
    # Wait for the GPU to be done
    torch.cuda.synchronize(cuid)

# Enable power monitor if needed
if not args.no_monitor:
    logging.info("Starting energy monitor")
    CMD = [args.monitor_path, str(args.device_id), logfilepath]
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
            worker_name=f"{logfilepath.replace('logs', '.')}_json",
        ),
    )
    profiler.start()

# Wait if needed
if args.delay > 0:
    sleep(args.delay / 1000)

# Enable NCU profiler
if args.do_ncu_profile:
    cuda.cuProfilerStart()

# Start a timer for time limit guardrail (except for Nsight Compute)
if not args.do_ncu_profile and args.max_trace_time is not None:
    start_time = time()

# Execute inference for X times
for i in range(args.repeat):
    mpt_out = mpt_model(**mpt_prompt.to(cuid))
    # Test if the time limit has been reached
    if not args.do_ncu_profile and args.max_trace_time is not None:
        if time() - start_time >= args.max_trace_time:
            total_repeats = i+1 # remember the number of repeats
            break


# Wait for the GPU to be done
torch.cuda.synchronize(cuid)

# Stop NCU profiler
if args.do_ncu_profile:
    cuda.cuProfilerStop()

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

# Write the real number of repeats if it is different from expected
if total_repeats != args.repeat:
    json_settings_file = f"{model_basename}_{args.log_dir}.json"
    settings = json.load(open(json_settings_file, encoding='utf-8'))
    if args.do_json_profile:
        settings['json_repeats'] = total_repeats
    if not args.no_monitor:
        settings['power_repeats'] = total_repeats
    with open(json_settings_file, 'w', encoding='utf-8') as f:
        json.dump(settings, f, indent=4)
