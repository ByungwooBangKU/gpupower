#!/bin/bash

# TODO change this path to point to your cloned monitor repo
MONITOR_PATH=/auto/pdelestrac/WORK/gpu-power-experiments/monitor

docker run --gpus device=1 --rm -it \
    -v .:/app \
    -v $MONITOR_PATH:/monitor \
    --shm-size 80G -e LD_LIBRARY_PATH=/usr/local/cuda/lib64 \
    pytorch/pytorch:2.0.0-cuda11.7-cudnn8-devel bash -c "apt update && apt upgrade -y && apt install -y cuda-nsight-compute-11-7 cuda-cudart-dev-11-7 && ncu -v && cd /monitor && make clean && make all && cd /app/ && ./scripts/run_all.sh"