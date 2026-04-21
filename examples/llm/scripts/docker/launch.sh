#!/bin/bash
MONITOR_PATH=/auto/pdelestrac/WORK/gpu-power-experiments/monitor

docker run --rm -it --gpus device=1 \
    -v $PWD:/app \
    -e HF_TOKEN=${HF_TOKEN} \
    -v $MONITOR_PATH:/monitor \
    gpu_exp_llm bash -c "huggingface-cli login --token $HF_TOKEN && cd /monitor && make clean && make all && cd /app && bash ./scripts/run.sh /monitor/build/run_monitor"