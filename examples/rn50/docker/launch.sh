#!/bin/bash
docker run --gpus device=0 --rm -it \
    -v /auto/pdelestrac/WORK/ml-profiling-workloads/DeepLearningExamples/PyTorch/Classification/ConvNets:/workspace/rn50_pt \
    -v ./docker:/workspace/docker \
    -v ./results:/workspace/results \
    -v /auto/pdelestrac/WORK/ml-profiling-workloads/gpu-energy-monitor:/workspace/gpu-energy-monitor\
    -v /datasets:/datasets \
    --shm-size 80G -e LD_LIBRARY_PATH=/usr/local/cuda/lib64 \
    rn50_pt bash -c "cd /workspace/gpu-energy-monitor && make clean && make monitor && cd /workspace/rn50_pt && ../docker/resnet50_run.sh"