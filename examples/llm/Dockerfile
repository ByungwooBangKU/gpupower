FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-devel

RUN apt-get update && apt-get install -y \
    python3 python3-dev python3-pip \
    cuda-nsight-compute-12-1 cuda-cudart-dev-12-1

RUN pip3 install transformers
RUN pip3 install 'accelerate>=0.26.0'
RUN pip3 install cuda-python