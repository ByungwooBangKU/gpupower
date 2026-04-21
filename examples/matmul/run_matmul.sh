#!/bin/bash

set -x

SIZE=8192
DEVICE=0

# Base directory
BASE_DIR=$(pwd)
MONITOR_DIR=../../monitor
DATE=$(date '+%Y%m%d%H%M%S')

# Metrics
metrics="l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_ld_lookup_hit.sum,l1tex__t_sectors_pipe_tex_mem_surface_op_ld_lookup_hit.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_ld_lookup_miss.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_st_lookup_hit.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st_lookup_hit.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_st_lookup_miss.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st_lookup_miss.sum,lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum,lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum,lts__t_sectors_srcunit_tex_op_write_lookup_hit.sum,lts__t_sectors_srcunit_tex_op_write_lookup_miss.sum,dram__sectors_read.sum,dram__sectors_write.sum,sm__sass_data_bytes_mem_shared_op_ld,sm__sass_data_bytes_mem_shared_op_st"

# Compile matmul
make all

# Power trace
while [ $SIZE -ge 8192 ]
do
    for i in $(seq 1 1 10)
    do
        ./matrixMul -device=$DEVICE -wA=$SIZE -hA=$SIZE -wB=$SIZE -hB=$SIZE
        mv power_0.csv ${BASE_DIR}/results/matmul_${SIZE}_${i}_${DATE}.csv
    done

    # NCU trace
    ncu -f --target-processes all \
        --clock-control none \
        --profile-from-start no \
        -o "matmul_${DATE}" \
        --metrics ${metrics} \
        --replay-mode kernel \
        ./matrixMul -device=$DEVICE -wA=$SIZE -hA=$SIZE -wB=$SIZE -hB=$SIZE
    mv *.ncu-rep ${BASE_DIR}/results/matmul_${SIZE}_${i}_${DATE}.ncu-rep

    SIZE=$((SIZE / 2))
done