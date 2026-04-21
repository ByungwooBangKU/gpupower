#!/bin/bash

set -x

mkdir -p output
mkdir -p energy_logs
rm ckpt*
rm output/*

bsize=512
DSDIR="/datasets"

# Metrics
metrics="l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_ld_lookup_hit.sum,l1tex__t_sectors_pipe_tex_mem_surface_op_ld_lookup_hit.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_ld_lookup_miss.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_st_lookup_hit.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st_lookup_hit.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_st_lookup_miss.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st_lookup_miss.sum,lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum,lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum,lts__t_sectors_srcunit_tex_op_write_lookup_hit.sum,lts__t_sectors_srcunit_tex_op_write_lookup_miss.sum,dram__sectors_read.sum,dram__sectors_write.sum,smsp__sass_data_bytes_mem_shared,sm__sass_data_bytes_mem_shared"

while [ $bsize -ge 128 ]
do
    # Run power profiling (10 times)
    for i in $(seq 1 1 10)
    do
        # Generate a unique job id
        SLURM_JOB_ID=`date '+%Y%m%d%H%M%S'`
        echo "Running ${i} (id:${SLURM_JOB_ID}) (bsize=${bsize})..."

        # Run energy profiling
        python ./main.py \
        --job_id "${SLURM_JOB_ID}_${i}" \
        --arch resnet50 \
        -j 1 --epochs 1 \
        --training-only \
        --no-checkpoints \
        -b $bsize \
        --prof 6 \
        --gpu_name v100 \
        --do_energy_profile \
        --energy_profile_delay_ms 5000 \
        --gpu_id 0 \
        --no-bench $DSDIR/imagenet

        # Move the csv file to /workspace/results
        mv resnet50*.csv /workspace/results/.

    done

    # Run NCU profiling
    CUDA_LAUNCH_BLOCKING=1 ncu -f --target-processes all \
    --clock-control none \
    --profile-from-start no \
    -o "v100_${bsize}_fp_eager_ncu_${SLURM_JOB_ID}_${i}" \
    --metrics ${metrics} \
    --replay-mode application \
    python ./main.py \
    --job_id "${SLURM_JOB_ID}_${i}" \
    --arch resnet50 \
    -j 1 --epochs 1 \
    --training-only \
    --no-checkpoints \
    -b $bsize \
    --prof 6 \
    --gpu_name v100 \
    --do_ncu_profile \
    --gpu_id 0 \
    --no-bench $DSDIR/imagenet

    # Find the latest ncu-rep file in .
    ncu_file=$(ls -t *.ncu-rep | head -1)
    # Move the ncu-rep file to /workspace/results
    mv $ncu_file /workspace/results/.

    bsize=$((bsize/2))
done