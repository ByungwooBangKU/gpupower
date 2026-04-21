#!/bin/bash

# Parameters for execution
DEVICE=0 # GPU device ID
HERE="$(dirname "$(realpath "$0")")"
JSON_REPEATS=1
POWER_REPEATS=1000
NCU_REPEATS=1
DELAY=0.5

# Default path to the monitor
DEFAULT_MONITOR_PATH="${HERE}/../../monitor/build/run_monitor"
MONITOR_PATH="${1:-$DEFAULT_MONITOR_PATH}"
# Optional log directory
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOGDIR="logs/${TIMESTAMP}"
mkdir -p ${LOGDIR}

# Needed metrics to evaluate the energy breakdown
metrics="l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_ld_lookup_hit.sum,l1tex__t_sectors_pipe_tex_mem_surface_op_ld_lookup_hit.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_ld_lookup_miss.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_st_lookup_hit.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st_lookup_hit.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_st_lookup_miss.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st_lookup_miss.sum,lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum,lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum,lts__t_sectors_srcunit_tex_op_write_lookup_hit.sum,lts__t_sectors_srcunit_tex_op_write_lookup_miss.sum,dram__sectors_read.sum,dram__sectors_write.sum,sm__sass_data_bytes_mem_shared_op_ld,sm__sass_data_bytes_mem_shared_op_st"

# All dimensions to run using the python script (run_ops.py)
models=(
    "meta-llama/Llama-3.2-1B"
    "meta-llama/Llama-3.2-3B"
    "meta-llama/Meta-Llama-3-8B"
    "meta-llama/Meta-Llama-3-70B"
)

# Run each dimension specified
for model in "${models[@]}"; do
    # Create filename with dimensions and date
    echo "Executing: $model"
    filename="$(basename ${model})"

    # Create a JSON file named with filename and timestamp
    json_file="${LOGDIR}/${filename}_${TIMESTAMP}.json"
    JSON_FMT='{"json_repeats":%s,"power_repeats":%s,"ncu_repeats":%s,"delay":%s}\n'
    printf "$JSON_FMT" "$JSON_REPEATS" "$POWER_REPEATS" "$NCU_REPEATS" "$DELAY" >> $json_file

    # RUN JSON profiling (no power monitor)
    python llm.py -d $DEVICE -r $JSON_REPEATS --model $model --monitor_path $MONITOR_PATH --log_dir $LOGDIR -json -0 --max_trace_time 300

    # RUN power profiling
    python llm.py -d $DEVICE -r $POWER_REPEATS --model $model --monitor_path $MONITOR_PATH --log_dir $LOGDIR --max_trace_time 300

    # RUN ncu profiling
    ncu -f --target-processes all \
        --profile-from-start no \
        --clock-control none \
        -o "${LOGDIR}/${filename}_${DEVICE}_${TIMESTAMP}_ncu" \
        --metrics ${metrics} \
        --replay-mode application \
        python llm.py -d $DEVICE --model $model -0 -ncu -r $NCU_REPEATS

done