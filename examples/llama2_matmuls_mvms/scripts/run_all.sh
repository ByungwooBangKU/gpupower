#!/bin/bash

# Parameters for execution
DEVICE=0 # GPU device ID
MONITOR_PATH="../../monitor/build/run_monitor" # Path to the monitor
REPEATS=10000 # how many times to repeat the Matmul execution
DELAY=500 # delay between the start of the power monitor and start of execution

# Needed metrics to evaluate the energy breakdown
metrics="l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_ld_lookup_hit.sum,l1tex__t_sectors_pipe_tex_mem_surface_op_ld_lookup_hit.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_ld_lookup_miss.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_st_lookup_hit.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st_lookup_hit.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_st_lookup_miss.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st_lookup_miss.sum,lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum,lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum,lts__t_sectors_srcunit_tex_op_write_lookup_hit.sum,lts__t_sectors_srcunit_tex_op_write_lookup_miss.sum,dram__sectors_read.sum,dram__sectors_write.sum,sm__sass_data_bytes_mem_shared_op_ld,sm__sass_data_bytes_mem_shared_op_st"

# All dimensions to run using the python script (run_ops.py)
dimensions=(
    "-mA 200,5120 -mB 5120,15360"
    "-mA 200,128 -mB 128,200"
    "-mA 200,200 -mB 200,128"
    "-mA 200,5120 -mB 5120,5120"
    "-mA 200,10240 -mB 10240,13824"
    "-mA 200,13824 -mB 13824,5120"
    "-mA 1,5120 -mB 5120,$((3*5120))"
    "-mA 1,128 -mB 128,400"
    "-mA 1,400 -mB 400,128"
    "-mA 1,5120 -mB 5120,5120"
    "-mA 1,$((2*5120)) -mB $((2*5120)),13824"
    "-mA 1,13824 -mB 13824,5120"
)

# Create a logs folder
mkdir ./logs

# Run each dimension specified
for dimensions in "${dimensions[@]}"; do
    # Isolate dimensions of matrices A and B
    mA_dimensions=$(echo "$dimensions" | awk -F "-mA " '{print $2}' | awk -F " -mB" '{print $1}')
    mB_dimensions=$(echo "$dimensions" | awk -F "-mB " '{print $2}')

    # Create string variables for each dimension
    mA_string="mA_dimensions"
    mB_string="mB_dimensions"

    # Create filename with dimensions and date
    filename="${mA_dimensions//,/_}_${mB_dimensions//,/_}_$(date +%Y%m%d_%H%M%S)"

    echo "Executing: $filename"
    # echo "mA_dimensions: $mA_dimensions"
    # echo "mB_dimensions: $mB_dimensions"

    # RUN JSON profiling
    python ./run_ops.py -d $DEVICE $dimensions -r $REPEATS -delay $DELAY --monitor_path $MONITOR_PATH -o ./logs/$filename -json -0

    # RUN power profiling
    python ./run_ops.py -d $DEVICE $dimensions -r $REPEATS -delay $DELAY --monitor_path $MONITOR_PATH -o ./logs/$filename

    # RUN ncu profiling
    ncu -f --target-processes all \
        --clock-control none \
        -o ${filename}_ncu \
        --metrics ${metrics} \
        --replay-mode kernel \
        python ./run_ops.py -d $DEVICE $dimensions -0
done


