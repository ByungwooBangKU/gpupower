import os
import subprocess
from typing import List, Union
import traceback

import tqdm
import numpy as np
import pandas as pd

from matplotlib import pyplot as plt

# ------------------------------
# Constants
# ------------------------------

# Benchmark types
BENCH_LD = "ld"
BENCH_ST = "st"
BENCH_LD_ADD = "ld_add"
BENCH_LD_DIV = "ld_div"
BENCH_LD_ADD_ST = "ld_add_st"
BENCH_SH_MEM = "sh_mem"

# Memory benchmarks
LOAD_FROM_L1    = 1
LOAD_FROM_L2    = 2
LOAD_FROM_DRAM  = 0

L1_CACHE = "l1"
L2_CACHE = "l2"
NO_CACHE = "dram"
SH_MEM = "sh_mem"
DICT_CACHE = {
    L1_CACHE: LOAD_FROM_L1,
    L2_CACHE: LOAD_FROM_L2,
    NO_CACHE: LOAD_FROM_DRAM,
    SH_MEM: LOAD_FROM_L1,
}

# Warmup / second loop
SECOND_LOOP_ENABLE  = 1
SECOND_LOOP_DISABLE = 0

# Compile parameters
DICT_SIZE_N = "size_n"
DICT_STRIDE_SIZE = "stride_size"
DICT_REPEAT_SECOND_LOOP = "repeat_second_loop"
DICT_N_BLOCKS = "n_blocks"
DICT_THREADS_PER_BLOCK = "threads_per_block"
DICT_RANDOM_ACCESSES = "random_accesses"

# CSV power headers
M_TRACES_TIME = "Time (s)"
M_TRACES_PWR  = "Power (mW)"
M_TRACES_TEMP = "Temperature(°C)"
M_TRACES_CLK  = "GPU clock speed (MHz)"

# CSV headers (new monitor)
M_TRACES_TIME_ALT = "time"
M_TRACES_PWR_ALT  = "power"
M_TRACES_TEMP_ALT = "temperature"
M_TRACES_CLK_ALT  = "clock"

# V100 parameters
NUMBER_OF_SMS = 80
MIN_N_BLOCKS = 0
POWER_THRESHOLD = 0

# Metrics
L1_READ_HITS_METRICS = [
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum", # global load hit
    "l1tex__t_sectors_pipe_lsu_mem_local_op_ld_lookup_hit.sum", # local load hit
    "l1tex__t_sectors_pipe_tex_mem_surface_op_ld_lookup_hit.sum" # global atomic hit
]
L1_READ_MISSES_METRICS = [
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum", # global load miss
    "l1tex__t_sectors_pipe_lsu_mem_local_op_ld_lookup_miss.sum" # local load miss
]
L1_WRITE_HITS_METRICS = [
    "l1tex__t_sectors_pipe_lsu_mem_global_op_st_lookup_hit.sum", # global store hit
    "l1tex__t_sectors_pipe_lsu_mem_local_op_st_lookup_hit.sum" # local store hit
]
L1_WRITE_MISSES_METRICS = [
    "l1tex__t_sectors_pipe_lsu_mem_global_op_st_lookup_miss.sum", # global store miss
    "l1tex__t_sectors_pipe_lsu_mem_local_op_st_lookup_miss.sum" # local store miss
]
L1_METRICS_LIST = (
    L1_READ_HITS_METRICS
    + L1_READ_MISSES_METRICS
    + L1_WRITE_HITS_METRICS
    + L1_WRITE_MISSES_METRICS
)
L1_METRICS = ",".join(L1_METRICS_LIST)


L2_READ_HITS_METRICS = [
    "lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum"
]
L2_READ_MISSES_METRICS = [
    "lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum"
]
L2_WRITE_HITS_METRICS = [
    "lts__t_sectors_srcunit_tex_op_write_lookup_hit.sum"
]
L2_WRITE_MISSES_METRICS = [
    "lts__t_sectors_srcunit_tex_op_write_lookup_miss.sum"
]
L2_METRICS_LIST = (
    L2_READ_HITS_METRICS
    + L2_READ_MISSES_METRICS
    + L2_WRITE_HITS_METRICS
    + L2_WRITE_MISSES_METRICS
)
L2_METRICS = ",".join(L2_METRICS_LIST)

DRAM_READ_METRICS = [
    "dram__sectors_read.sum"
]
DRAM_WRITE_METRICS = [
    "dram__sectors_write.sum"
]
DRAM_METRICS_LIST = DRAM_READ_METRICS + DRAM_WRITE_METRICS
DRAM_METRICS = ",".join(DRAM_METRICS_LIST)

SHMEM_READ_METRICS = [
    "sm__sass_data_bytes_mem_shared_op_ld.sum",
    ]
SHMEM_WRITE_METRICS = [
    "sm__sass_data_bytes_mem_shared_op_st.sum",
]
SHMEM_METRICS_LIST = SHMEM_READ_METRICS + SHMEM_WRITE_METRICS
SHMEM_METRICS = ",".join(SHMEM_METRICS_LIST)

ALL_METRICS = L1_METRICS + "," + L2_METRICS + "," + DRAM_METRICS + "," + SHMEM_METRICS
DICT_METRICS = {L1_CACHE: L1_METRICS, L2_CACHE: L2_METRICS, NO_CACHE: DRAM_METRICS, SH_MEM: SHMEM_METRICS}

################################################################################

class EnergySweep:

    def __init__(
        self, gpu_id, size_n, stride_size, repeat_second_loop, load_from, n_blocks,
        threads_per_block, n_runs, log_dir, bench_type, static_window,
        random_accesses=False, custom_build_dir=False, new_monitor=False
    ):
        # Check parameters
        if stride_size is None:
            stride_size = [0]
        elif isinstance(stride_size, list):
            for s in stride_size:
                if s is None:
                    stride_size = [0]
                    break
            else:
                stride_size = [s for s in stride_size if s is not None]
        else:
            stride_size = [stride_size]

        self.params = {}
        self.params[DICT_SIZE_N] = size_n
        self.params[DICT_STRIDE_SIZE] = stride_size
        self.params[DICT_REPEAT_SECOND_LOOP] = repeat_second_loop
        self.params[DICT_N_BLOCKS] = n_blocks
        self.params[DICT_THREADS_PER_BLOCK] = threads_per_block
        self.params[DICT_RANDOM_ACCESSES] = 1 if random_accesses else 0

        self.gpu_id = gpu_id
        self.load_from = load_from
        self.n_runs = n_runs
        self.bench_type = bench_type
        self.static_window = static_window
        self.new_monitor = new_monitor

        self.logdir = log_dir
        if custom_build_dir:
            self.bin_dir = self.logdir+"/bin"
            self.compile_logs = self.logdir+"/bin/compile.log"
        else:
            self.bin_dir = "build/bin"
            self.compile_logs = "build/compile.log"

        if not os.path.exists(self.logdir):
            os.makedirs(self.logdir)
        if not os.path.exists(self.bin_dir):
            os.makedirs(self.bin_dir)

        self.tot_runs = (
            len(size_n) * len(stride_size) * len(repeat_second_loop) * len(n_blocks) * len(threads_per_block)
            * (1 + n_runs) # metrics run + n_runs
            * 2 # warmup + second loop
        )
        print(f"Total runs: {self.tot_runs}")

    def sweep(self, force_run=False, force_compile=False, force_metrics=False, replay_mode="application"):
        try:
            progress_bar = tqdm.tqdm(total=self.tot_runs)
            for size_n in self.params[DICT_SIZE_N]:
                for stride_size in self.params[DICT_STRIDE_SIZE]:
                    for n_second_loop in  self.params[DICT_REPEAT_SECOND_LOOP]:
                        for n_blocks in self.params[DICT_N_BLOCKS]:
                            for threads_per_block in self.params[DICT_THREADS_PER_BLOCK]:
                                # Filter stride size
                                if stride_size == 0:
                                    if threads_per_block < 4:
                                        stride = 4
                                    else:
                                        stride = threads_per_block
                                else:
                                    stride = stride_size

                                name_format = f"{size_n}_{stride}_{n_second_loop}_{n_blocks}_{threads_per_block}"

                                # Warmup RUN
                                bin_exec = f"{self.bin_dir}/{self.bench_type}_warmup_g{self.gpu_id}_{name_format}"
                                bin_exec_metrics = f"{bin_exec}_metrics"
                                compile_microbenchmark(
                                    gpu_id=self.gpu_id,
                                    load_2=SECOND_LOOP_DISABLE,
                                    size_n=size_n,
                                    stride_size=stride,
                                    repeat_second_loop=n_second_loop,
                                    load_from=DICT_CACHE[self.load_from],
                                    n_blocks=n_blocks,
                                    threads_per_block=threads_per_block,
                                    bin_exec=bin_exec,
                                    bench_type=self.bench_type,
                                    no_delay=False,
                                    compile_logs=self.compile_logs,
                                    force_compile=force_compile,
                                    new_monitor=self.new_monitor,
                                )
                                compile_microbenchmark(
                                    gpu_id=self.gpu_id, load_2=SECOND_LOOP_DISABLE, size_n=size_n, stride_size=stride,
                                    repeat_second_loop=n_second_loop, load_from=DICT_CACHE[self.load_from], n_blocks=n_blocks,
                                    threads_per_block=threads_per_block, bin_exec=bin_exec_metrics, bench_type=self.bench_type,
                                    compile_logs=self.compile_logs, force_compile=force_compile, no_delay=True, no_monitor=True,
                                )

                                # Energy runs
                                logfile_base = f"{self.logdir}/{self.load_from}_{self.bench_type}_"
                                for i in range(self.n_runs):
                                    runfile = f"{logfile_base}run_warmup_{name_format}_{i}.log"
                                    powerfile = f"{logfile_base}power_warmup_{name_format}_{i}.log"
                                    run_energy(
                                        log_file=runfile,
                                        power_file=powerfile,
                                        bin_exec=bin_exec,
                                        gpu_id=self.gpu_id,
                                        force_run=force_run,
                                        new_monitor=self.new_monitor,
                                    )
                                    progress_bar.update(1)

                                # Metrics run
                                metrics_logfile = f"{logfile_base}metrics_warmup_{name_format}.log"
                                run_metrics(
                                    log_file=metrics_logfile,
                                    bin_exec=bin_exec_metrics,
                                    force_run=force_run,
                                    force_metrics=force_metrics,
                                    replay_mode=replay_mode,
                                )
                                progress_bar.update(1)

                                # Full RUN (warmup + second loop)
                                # Compile energy benchmark
                                bin_exec = f"{self.bin_dir}/{self.bench_type}_full_g{self.gpu_id}_{name_format}"
                                compile_microbenchmark(
                                    gpu_id=self.gpu_id,
                                    load_2=SECOND_LOOP_ENABLE,
                                    size_n=size_n,
                                    stride_size=stride,
                                    repeat_second_loop=n_second_loop,
                                    load_from=DICT_CACHE[self.load_from],
                                    n_blocks=n_blocks,
                                    threads_per_block=threads_per_block,
                                    bin_exec=bin_exec,
                                    bench_type=self.bench_type,
                                    no_delay=False,
                                    compile_logs=self.compile_logs,
                                    force_compile=force_compile,
                                    new_monitor=self.new_monitor,
                                )
                                # Compile metrics benchmark
                                bin_exec_metrics = f"{bin_exec}_metrics"
                                compile_microbenchmark(
                                    gpu_id=self.gpu_id, load_2=SECOND_LOOP_ENABLE, size_n=size_n, stride_size=stride,
                                    repeat_second_loop=n_second_loop, load_from=DICT_CACHE[self.load_from], n_blocks=n_blocks,
                                    threads_per_block=threads_per_block, bin_exec=bin_exec_metrics, bench_type=self.bench_type,
                                    compile_logs=self.compile_logs, force_compile=force_compile, no_delay=True, no_monitor=True,
                                )
                                # Energy runs
                                logfile_base = f"{self.logdir}/{self.load_from}_{self.bench_type}_"
                                for i in range(self.n_runs):
                                    runfile = f"{logfile_base}run_full_{name_format}_{i}.log"
                                    powerfile = f"{logfile_base}power_full_{name_format}_{i}.log"
                                    run_energy(
                                        log_file=runfile,
                                        power_file=powerfile,
                                        bin_exec=bin_exec,
                                        gpu_id=self.gpu_id,
                                        force_run=force_run,
                                        new_monitor=self.new_monitor,
                                    )
                                    progress_bar.update(1)

                                # Metrics run
                                metrics_logfile = f"{logfile_base}metrics_full_{name_format}.log"
                                run_metrics(
                                    log_file=metrics_logfile,
                                    bin_exec=bin_exec_metrics,
                                    force_run=force_run,
                                    force_metrics=force_metrics,
                                    replay_mode=replay_mode,
                                )
                                progress_bar.update(1)
        except Exception as e:
            print(f"Error: {e}")
            traceback.print_exc()
            raise e
        finally:
            progress_bar.close()

    def parse_power_results(self):
        if self.static_window is None:
            self.static_window = [0.5, 4.5]
        results = {}

        for size_n in self.params[DICT_SIZE_N]:
            for stride_size in self.params[DICT_STRIDE_SIZE]:
                for n_second_loop in  self.params[DICT_REPEAT_SECOND_LOOP]:
                    for n_blocks in self.params[DICT_N_BLOCKS]:
                        for threads_per_block in self.params[DICT_THREADS_PER_BLOCK]:
                            # Filter stride size
                            if stride_size == 0:
                                if threads_per_block < 4:
                                    stride = 4
                                else:
                                    stride = threads_per_block
                            else:
                                stride = stride_size

                            name_format = f"{size_n}_{stride}_{n_second_loop}_{n_blocks}_{threads_per_block}"
                            results[name_format] = {}

                            ld_static_warmup_avg_power_per_trace = []
                            ld_static_full_avg_power_per_trace = []
                            ld_warmup_traces = []
                            ld_full_traces = []

                            for i in range(self.n_runs):
                                # Get log files
                                logfile_base = f"{self.logdir}/{self.load_from}_{self.bench_type}_"
                                warmup_file = f"{logfile_base}power_warmup_{name_format}_{i}.log"
                                warmup_df, _ = get_measurements_values(
                                    file_path=warmup_file,
                                    new_monitor=self.new_monitor
                                )
                                full_file = f"{logfile_base}power_full_{name_format}_{i}.log"
                                full_df, _ = get_measurements_values(
                                    file_path=full_file,
                                    new_monitor=self.new_monitor
                                )

                                # Get CSV headers
                                warmup_time_header, warmup_power_header, _, _ = get_csv_headers(warmup_file)
                                full_time_header, full_power_header, _, _ = get_csv_headers(full_file)

                                # Get static window (warmup)
                                w_s_bound = get_static_boundaries(warmup_df, self.static_window)
                                f_s_bound = get_static_boundaries(full_df, self.static_window)

                                static_warmup = warmup_df[(
                                        (warmup_df[warmup_time_header] >= w_s_bound[0])
                                        & (warmup_df[warmup_time_header] <= w_s_bound[1])
                                    )] + warmup_df[(
                                        (warmup_df[warmup_time_header] >= w_s_bound[2])
                                        & (warmup_df[warmup_time_header] <= w_s_bound[3])
                                    )]
                                static_full = full_df[
                                    (
                                        (full_df[full_time_header] >= f_s_bound[0])
                                        & (full_df[full_time_header] <= f_s_bound[1])
                                    )
                                ] + full_df[
                                    (
                                        (full_df[full_time_header] >= f_s_bound[2])
                                        & (full_df[full_time_header] <= f_s_bound[3])
                                    )
                                ]

                                # Save results
                                ld_static_warmup_avg_power_per_trace.append(
                                    static_warmup[warmup_power_header].mean()
                                ) # Save average
                                ld_warmup_traces.append(warmup_df)

                                ld_static_full_avg_power_per_trace.append(
                                    static_full[full_power_header].mean()
                                ) # Save average
                                ld_full_traces.append(full_df)

                            results[name_format]["static_warmup"] = ld_static_warmup_avg_power_per_trace
                            results[name_format]["static_full"] = ld_static_full_avg_power_per_trace
                            results[name_format]["warmup"] = ld_warmup_traces
                            results[name_format]["full"] = ld_full_traces
        return results
# End of EnergySweep class

def get_csv_headers(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        headers = f.readline().strip().split(",")
    time_header = M_TRACES_TIME if M_TRACES_TIME in headers else M_TRACES_TIME_ALT
    power_header = M_TRACES_PWR if M_TRACES_PWR in headers else M_TRACES_PWR_ALT
    temp_header = M_TRACES_TEMP if M_TRACES_TEMP in headers else M_TRACES_TEMP_ALT
    clk_header = M_TRACES_CLK if M_TRACES_CLK in headers else M_TRACES_CLK_ALT
    return time_header, power_header, temp_header, clk_header

def get_metrics_values(file_path, metrics):
    measured_metrics = {}
    if isinstance(metrics, list):
        metrics = ",".join(metrics)

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            for m in metrics.split(","):
                if m in line:
                    measured_metrics[m] = float(line.split(" ")[-1][:-1].replace(',', ''))
    return measured_metrics


def get_energy_total(
    params: EnergySweep,
    results,
    swipe_param,
    hit_metrics: Union[List[str], dict] = None,
    miss_metrics: Union[List[str], dict] = None,
    dict_indices=None,
    filter_outliers: List[float] = None,
):
    # Check parameters
    if filter_outliers is not None:
        if not isinstance(filter_outliers, list):
            raise ValueError("filter_outliers must be a list of 2 floats: [q1, q3]")
        if len(filter_outliers) != 2:
            raise ValueError("filter_outliers must be a list of 2 floats: [q1, q3]")

    sweep_params = params.params[swipe_param]

    p_par = params.params.copy()
    d_energy_total = {}

    if dict_indices is None:
        size_n_index = 0
        stride_size_index = 0
        repeat_second_loop_index = 0
        n_blocks_index = 0
        threads_per_block_index = 0
    else:
        size_n_index = dict_indices[DICT_SIZE_N]
        stride_size_index = dict_indices[DICT_STRIDE_SIZE]
        repeat_second_loop_index = dict_indices[DICT_REPEAT_SECOND_LOOP]
        n_blocks_index = dict_indices[DICT_N_BLOCKS]
        threads_per_block_index = dict_indices[DICT_THREADS_PER_BLOCK]

    for p_val in sweep_params:
        p_par[swipe_param] = [p_val]
        # Filter stride size
        if p_par[DICT_STRIDE_SIZE][stride_size_index] == 0:
            if p_par[DICT_THREADS_PER_BLOCK][threads_per_block_index] < 4:
                stride = 4
            else:
                stride = p_par[DICT_THREADS_PER_BLOCK][threads_per_block_index]
        else:
            stride = p_par[DICT_STRIDE_SIZE][stride_size_index]

        name_format = str(
            f"{p_par[DICT_SIZE_N][size_n_index]}_"
            f"{stride}_"
            f"{p_par[DICT_REPEAT_SECOND_LOOP][repeat_second_loop_index]}_"
            f"{p_par[DICT_N_BLOCKS][n_blocks_index]}_"
            f"{p_par[DICT_THREADS_PER_BLOCK][threads_per_block_index]}"
        )
        logfile_base = f"{params.logdir}/{params.load_from}_{params.bench_type}_"
        warmup_file = f"{logfile_base}metrics_warmup_{name_format}.log"
        full_file = f"{logfile_base}metrics_full_{name_format}.log"
        warmup_metrics = get_metrics_values(warmup_file, DICT_METRICS[params.load_from])
        full_metrics = get_metrics_values(full_file, DICT_METRICS[params.load_from])

        # Get headers
        warmup_time_header, _, _, _ = get_csv_headers(warmup_file)
        full_time_header, _, _, _ = get_csv_headers(full_file)

        # TODO check if this is also true for multiple threads per block
        theory_hits = int((p_par[DICT_SIZE_N][size_n_index] * p_par[DICT_REPEAT_SECOND_LOOP][repeat_second_loop_index] * p_par[DICT_N_BLOCKS][n_blocks_index] * p_par[DICT_THREADS_PER_BLOCK][threads_per_block_index] / 32) / (stride/4))

        d_energy_total[p_val] = {
            "energies": [],
            "durations": [],
            "kernel_durations": [],
            "dynamic_power_avg": [],
        }

        if isinstance(hit_metrics, list) and isinstance(miss_metrics, list):
            # Get hits and misses
            warmup_hits = sum(warmup_metrics[m] for m in hit_metrics)
            warmup_misses = sum(warmup_metrics[m] for m in miss_metrics)
            full_hits = sum(full_metrics[m] for m in hit_metrics)
            full_misses = sum(full_metrics[m] for m in miss_metrics)
            eval_loop_hits = full_hits - warmup_hits
            eval_loop_misses = full_misses - warmup_misses

            # Save results
            d_energy_total[p_val]["hits"] = eval_loop_hits
            d_energy_total[p_val]["misses"] = eval_loop_misses
            d_energy_total[p_val]["theory_hits"] = theory_hits
            d_energy_total[p_val]["accesses"] = eval_loop_hits + eval_loop_misses
            assert eval_loop_hits != 0, f"Eval loop hits is 0 for {name_format}"
            d_energy_total[p_val]["hitrate"] = eval_loop_hits / d_energy_total[p_val]["accesses"]

        elif isinstance(hit_metrics, dict) and isinstance(miss_metrics, dict):
            for memory_level in hit_metrics.keys():
                # Get hits and misses
                try:
                    warmup_hits = sum(warmup_metrics[m] for m in hit_metrics[memory_level])
                    warmup_misses = sum(warmup_metrics[m] for m in miss_metrics[memory_level])
                    full_hits = sum(full_metrics[m] for m in hit_metrics[memory_level])
                    full_misses = sum(full_metrics[m] for m in miss_metrics[memory_level])
                except KeyError as key_err:
                    raise ValueError(
                        f"Key {key_err} not found in hit_metrics or miss_metrics for file "
                        f"{full_file} or {warmup_file}"
                    ) from key_err

                eval_loop_hits = full_hits - warmup_hits
                eval_loop_misses = full_misses - warmup_misses

                if "hitrate" not in d_energy_total[p_val]:
                    d_energy_total[p_val]["hitrate"] = {}
                hitrate = eval_loop_hits / (eval_loop_hits + eval_loop_misses)
                d_energy_total[p_val]["hitrate"][memory_level] = hitrate
        else:
            raise ValueError(
                "hit_metrics and miss_metrics must be a list of metrics to gather"
                "or a dict of lists of metrics to gather for each memory level."
            )

        # Get durations of the traces
        for run_i in range(params.n_runs):
            try:
                warmup_df = results[name_format]["warmup"][run_i]
                full_df = results[name_format]["full"][run_i]
            except KeyError as err:
                print(results.keys())
                raise ValueError(
                    f"Key {err} not found in results for file "
                        f"{full_file} or {warmup_file}"
                ) from err
            try:
                d_energy_total[p_val]["durations"].append(
                    full_df[M_TRACES_TIME].max() - warmup_df[M_TRACES_TIME].min()
                )
            except KeyError as err:
                d_energy_total[p_val]["durations"].append(
                    full_df[M_TRACES_TIME_ALT].max() - warmup_df[M_TRACES_TIME_ALT].min()
                )

        for run_i in range(params.n_runs):
            dynamic_time, dynamic_power = get_dynamic_window(
                results=results,
                name_format=name_format,
                static_window=params.static_window,
                run_i=run_i,
                which="full"
            )
            d_energy_total[p_val]["dynamic_power_avg"].append(np.mean(dynamic_power))
            d_energy_total[p_val]["kernel_durations"].append(
                max(dynamic_time) - min(dynamic_time)
            )
            second_loop_energy = get_energy_second_loop(results, name_format, params.static_window, run_i)
            if np.isnan(second_loop_energy):
                # print(f"Second loop energy is NaN for {name_format} run {run_i}")
                raise ValueError(f"Second loop energy is NaN for {name_format} run {run_i}")
            # print(f"Second loop energy: {second_loop_energy}")
            d_energy_total[p_val]["energies"].append(
                second_loop_energy
            )

        # Filter out outliers
        if filter_outliers is not None:
            energy_q1 = np.nanquantile(
                d_energy_total[p_val]["energies"],
                filter_outliers[0],
            )
            energy_q3 = np.nanquantile(
                d_energy_total[p_val]["energies"],
                filter_outliers[1],
            )
            for run_i in range(params.n_runs):
                if (d_energy_total[p_val]["energies"][run_i] < energy_q1) or (
                    d_energy_total[p_val]["energies"][run_i] > energy_q3
                ):
                    d_energy_total[p_val]["energies"][run_i] = np.nan
    return d_energy_total


def get_static_avg(results, name_format, static_window, run_i=0, which="full"):
    df = results[name_format][which][run_i]
    s_bound = get_static_boundaries(df, static_window)
    try:
        df = df[
            (df[M_TRACES_TIME] >= s_bound[0]) & (df[M_TRACES_TIME] <= s_bound[1])
        ]
        static_avg = df[M_TRACES_PWR].mean()
        if np.isnan(static_avg):
            raise KeyError
    except KeyError as err:
        test = df[
            (df[M_TRACES_TIME_ALT] >= 2)
        ]
        df = df[
            (df[M_TRACES_TIME_ALT] >= s_bound[0]) & (df[M_TRACES_TIME_ALT] <= s_bound[1])
        ]
        static_avg = df[M_TRACES_PWR_ALT].mean()
        if np.isnan(static_avg):
            # write raw data to file
            results[name_format][which][run_i].to_csv(f"{name_format}_static_avg_error.csv", index=False)
            print(name_format, s_bound, df, test)
            raise KeyError from err
    return static_avg


def get_dynamic_window(results, name_format, static_window, run_i=0, which="full"):
    df = results[name_format][which][run_i]
    static_avg = results[name_format][f"static_{which}"][run_i]
    if np.isnan(static_avg):
        static_avg = get_static_avg(results, name_format, static_window, run_i, which)
        if np.isnan(static_avg):
            raise ValueError(
                f"Static average is NaN for {name_format} run {run_i} ({which})"
            )
    s_bound = get_static_boundaries(df, static_window)
    try:
        df = df[(df[M_TRACES_TIME] >= s_bound[1]) & (df[M_TRACES_TIME] <= s_bound[2])]
        power = np.maximum(df[M_TRACES_PWR] - static_avg, 0)
        dynamic_time, power = zip(
            *[
                (t, p)
                for t, p in zip(df[M_TRACES_TIME], power)
                if (t >= s_bound[1]) and (t <= s_bound[2]) and (p > POWER_THRESHOLD)
            ]
        )
    except KeyError:
        if (s_bound[2] > s_bound[1]):
            df = df[
                (df[M_TRACES_TIME_ALT] >= s_bound[1])
                & (df[M_TRACES_TIME_ALT] <= s_bound[2])
            ]
            power = np.maximum(df[M_TRACES_PWR_ALT] - static_avg, 0)
            dynamic_time, power = zip(
                *[
                    (t, p)
                    for t, p in zip(df[M_TRACES_TIME_ALT], power)
                    if (t >= s_bound[1]) and (t <= s_bound[2]) and (p > POWER_THRESHOLD)
                ]
            )
        else:
            dynamic_time = []
            power = []
    return dynamic_time, power


def get_energy_second_loop(results, name_format, static_window, run_i=0):
    warmup_df = results[name_format]["warmup"][run_i]
    full_df = results[name_format]["full"][run_i]
    w_s_bound = get_static_boundaries(warmup_df, static_window)
    f_s_bound = get_static_boundaries(full_df, static_window)
    try:
        warmup_df = warmup_df[
            (warmup_df[M_TRACES_TIME] >= w_s_bound[1])
            & (warmup_df[M_TRACES_TIME] <= w_s_bound[2])
        ]
        full_df = full_df[
            (full_df[M_TRACES_TIME] >= f_s_bound[1])
            & (full_df[M_TRACES_TIME] <= f_s_bound[2])
        ]
        # static_warmup_avg = results[name_format]["static_warmup"][run_i]
        static_warmup_avg = get_static_avg(results, name_format, static_window, run_i, "warmup")
        # static_full_avg = results[name_format]["static_full"][run_i]
        static_full_avg = get_static_avg(results, name_format, static_window, run_i, "full")
        warmup_power = np.maximum(warmup_df[M_TRACES_PWR] - static_warmup_avg, 0)
        full_power = np.maximum(full_df[M_TRACES_PWR] - static_full_avg, 0)
    except KeyError:
        warmup_df = warmup_df[
            (warmup_df[M_TRACES_TIME_ALT] >= w_s_bound[1])
            & (warmup_df[M_TRACES_TIME_ALT] <= w_s_bound[2])
        ]
        full_df = full_df[
            (full_df[M_TRACES_TIME_ALT] >= f_s_bound[1])
            & (full_df[M_TRACES_TIME_ALT] <= f_s_bound[2])
        ]
        # static_warmup_avg = results[name_format]["static_warmup"][run_i]
        static_warmup_avg = get_static_avg(results, name_format, static_window, run_i, "warmup")
        # static_full_avg = results[name_format]["static_full"][run_i]
        static_full_avg = get_static_avg(results, name_format, static_window, run_i, "full")
        warmup_power = np.maximum(warmup_df[M_TRACES_PWR_ALT] - static_warmup_avg, 0)
        full_power = np.maximum(full_df[M_TRACES_PWR_ALT] - static_full_avg, 0)

    # Find rising edge of full power trace
    dynamic_time, full_power = get_dynamic_window(
        results, name_format, static_window, run_i=run_i, which="full"
    )
    # Get dynamic power only
    # full_power = full_power[
    #     (full_df[M_TRACES_TIME] >= rising_edge) & (full_df[M_TRACES_TIME] <= falling_edge)
    # ]
    dynamic_time = [t - min(dynamic_time) for t in dynamic_time]

    try:
        warmup_energy = np.trapz(warmup_power, warmup_df[M_TRACES_TIME])
    except KeyError:
        warmup_energy = np.trapz(warmup_power, warmup_df[M_TRACES_TIME_ALT])
    full_energy = np.sum(np.multiply(full_power[:-1], np.diff(dynamic_time)))
    # full_energy = np.trapz(full_power, dynamic_time)
    if np.isnan(full_energy) or np.isnan(warmup_energy) or np.isnan(full_energy - warmup_energy):
        raise ValueError(f"Full energy is NaN for {name_format} run {run_i}")
    return full_energy - warmup_energy


def get_access_cost(params: EnergySweep, results, swipe_param, hit_metrics, miss_metrics, dict_indices=None):
    sweep_params = params.params[swipe_param]

    p_par = params.params.copy()
    d_energy_per_hit = {}

    if dict_indices is None:
        size_n_index = 0
        stride_size_index = 0
        repeat_second_loop_index = 0
        n_blocks_index = 0
        threads_per_block_index = 0
    else:
        size_n_index = dict_indices[DICT_SIZE_N]
        stride_size_index = dict_indices[DICT_STRIDE_SIZE]
        repeat_second_loop_index = dict_indices[DICT_REPEAT_SECOND_LOOP]
        n_blocks_index = dict_indices[DICT_N_BLOCKS]
        threads_per_block_index = dict_indices[DICT_THREADS_PER_BLOCK]

    for _, p_val in enumerate(sweep_params):
        p_par[swipe_param] = [p_val]
        # Filter stride size
        if p_par[DICT_STRIDE_SIZE][stride_size_index] == 0:
            if p_par[DICT_THREADS_PER_BLOCK][threads_per_block_index] < 4:
                stride = 4
            else:
                stride = p_par[DICT_THREADS_PER_BLOCK][threads_per_block_index]
        else:
            stride = p_par[DICT_STRIDE_SIZE][stride_size_index]
        name_format = str(
            f"{p_par[DICT_SIZE_N][size_n_index]}_"
            f"{stride}_"
            f"{p_par[DICT_REPEAT_SECOND_LOOP][repeat_second_loop_index]}_"
            f"{p_par[DICT_N_BLOCKS][n_blocks_index]}_"
            f"{p_par[DICT_THREADS_PER_BLOCK][threads_per_block_index]}"
        )
        logfile_base = f"{params.logdir}/{params.load_from}_{params.bench_type}_"
        warmup_file = f"{logfile_base}metrics_warmup_{name_format}.log"
        full_file = f"{logfile_base}metrics_full_{name_format}.log"
        warmup_metrics = get_metrics_values(warmup_file, DICT_METRICS[params.load_from])
        full_metrics = get_metrics_values(full_file, DICT_METRICS[params.load_from])

        warmup_hits = sum(warmup_metrics[m] for m in hit_metrics)
        warmup_misses = sum(warmup_metrics[m] for m in miss_metrics)

        full_hits = sum(full_metrics[m] for m in hit_metrics)
        full_misses = sum(full_metrics[m] for m in miss_metrics)

        s_loop_hit = full_hits - warmup_hits
        s_loop_miss = full_misses - warmup_misses
        theory_hits = int(get_n_access_theorical(params, swipe_param, p_val))
        d_energy_per_hit[p_val] = {
            "hits": s_loop_hit,
            "misses": s_loop_miss,
            "theory_hits": theory_hits,
            "hitrate": s_loop_hit/(s_loop_hit+s_loop_miss),
            "accesses": (s_loop_hit+s_loop_miss),
            "energies": []
        }

        for run_i in range(params.n_runs):
            energy_per_hit = get_energy_second_loop(
                results, name_format, params.static_window, run_i
            ) / (s_loop_hit + s_loop_miss) * 1e9
            d_energy_per_hit[p_val]["energies"].append(energy_per_hit)
    return d_energy_per_hit


def get_energy_stats(d_energy_per_hit):
    avg_vals = []
    min_vals = []
    max_vals = []
    std_vals = []
    hitrate = []
    keys = []
    for key in d_energy_per_hit.keys():
        keys.append(key)
        avg_vals.append(np.nanmean(d_energy_per_hit[key]["energies"]))
        min_vals.append(np.nanmin(d_energy_per_hit[key]["energies"]))
        max_vals.append(np.nanmax(d_energy_per_hit[key]["energies"]))
        std_vals.append(np.nanstd(d_energy_per_hit[key]["energies"]))
        hitrate.append(d_energy_per_hit[key]["hitrate"])
    return avg_vals, min_vals, max_vals, std_vals, hitrate, keys


def get_n_access_theorical(params: EnergySweep, sweep_param, value_param=None):
    p_cpy = params.params.copy()
    if sweep_param is not None:
        p_cpy[sweep_param] = [value_param]

    # Filter stride size
    if p_cpy[DICT_STRIDE_SIZE][0] == 0:
        if p_cpy[DICT_THREADS_PER_BLOCK][0] < 4:
            stride = 4
        else:
            stride = p_cpy[DICT_THREADS_PER_BLOCK][0]
    else:
        stride = p_cpy[DICT_STRIDE_SIZE][0]

    return (
        (p_cpy[DICT_SIZE_N][0] / 32)
        * p_cpy[DICT_N_BLOCKS][0] * p_cpy[DICT_THREADS_PER_BLOCK][0]
        * p_cpy[DICT_REPEAT_SECOND_LOOP][0]
        / (stride / 4)
    )


def plot_access_cost(
    params: EnergySweep,
    d_energy_per_hit,
    polynom: np.poly1d = None,
    axis=None,
    show_legend=True,
    show_error=True,
    color="blue",
    show_hitrate=True,
    show_extrapolation=True,
    x_divider=1,
    log_x=False,
    log_y=False,
    per_block=False,
):
    avg_vals, min_vals, max_vals, std_vals, hitrate, keys = get_energy_stats(d_energy_per_hit)
    if per_block:
        x_axis = np.array([d_energy_per_hit[key]["accesses"]/key for key in keys])
    else:
        x_axis = np.array([d_energy_per_hit[key]["accesses"] for key in keys])

    x_axis = np.divide(x_axis, x_divider)
    # print(x_axis)

    if axis is not None:
        plt.sca(axis)

    ax1 = plt.gca()
    if show_hitrate:
        ax2 = plt.gca().twinx()

    # AVG energy values
    ax1.plot(
        x_axis,
        avg_vals,
        color=color,
        label="Average",
        marker="+",
    )
    for i, key in enumerate(keys):
        print(f"{key} ({avg_vals[i]*d_energy_per_hit[key]['accesses']/1e9:.2f}J - {d_energy_per_hit[key]['accesses']:.0f} accesses): {avg_vals[i]} nJ/access ({std_vals[i]}) - {hitrate[i]*100:.0f}%")
        # ax1.text(
        #     x_axis[i],
        #     avg_vals[i],
        #     f"{key}",
        #     fontsize=8,
        #     ha="right",
        #     va="bottom",
        #     color=color,
        # )
    if show_error:
        # STD and MIN/MAX range
        ax1.fill_between(
            x_axis,
            np.subtract(avg_vals,std_vals),
            np.add(avg_vals,std_vals),
            color=color,
            alpha=0.2,
            label="Standard deviation",
        )
        ax1.fill_between(
            x_axis,
            min_vals,
            max_vals,
            color="red",
            alpha=0.2,
            label="MIN/MAX range",
        )

        ax1.set_ylim([0, max(max_vals)])
        ax1.set_ylabel("Energy per hit (nJ)")
        ax1.set_xlabel("Number of accesses")
    if show_hitrate:
        ax2.plot(x_axis, hitrate, 'x', color="green")
        ax2.set_ylabel("Hit rate")
        ax2.set_ylim([0, 1.1])
        ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x*100:.0f}%"))
    # plt.title(f"Energy per op ({str(params.load_from).upper()})")

    if polynom is not None:
        # if per_block:
        n_accesses = [d_energy_per_hit[key]["accesses"]/key for key in keys]
        # else:
        # n_accesses = [d_energy_per_hit[key]["accesses"] for key in keys] + [3e12]
        evaluated_energy_per_hit = get_energy_per_hit(polynom)
        ax1.plot(
            np.divide(n_accesses, x_divider),
            np.divide(polynom(n_accesses), np.divide(n_accesses, 1e9)),
            color=color,
            linestyle=":",
            label="Polynomial fit",
            alpha=0.5,
        )
        if show_extrapolation:
            ax1.axhline(
                evaluated_energy_per_hit * 1e9,
                linestyle="--",
                color="black",
                label=f"{params.load_from} hit cost (nJ)",
            )

    if log_x:
        ax1.set_xscale("log", base=log_x)
    if log_y:
        ax1.set_yscale("log", base=log_y)
    if show_legend:
        ax1.legend(loc="center right")
    return ax1


def get_energy_per_hit(polynom):
    # return polynom[1] / ((params.params[DICT_SIZE_N][0] / 32) * params.params[DICT_REPEAT_SECOND_LOOP][0])
    return polynom[1]


def plot_total_cost(
    params: EnergySweep,
    d_energy_total,
    sweep_param=DICT_N_BLOCKS,
    title=None,
    polynom: np.poly1d = None,
    axis=None,
    log_x=False,
    log_y=False,
    show_legend=True,
    show_error=True,
    color="blue",
    show_hitrate=True,
):
    avg_vals, min_vals, max_vals, std_vals, hitrate, keys = get_energy_stats(d_energy_total)

    if axis is not None:
        plt.sca(axis)

    ax1 = plt.gca()
    if show_hitrate:
        ax2 = plt.gca().twinx()

    if sweep_param == DICT_N_BLOCKS:
        x_values = [d_energy_total[key]["accesses"] for key in keys]
    else:
        x_values = keys
    # AVG energy values
    ax1.plot(
        x_values,
        avg_vals,
        color=color,
        label="Average",
        marker="+",
        linestyle="",
    )
    for x_value, avg_val in zip(x_values, avg_vals):
        ax1.axvline(x=x_value, color="gray", linestyle="--", alpha=0.5, linewidth=0.8)
    if show_error:
        # STD and MIN/MAX range
        ax1.fill_between(
            x_values,
            np.subtract(avg_vals,std_vals),
            np.add(avg_vals,std_vals),
            color=color,
            alpha=0.2,
            label="STD range",
        )
        ax1.fill_between(
            x_values,
            min_vals,
            max_vals,
            color="red",
            alpha=0.2,
            label="MIN/MAX range",
        )

    # ax1.set_ylabel("Total energy (J)")
    if show_hitrate:
        if isinstance(hitrate[0], dict):
            for memory_level in hitrate[0].keys():
                ax2.plot(
                    x_values, [h[memory_level] for h in hitrate], 'x',
                    label=f"Hit rate ({memory_level})",
                )
        else:
            ax2.plot(x_values, hitrate, 'x', color="green")
        ax2.set_ylabel("Hit rate")
        ax2.set_ylim([0, 1.1])
        ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x*100:.0f}%"))
    if title is not None:
        plt.title(title + f" (array size = {params.params[DICT_SIZE_N][0]}bytes)")

    if polynom is not None:
        if sweep_param == DICT_N_BLOCKS:
            n_accesses = x_values
        else:
            n_accesses = [d_energy_total[int(value)]["accesses"] for value in x_values]
        # Plot
        ax1.plot(
            x_values,
            polynom(n_accesses),
            color=color,
            linestyle=":",
            label="Polynomial fit",
            alpha=0.5,
        )
        # ax1.set_xticks(x_values)
        # ax1.set_xticklabels(x_values)
        ax1.locator_params(axis="x", nbins=5)

    if log_x:
        ax1.set_xscale("log", base=log_x)
    if log_y:
        ax1.set_yscale("log", base=log_y)
    if show_legend:
        ax1.legend(loc="lower right")
    return ax1


def get_static_boundaries(df, static_window):
    if M_TRACES_TIME in df.columns:
        return [
            static_window[0], static_window[1],
            df[M_TRACES_TIME].max()-static_window[1],
            df[M_TRACES_TIME].max()-static_window[0],
        ]
    if M_TRACES_TIME_ALT in df.columns:
        return [
            static_window[0], static_window[1],
            df[M_TRACES_TIME_ALT].max()-static_window[1],
            df[M_TRACES_TIME_ALT].max()-static_window[0],
        ]
    raise ValueError("Time column not found in dataframe")


def plot_power_traces(
    params: EnergySweep,
    results,
    swipe_param,
    filter_outliers: List[float] = None,
    dict_indices=None,
    axes0 = None,
    axes1 = None,
):
    sweep_params = params.params[swipe_param]
    sweep_len = len(sweep_params)

    # Check parameters
    if dict_indices is None:
        size_n_index = 0
        stride_size_index = 0
        repeat_second_loop_index = 0
        n_blocks_index = 0
        threads_per_block_index = 0
    else:
        size_n_index = dict_indices[DICT_SIZE_N]
        stride_size_index = dict_indices[DICT_STRIDE_SIZE]
        repeat_second_loop_index = dict_indices[DICT_REPEAT_SECOND_LOOP]
        n_blocks_index = dict_indices[DICT_N_BLOCKS]
        threads_per_block_index = dict_indices[DICT_THREADS_PER_BLOCK]

    if axes0 is None and axes1 is None:
        fig, axes = plt.subplots(sweep_len, 2, figsize=(15, 6*sweep_len), sharex=False)
        r_axes = []
        for axis in axes.flatten():
            r_axes.append(axis.twinx())

    if sweep_len == 1:
        axes = [axes]

    p_par = params.params.copy()

    for j, p_val in enumerate(sweep_params):
        p_par[swipe_param] = [p_val]

        # Filter stride size
        if p_par[DICT_STRIDE_SIZE][stride_size_index] == 0:
            if p_par[DICT_THREADS_PER_BLOCK][threads_per_block_index] < 4:
                stride = 4
            else:
                stride = p_par[DICT_THREADS_PER_BLOCK][threads_per_block_index]
        else:
            stride = p_par[DICT_STRIDE_SIZE][stride_size_index]

        name_format = str(
            f"{p_par[DICT_SIZE_N][size_n_index]}_"
            f"{stride}_"
            f"{p_par[DICT_REPEAT_SECOND_LOOP][repeat_second_loop_index]}_"
            f"{p_par[DICT_N_BLOCKS][n_blocks_index]}_"
            f"{p_par[DICT_THREADS_PER_BLOCK][threads_per_block_index]}"
        )

        l1_read_hits = 0
        l1_read_misses = 0
        l1_write_hits = 0
        l1_write_misses = 0
        l2_read_hits = 0
        l2_read_misses = 0
        l2_write_hits = 0
        l2_write_misses = 0
        dram_reads = 0
        dram_writes = 0
        sh_mem_reads = 0
        sh_mem_writes = 0
        logfile_base = f"{params.logdir}/{params.load_from}_{params.bench_type}_"
        warmup_file = f"{logfile_base}metrics_warmup_{name_format}.log"
        full_file = f"{logfile_base}metrics_full_{name_format}.log"
        for memory in [L1_CACHE, L2_CACHE, NO_CACHE, SH_MEM]:
            warmup_metrics = get_metrics_values(warmup_file, DICT_METRICS[memory])
            full_metrics = get_metrics_values(full_file, DICT_METRICS[memory])
            # print(f"{memory} - {warmup_metrics} - {full_metrics}")
            if memory == L1_CACHE:
                for metric in L1_READ_HITS_METRICS:
                    l1_read_hits += full_metrics[metric] - warmup_metrics[metric]
                for metric in L1_READ_MISSES_METRICS:
                    l1_read_misses += full_metrics[metric] - warmup_metrics[metric]
                for metric in L1_WRITE_HITS_METRICS:
                    l1_write_hits += full_metrics[metric] - warmup_metrics[metric]
                for metric in L1_WRITE_MISSES_METRICS:
                    l1_write_misses += full_metrics[metric] - warmup_metrics[metric]
            elif memory == L2_CACHE:
                for metric in L2_READ_HITS_METRICS:
                    l2_read_hits += full_metrics[metric] - warmup_metrics[metric]
                for metric in L2_READ_MISSES_METRICS:
                    l2_read_misses += full_metrics[metric] - warmup_metrics[metric]
                for metric in L2_WRITE_HITS_METRICS:
                    l2_write_hits += full_metrics[metric] - warmup_metrics[metric]
                for metric in L2_WRITE_MISSES_METRICS:
                    l2_write_misses += full_metrics[metric] - warmup_metrics[metric]
            elif memory == NO_CACHE:
                for metric in DRAM_READ_METRICS:
                    dram_reads += full_metrics[metric] - warmup_metrics[metric]
                for metric in DRAM_WRITE_METRICS:
                    dram_writes += full_metrics[metric] - warmup_metrics[metric]
            elif memory == SH_MEM:
                try:
                    for metric in SHMEM_READ_METRICS:
                        sh_mem_reads += full_metrics[metric] - warmup_metrics[metric]
                    for metric in SHMEM_WRITE_METRICS:
                        sh_mem_writes += full_metrics[metric] - warmup_metrics[metric]
                except KeyError:
                    sh_mem_reads = np.nan
                    sh_mem_writes = np.nan
        textstr = '\n'.join((
            f"L1 read hits/misses: {l1_read_hits:,.0f}/{l1_read_misses:,.0f}",
            f"L1 write hits/misses: {l1_write_hits:,.0f}/{l1_write_misses:,.0f}",
            f"L2 read hits/misses: {l2_read_hits:,.0f}/{l2_read_misses:,.0f}",
            f"L2 write hits/misses: {l2_write_hits:,.0f}/{l2_write_misses:,.0f}",
            f"DRAM reads/writes: {dram_reads:,.0f}/{dram_writes:,.0f}",
            f"SHMEM reads/writes: {sh_mem_reads:,.0f}/{sh_mem_writes:,.0f}",
        ))

        if M_TRACES_TIME in results[name_format]["warmup"][0].columns:
            time_header = M_TRACES_TIME
            power_header = M_TRACES_PWR
            temp_header = M_TRACES_TEMP
        else:
            time_header = M_TRACES_TIME_ALT
            power_header = M_TRACES_PWR_ALT
            temp_header = M_TRACES_TEMP_ALT

        # # Get average dynamic power
        # dynamic_durations = []
        # dynamic_power_avg = []
        # for i in range(params.n_runs):
        #     # Find rising edge of full power trace
        #     dynamic_time, power = get_dynamic_window(
        #         results, name_format, static_window, run_i=i, which="full"
        #     )
        #     dynamic_durations.append(max(dynamic_time) - min(dynamic_time))
        #     dynamic_power_avg.append(np.mean(power))
        # print(f"Thread per block: {p_val}")
        # print(f"Dynamic power avg: {np.mean(dynamic_power_avg)}")
        # print(f"Dynamic power std: {np.std(dynamic_power_avg)}")
        # print(f"Dynamic power min: {np.min(dynamic_power_avg)}")
        # print(f"Dynamic power max: {np.max(dynamic_power_avg)}")
        # if filter_outliers is not None:
        #     energy_q1 = np.nanquantile(
        #         dynamic_power_avg,
        #         filter_outliers[0],
        #     )
        #     energy_q3 = np.nanquantile(
        #         dynamic_power_avg,
        #         filter_outliers[1],
        #     )
        #     print(f"Dynamic power q1: {energy_q1}")
        #     print(f"Dynamic power q3: {energy_q3}")

        for i in range(params.n_runs):
            if axes0 is None:
                axis0 = axes[j][0]
            else:
                axis0 = axes0[j]
            if axes1 is None:
                axis1 = axes[j][1]
            else:
                axis1 = axes1[j]
            # Warmup
            warmup_df = results[name_format]["warmup"][i]
            warmup_ts = warmup_df[time_header]
            warmup_vals = warmup_df[power_header]
            min_warmup_time = min(warmup_ts)
            warmup_ts = [t - min_warmup_time for t in warmup_ts]

            # Full
            full_df = results[name_format]["full"][i]
            full_ts = full_df[time_header]
            full_vals = full_df[power_header]
            full_temps = full_df[temp_header]
            min_full_time = min(full_ts)
            full_ts = [t - min_full_time for t in full_ts]

            # Static power
            static_warmup_power_avg = results[name_format]["static_warmup"][i]
            # static_full_power_avg = results[name_format]["static_full"][i]
            # Show power values in static window
            static_full_power_avg = np.mean([v for t, v in zip(full_ts, full_vals) if (t >= params.static_window[0]) and (t <= params.static_window[1])])
            static_full_power_avg += np.mean([v for t, v in zip(full_ts, full_vals) if (t >= max(full_ts) - params.static_window[1]) and (t <= max(full_ts) - params.static_window[0])])
            static_full_power_avg /= 2
            axis0.step(warmup_ts, warmup_vals, color="green", alpha=0.5, where="post")
            axis0.axhline(static_warmup_power_avg, color="green", alpha=0.25, linestyle="--")
            axis0.step(full_ts, full_vals, color="blue", alpha=0.5, where="post")
            axis0.axhline(static_full_power_avg, color="blue", alpha=0.5, linestyle="--")

            # Static power window
            axis0.axvline(params.static_window[0], color="black", linestyle="--")
            axis0.axvline(params.static_window[1], color="black", linestyle="--")
            axis0.axvline(max(full_ts) - params.static_window[0], color="black", linestyle="--")
            axis0.axvline(max(full_ts) - params.static_window[1], color="black", linestyle="--")

            # Power filtered
            coef = 0
            window = 0
            base_temp = np.mean([
                v
                for t, v in zip(full_ts, full_temps)
                if (t >= params.static_window[0]) and (t <= params.static_window[1])
            ])
            if window > 0:
                full_temps = full_df[temp_header].rolling(window=window).mean()

            if axes0 is None and axes1 is None:
                # Temperature
                # temp_ax = axis0.twinx()
                temp_ax = r_axes[j*len(r_axes)//sweep_len]
                temp_ax.set_ylabel("Temperature (°C)")
                # rolling average
                temp_ax.step(full_ts, full_temps, where="post")

            full_vals = [v - (coef*(t - base_temp)) for t, v in zip(full_temps, full_vals)]
            full_vals = [v if t > params.static_window[1] else 0 for t, v in zip(full_ts, full_vals)]
            full_vals = [
                v
                if t < max(full_ts) - params.static_window[1] else 0
                for t, v in zip(full_ts, full_vals)
            ]
            # rolling average
            # full_vals = pd.Series(full_vals).rolling(window=5).mean()
            full_vals = np.maximum(full_vals - static_full_power_avg, 0)

            # Find rising edge of full power trace
            dynamic_time, power = get_dynamic_window(
                results, name_format, params.static_window, run_i=i, which="full"
            )

            # # Filter out outliers
            # plot_filtered = True
            # if filter_outliers is not None:
            #     energy_q1 = np.nanquantile(
            #         dynamic_power_avg,
            #         filter_outliers[0],
            #     )
            #     energy_q3 = np.nanquantile(
            #         dynamic_power_avg,
            #         filter_outliers[1],
            #     )
            #     if dynamic_power_avg[i] <= energy_q1 or dynamic_power_avg[i] >= energy_q3:
            #         plot_filtered = False

            # Get dynamic power only
            power_filtered = power
            if window > 0:
                power_filtered = pd.Series(power_filtered).rolling(window=window).mean()
            full_ts = [t - min(dynamic_time) for t in dynamic_time]
            axis1.axvline(min(full_ts), color="green", linestyle="--", alpha=0.1)
            axis1.axvline(max(full_ts), color="black", linestyle="--", alpha=0.1)

            # Plot filtered power
            axis1.step(
                full_ts,
                power_filtered,
                color="red",
                alpha=0.5,
                where="post",
            )
            axis1.fill_between(
                full_ts,
                power_filtered,
                color="red",
                alpha=0.1/params.n_runs,
            )

            props = dict(boxstyle='round', facecolor='white', alpha=0.5)
            axis1.text(
                0.05,
                0.95,
                textstr,
                transform=axis1.transAxes,
                fontsize=10,
                verticalalignment="top",
                bbox=props,
            )

        axis0.grid(True)
        axis1.grid(True)
        axis0.set_title(f"Power consumption ({swipe_param}: {p_val})")
        axis1.set_title("Power consumption (filtered out static power)")
        axis0.set_ylabel("Power (W)")
        axis1.set_ylabel("Power (W)")

    legend_elements = [
        plt.Line2D([0], [0], color="blue", lw=1, label="Raw"),
        plt.Line2D([0], [0], color="red", lw=1, label="Filtered"),
        plt.Line2D([0], [0], color="grey", lw=1, linestyle="--", label="Static avg."),
    ]

    if axes0 is None and axes1 is None:
        axes[sweep_len-1][0].set_xlabel("Time (s)")
        axes[sweep_len-1][1].set_xlabel("Time (s)")
        fig.legend(handles=legend_elements)
        plt.tight_layout()
        plt.show()


def get_measurements_values(file_path, new_monitor=False):
    """
    Gets power values from file
    :param file_path: path to file
    :return: DataFrame, measure time values
    """
    m_df = pd.read_csv(file_path)
    time_header, power_header, _, _ = get_csv_headers(file_path)
    m_df.sort_values(by=time_header)
    m_df[power_header] = m_df[power_header] / 1000  # Convert mW to W
    if new_monitor:
        m_df[time_header] = m_df[time_header] - m_df[time_header].min()
        m_df[time_header] = m_df[time_header] / 1e6
        measure_time_values = m_df[time_header]
    else:
        # Calculate measure time values
        measure_time_values = [0]
        for i, time_value in enumerate(m_df[time_header][1:]):
            measure_time_values.append(time_value - m_df[time_header][i])
        measure_time_values = np.subtract(m_df[time_header], m_df[time_header].min())

    return m_df, measure_time_values


def curve_fit(
    params: EnergySweep,
    results,
    sweep_param,
    hit_metrics,
    miss_metrics,
    order=1,
    max_accesses=None,
    dict_indices=None,
    filter_run=None,
    filter_outliers=[0.25, 0.75],
):
    if filter_run is not None:
        filter_outliers = None
    d_energy_total = get_energy_total(
        params,
        results,
        sweep_param,
        hit_metrics,
        miss_metrics,
        dict_indices=dict_indices,
        filter_outliers=filter_outliers,
    )
    d_energy_total_unfiltered = get_energy_total(
        params,
        results,
        sweep_param,
        hit_metrics,
        miss_metrics,
        dict_indices=dict_indices,
        filter_outliers=None,
    )

    if dict_indices is None:
        n_blocks = params.params[DICT_N_BLOCKS][0]
        threads_per_block = params.params[DICT_THREADS_PER_BLOCK][0]
    else:
        n_blocks = params.params[DICT_N_BLOCKS][dict_indices[DICT_N_BLOCKS]]
        threads_per_block = params.params[DICT_THREADS_PER_BLOCK][dict_indices[DICT_THREADS_PER_BLOCK]]

    # if sweep_param == DICT_N_BLOCKS:
    #     x = np.array([
    #         get_n_access_theorical(params, DICT_N_BLOCKS, key)
    #         for key in d_energy_total.keys()
    #         if (key < NUMBER_OF_SMS) and (key >= MIN_N_BLOCKS)
    #     ])
    #     y = [
    #         np.nanmean(d_energy_total[n_blocks]["energies"])
    #         for n_blocks in d_energy_total.keys()
    #         if (n_blocks < NUMBER_OF_SMS) and (n_blocks >= MIN_N_BLOCKS)
    #     ]
    # else:
    #     x = np.array([
    #         get_n_access_theorical(params, sweep_param, key)
    #         for key in d_energy_total.keys()
    #     ])
    #     y = [
    #         np.nanmean(d_energy_total[n_blocks]["energies"])
    #         for n_blocks in d_energy_total.keys()
    #     ]
    if max_accesses is not None:
        accesses_values, energy_values = zip(
            *[
                (y["accesses"], np.nanmean(y["energies"]))
                for _, y in d_energy_total.items()
                if (y["accesses"] <= max_accesses) and (y["misses"] == 0)
            ]
        )
    else:
        if filter_run is not None:
            n_blocks_list, accesses_values, energy_values, y_err = zip(
                *[
                    (n_blocks, y["accesses"], y["energies"][filter_run], np.nanstd(y["energies"]))
                    for n_blocks, y in d_energy_total.items()
                    if y["hitrate"] > 0.99
                ]
            )
        else:
            # print(d_energy_total.items())
            n_blocks_list, accesses_values, energy_values, y_err = zip(
                *[
                    (n_blocks, y["accesses"], np.nanmean(y["energies"]), np.nanstd(y["energies"]))
                    for n_blocks, y in d_energy_total.items()
                    if y["hitrate"] > 0.99
                ]
            )
    standard_deviations = [np.nanstd([y["energies"][run] for run in range(len(y["energies"]))]) for n_blocks, y in d_energy_total_unfiltered.items() if y["hitrate"] > 0.99]
    print(f"Standard deviations: {standard_deviations}")
    print(f"Max standard deviation: {max(standard_deviations)}")


    # x = [int(key) for key in d_energy_total.keys()]
    # x, y = [np.nanmean(value) for x, value in d_energy_total.items()]
    z = np.polyfit(accesses_values, energy_values, order)
    p = np.poly1d(z)
    # print(energy_values)

    # MSE
    energy_values = np.multiply(np.divide(energy_values, 1), 1)
    predicted_values = np.multiply(np.divide(p(accesses_values), 1), 1)
    mse = np.square(np.subtract(energy_values, predicted_values)).mean()
    nmse = mse / np.nanmean(energy_values) #(max(energy_values) - min(energy_values))
    r2_score = 1 - (np.sum((energy_values - predicted_values)**2) / np.sum((energy_values - np.mean(energy_values))**2))
    print(f"R2 score: {r2_score}")
    print(f"Mean squared error: {mse}nJ")
    print(f"Normalized mean squared error: {nmse}")
    if np.isnan(mse):
        raise ValueError("Mean squared error is NaN")

    # _, axis = plt.subplots(1, 1, figsize=(10, 6))
    # axis.errorbar(n_blocks_list, y, yerr=y_err, fmt="o", label="Data")
    # axis.plot(n_blocks_list, p(x), label="Fit", color="red", linestyle=":")
    # axis.set_title(f"Energy per hit ({str(params.load_from).upper()}) - {n_blocks} blocks, {threads_per_block} threads per block")
    # axis.set_xlabel("Number of accesses")
    # axis.set_ylabel("Total energy (nJ)")
    # # axis.set_xscale("log", base=2)
    # plt.savefig(f"build/{params.load_from}_{n_blocks}_{threads_per_block}_energy_per_hit.png")
    return p


def compile_microbenchmark(
    gpu_id,
    load_2,
    size_n,
    stride_size,
    repeat_second_loop,
    load_from,
    n_blocks,
    threads_per_block,
    bin_exec,
    bench_type,
    compile_logs="build/compile.log",
    random_accesses=False,
    force_compile=False,
    no_delay=False,
    no_monitor=False,
    new_monitor=False,
):
    if not os.path.exists(bin_exec) or force_compile:
        with open(compile_logs, "w", encoding="utf-8") as outfile:
            subprocess.run([
                "nvcc", "-arch=sm_70",
                "-I../monitor" if new_monitor else "-I../measure",
                f"-DGPU_ID={gpu_id}", f"-DLOAD_2={load_2}",
                f"-DSIZE_N={size_n}", f"-DSTRIDE_SIZE={stride_size}",
                f"-DREPEAT_SECOND_LOOP={repeat_second_loop}", "-DLOAD_FROM=1",
                f"-DN_BLOCKS={n_blocks}", f"-DTHREADS_PER_BLOCK={threads_per_block}",
                f"-DRANDOM_ACCESSES={1 if random_accesses else 0}",
                f"-DDELAY_US={0 if no_delay else 5000000}",
                f"-DMONITOR={0 if no_monitor else 1}",
                "../monitor/build/monitor.o" if new_monitor else "../measure/monitor.o",
                f"{bench_type}.cu", "-o", bin_exec,
                "-lnvidia-ml", "-lpthread", "-lcuda", "-lcudart"
            ], stdout=outfile, stderr=outfile, check=False)
        with open(compile_logs, "r", encoding="utf-8") as f:
            compile_output = f.read()
            if (len(compile_output) > 0):
                print(f"Compile output for {bin_exec}: {compile_logs}")
                print(compile_output)
            assert(len(compile_output) == 0), "Compile step failed!"


def run_energy(log_file, power_file, bin_exec, gpu_id=0, force_run=False, new_monitor=False):
    if force_run or not os.path.exists(log_file) or not os.path.exists(power_file):
        with open(log_file, "w", encoding="utf-8") as outfile:
            subprocess.run([bin_exec], stdout=outfile, stderr=outfile, check=False)
        subprocess.run([
            "mv",
            f"power_{gpu_id}.log" if not new_monitor else f"power_{gpu_id}.csv",
            power_file,
        ], check=False)


def run_metrics(log_file, bin_exec, force_run=False, force_metrics=False, replay_mode="application"):
    if (force_run or force_metrics or not os.path.exists(log_file)):
        with open(log_file, "w", encoding="utf-8") as outfile:
            subprocess.run([
                "ncu",
                "--metrics", f"{ALL_METRICS}",
                "--print-units", "base",
                "--replay-mode", f"{replay_mode}",
                "--target-processes", "all",
                bin_exec
            ], stdout=outfile, stderr=outfile, check=False)
