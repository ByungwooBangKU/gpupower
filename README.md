# Analyzing GPU Energy Consumption in Data Movement and Storage — V100 Port

---

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8.1](https://img.shields.io/badge/python-3.8.1-blue.svg)](https://www.python.org/downloads/release/python-381/)

## V100 Port Status

This repository is a port of the upstream LIRMM
[gpu-power-experiments](https://gite.lirmm.fr/adac/gpu-power-experiments)
project (commit `0fccdcb` on branch `main`) to **NVIDIA V100** (compute
capability 7.0, 80 SMs).

What was changed for V100:

- `ubench/energy.py`: `NUMBER_OF_SMS = 80`, `nvcc -arch=sm_70`,
  `EnergySweep(... new_monitor=False)` so the bundled `measure/` directory
  is used by default.
- `ubench/vecAdd.cu`: `N_BLOCKS = 80 * 4`.
- `examples/rn50/docker/resnet50_run.sh`: `--gpu_name v100` and `v100_*`
  output prefix.
- `measure/` is restored from the upstream `v100` branch (commit `80d89dc`)
  in place of the upstream `monitor` submodule, which lives in a private
  SSH-only repository (`git@gite.lirmm.fr:adac/gpu-energy-monitor.git`)
  that is not reachable here. The `measure/` API
  (`powerMeasurements_t`, `start_monitor`, `stop_monitor`,
  `print_results`) is the one the `ubench/*.cu` files include.
- `V100_PCIe_calibration_results.json` is added as an empty-arrays
  **placeholder**. The original `A100_80GB_PCIe_calibration_results.json`
  is retained for reference.

> **The numerical calibration values are NOT yet measured for V100.**
> All four `results.{l1,l2,dram,shmem}` arrays in
> `V100_PCIe_calibration_results.json` are empty. They must be regenerated
> on real V100 hardware by re-running `ubench/energy_load.ipynb` and
> `ubench/energy_load_div.ipynb`. Do **not** copy A100 numbers into the
> V100 file — V100 has different L1/L2/DRAM/shmem energy-per-access.

For reproducible measurements, pin the V100 to a fixed clock before
running the calibration:

```bash
sudo nvidia-smi -pm 1
sudo nvidia-smi -ac <mem_clock>,<sm_clock>   # e.g. 877,1380 for V100 PCIe base
```

then update `clock_mhz` in `V100_PCIe_calibration_results.json` to match
`<sm_clock>`.

## Calibration

This repo contains the necessary microbenchmarks to calibrate the energy
model mentioned in
[delestrac2024analyzing](https://ieeexplore.ieee.org/document/10631142).
The original calibration was performed on an *NVIDIA A100 80GB PCIe GPU*;
this fork retargets the source to *NVIDIA V100*. Calibration on any other
GPU still requires re-running the calibration notebooks on that hardware.

### Requirements

- CUDA-compatible NVIDIA V100 (sm_70) with the CUDA toolkit installed
- The bundled `measure/` directory built (`cd measure && make`) — provides
  `monitor.o` and the `monitor.h` API consumed by `ubench/*.cu`
- `pip install -r requirements`

### Calibration process

Parameters of the experiments have to be adapted to the target GPU model
according to the process described in
[delestrac2024analyzing](https://ieeexplore.ieee.org/document/10631142).
Parameters and figures (originally produced on the A100) live in:

- [`ubench/energy_load.ipynb`](ubench/energy_load.ipynb): LOAD calibration
- [`ubench/energy_load_div.ipynb`](ubench/energy_load_div.ipynb): LOAD+DIV
  validation

Re-execute these notebooks on V100 to refresh figures and to populate
`V100_PCIe_calibration_results.json`.

## Examples

Multiple examples that leverage the calibration results are available in
[examples](./examples/) (matmul, bert, llm, llama2_matmuls_mvms, rn50).
They were originally validated on the A100 with the upstream
`A100_80GB_PCIe_calibration_results.json`. To use them on V100, point them
at the (regenerated) `V100_PCIe_calibration_results.json`.

### Requirements

Same as the [calibration requirements](#requirements). Some examples
provide a Dockerfile to reproduce the results.

### Running

Examples can differ in their implementation, but usually provide scripts
and Dockerfiles to run the experiments. All examples showcase their
results in `.ipynb` notebook files.

## Submodules

- `examples/cuda-samples` →
  [NVIDIA/cuda-samples](https://github.com/NVIDIA/cuda-samples) (public).

The upstream `monitor` submodule (private, SSH-only) is intentionally
**not** wired up in this fork; its functionality is provided by the
in-tree `measure/` directory.

## Provenance

- Upstream: <https://gite.lirmm.fr/adac/gpu-power-experiments>
  (`main` @ `0fccdcb`)
- Upstream `v100` branch (`80d89dc`) — source of the restored `measure/`
  directory.

## Citation

If you use this repository, please cite the upstream paper:

```tex
@inproceedings{delestrac2024analyzing,
  author = {Delestrac, Paul and Miquel, Jonathan and Bhattacharjee, Debjyoti and Moolchandani, Diksha and Catthoor, Francky and Torres, Lionel and Novo, David},
  title = {Analyzing {GPU} Energy Consumption in Data Movement and Storage},
  booktitle = {Proceedings of the 35th IEEE Conference on Application-specific Systems, Architectures and Processors (ASAP)}
  year = {2024}
}
```

## License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for more
information.

## Contact (upstream authors)

- Paul Delestrac — [paul.delestrac@lirmm.fr](mailto:paul.delestrac@lirmm.fr)
- Jonathan Miquel — [jonathan.miquel@lirmm.fr](mailto:jonathan.miquel@lirmm.fr)
