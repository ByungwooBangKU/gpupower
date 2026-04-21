# Analyzing GPU Energy Consumption in Data Movement and Storage

---

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8.1](https://img.shields.io/badge/python-3.8.1-blue.svg)](https://www.python.org/downloads/release/python-381/)

## Calibration
This repo contains the necessary microbenchmarks to calibrate the energy model mentioned in [delestrac2024analyzing](https://ieeexplore.ieee.org/document/10631142).
This calibration process has been tested on an *NVIDIA A100 80GB PCIe GPU*.
The results from this specific calibration are gathered in [A100_80GB_PCIe_calibration_results.json](A100_80GB_PCIe_calibration_results.json) and are used in the several [examples](./examples/) hosted in this repo.

***The energy model should be calibrated for any other GPU model that is intended to be used.***

### Requirements
- CUDA compatible GPU with CUDA toolkit installed
- Power monitor submodule initialized and compiled in [`./monitor`](./monitor/)
- `pip install -r requirements`

### Calibration process
Parameters of the experiments have to be adapted to the target GPU model according to the process described in [delestrac2024analyzing](https://ieeexplore.ieee.org/document/10631142).
Parameters and results used to calibrate on the *NVIDIA A100 80GB PCIe GPU* are gathered in the `.ipynb` files:
- [`energy_load.ipynb`](ubench/energy_load.ipynb): LOAD calibration process and figures for the A100
- [`energy_load_div.ipynb`](ubench/energy_load_div.ipynb): LOAD+DIV (validation) calibration process and figures for the A100

## Examples
Multiple examples that leverage the results of the calibration are available in [examples](./examples/).
These examples showcase how to use the calibrated energy model to estimate power breakdowns of arbitrary GPU-accelerated applications.
These examples have been tested on the same GPU as the calibration experiments (i.e., *NVIDIA A100 80GB PCIe GPU*) and leverage the results gathered in [A100_80GB_PCIe_calibration_results.json](A100_80GB_PCIe_calibration_results.json).

***The energy model should be calibrated for any other GPU model on which one intends to run the provided examples (see [calibration](#calibration)).***

### Requirements
Same requirements as the [calibration requirements](#requirements). Some examples propose a Dockerfile that can be used to reproduce the results.

### Running
Examples can differ in their implementation, but usually provide scripts and Dockerfiles to run the experiments.
All examples showcase their results in `.ipynb` notebook files.

## Citation

If you use this repository, please cite the following paper:
```tex
@inproceedings{delestrac2024analyzing,
  author = {Delestrac, Paul and Miquel, Jonathan and Bhattacharjee, Debjyoti and Moolchandani, Diksha and Catthoor, Francky and Torres, Lionel and Novo, David},
  title = {Analyzing {GPU} Energy Consumption in Data Movement and Storage},
  booktitle = {Proceedings of the 35th IEEE Conference on Application-specific Systems, Architectures and Processors (ASAP)}
  year = {2024}
}
```

## License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for more information.

## Contact
- Paul Delestrac - [paul.delestrac@lirmm.fr](mailto:paul.delestrac@lirmm.fr)
- Jonathan Miquel - [jonathan.miquel@lirmm.fr](mailto:jonathan.miquel@lirmm.fr)