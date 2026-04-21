Perf counters are accessible using Nsight Compute.

Here is an example of how to use it in command lines:
```shell
ncu --target-processes all --metrics "l1tex__t_bytes,l1tex__t_bytes_lookup_hit,l1tex__t_bytes_lookup_miss" ./application