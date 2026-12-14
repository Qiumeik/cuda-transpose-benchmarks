# cuda-transpose-benchmarks
# CUDA Matrix Transpose Benchmarks

I compared CUDA matrix transpose implementations on a Tesla T4 using NVIDIA Nsight Compute. The experiments cover global-memory coalescing, shared-memory bank conflicts, padding, and two-element unrolling.

## Implementations

Thread block and input tile dimensions are listed as columns × rows.

| Variant | Thread block | Threads/block | Input tile | Shared-memory row |
|---|---:|---:|---:|---:|
| V0 | 16×16 | 256 | 16×16 | — |
| V1 | 32×16 | 512 | 32×16 | 32 floats |
| V2 | 32×16 | 512 | 32×16 | 33 floats |
| V2b | 32×16 | 512 | 32×16 | 34 floats |
| Square tile | 32×32 | 1,024 | 32×32 | 33 floats |
| V3 | 32×16 | 512 | 64×16 | 65 floats |

V0 reads adjacent values and writes them to different output rows. V1 uses a shared-memory tile to write adjacent values within an output row. Reading down the tile columns took 16 shared-memory wavefronts per request in my profile. One padding slot per row brought that down to two. V2b and the square tile eliminated the measured shared-memory bank conflicts. V3 keeps 512 threads per block and moves two elements per thread.

## Tesla T4 results

Kernel duration in milliseconds, median of five measurements per configuration.

| Matrix | V2b | Square tile | V3 |
|---|---:|---:|---:|
| 8192×8192 | 3.023 | 3.283 | **2.951** |
| 16384×16384 | 16.813 | **13.101** | 16.172 |

The square tile sent half as many L2 write requests as V2b at both sizes while writing the same number of sectors into L2. At 8192×8192, the two variants had nearly identical DRAM write volumes. At 16384×16384, the square tile wrote about 214 MB less to DRAM and took 22.1% less time than V2b. The measurements locate the traffic difference at DRAM. The exact writeback mechanism remains open.

## Build and check correctness

```bash
nvcc -O3 transpose_cuda_variants.cu -o transpose_cuda_variants
./transpose_cuda_variants
```

The source file combines the six variants into a single rectangular-matrix correctness demo. The timing results above came from separate Colab benchmark programs profiled with Nsight Compute.
