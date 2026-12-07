# Paper source document

This file holds everything needed to write the paper without opening the repository. All numbers come from benchmark CSVs and logs in the project repository. Section 16 lists what must be checked or filled in before submission; read it before writing.

## 0. How to use this file

- Sections 1 to 6: background, problem, design and method (Introduction, Methodology, Experimental Setup).
- Sections 7 to 13: results and explanations (Results and Discussion).
- Sections 14 and 15: conclusions, limitations, future work, figures.
- Section 16: open items and weak points. Section 17: candidate references.
- Appendix A: complete measured data tables.
- Statements marked "hypothesis" are not verified by measurement and must be worded that way in the paper.
- Never compare raw times across machines. Speedups are against seq on the same machine, except GPU speedups, which are against the Mac and must be labelled indicative.

## 1. Identity

Title: A Comparative Study of Parallel Programming Models for Image Processing on Multicore CPUs and GPUs

Context: PAGP (CS372IA) Experiential Learning project, RVCE, 7th semester, team of 2.

Authors: [Author 1 name, USN, department, email], [Author 2 name, USN, department, email], [Faculty guide]. Names seen in the git history, to be confirmed: Manish Tandurkar, Nikhilbharadwaj456 (GitHub handle).

Code: https://github.com/manishtandurkar/parallel-image-processing

Suggested keywords: parallel programming, SIMD, OpenMP, MPI, CUDA, OpenACC, image processing, roofline model, performance analysis

## 2. Summary

### 2.1 Project description (as submitted)

This project develops a parallel image-processing system in C++ that performs grayscale conversion, Gaussian blur, and Sobel edge detection, and compares a sequential baseline against SIMD vectorization (NEON/AVX2 intrinsics and compiler auto-vectorization), OpenMP multithreading, MPI distributed processing with halo exchange, OpenACC directive-based parallelism, and CUDA GPU execution on Google Colab. Each implementation processes images of increasing size up to 8K and beyond, is validated against the sequential output for correctness, and is evaluated on execution time, speedup, parallel efficiency, throughput, strong and weak scalability, and communication or data-transfer overhead. The study examines key parallel computing concepts through measurement rather than theory alone: cache locality using tiled and separable blur implementations, memory-bound versus compute-bound behavior using roofline analysis, thread synchronization and false sharing, OpenMP scheduling strategies, task decomposition and load balancing in MPI, and the GPU memory hierarchy through naive versus shared-memory-tiled CUDA kernels with separate host-device transfer timings. Hardware performance counters support the analysis where available, and Python scripts generate performance graphs, comparison tables, and processed output images.

### 2.2 Headline results (use for abstract and conclusion)

- Every backend produced output bit-identical to the sequential reference (maximum absolute pixel difference 0 in every row of every result file).
- Apple M5, 4096x4096 pipeline: auto-vectorization 2.10x, NEON 2.61x, OpenMP (10 threads) 4.54x, MPI (10 ranks) 2.96x.
- Ryzen 5 7520U, 4096x4096 pipeline: auto-vectorization 4.01x, AVX2 4.81x, OpenMP (8 threads) 3.03x, MPI (8 ranks) 2.72x.
- Tesla T4, 4096x4096 pipeline: CUDA 22x kernel-only but 2.7x end to end; OpenACC 17x and 2.5x (indicative, cross-machine).
- Pinned host memory raised transfer bandwidth from about 4.5 to about 12.5 GB/s and cut 16384x16384 pipeline end-to-end time from 264 to 114 ms.
- CUDA shared-memory tiling made small stencils 1.5x to 1.6x slower (sobel, separable blur at 4096x4096 under the profiler) because L1 and L2 already captured the reuse.
- Plain OpenACC kernels without independence information produced serial or inner-loop-only GPU code, about 1,000x to 12,000x slower.
- An apparent MPI communication anomaly was a compute slowdown on one rank caused by the relative placement of input and output buffers.

## 3. Problem and objectives

Image filtering applies the same small computation to millions of pixels, mostly independently, so it is a natural data-parallel workload. The filters are the vehicle; the contribution is a measured explanation of why each programming model is fast or slow (cache locality, memory bandwidth, synchronization, load balance, communication and transfer overhead) with every implementation held to one specification.

Objectives:

1. Implement three filters, a three-stage pipeline and a fused pipeline in every backend, following one specification.
2. Validate every backend against the sequential reference.
3. Benchmark across image sizes, thread and rank counts, and variants with a fixed protocol.
4. Explain results with measurements.
5. Present plots, comparison tables and processed images.

## 4. Filter specification (identical in all backends)

- Input: 8-bit interleaved RGB, row-major. Processing after grayscale is single-channel.
- Grayscale (gray): Y = 0.299 R + 0.587 G + 0.114 B in single-precision float, then add 0.5, clamp to [0,255], truncate.
- Gaussian blur: 5x5, sigma = 1.0. One-dimensional weights {0.0544886845, 0.2442013420, 0.4026199469, 0.2442013420, 0.0544886845}; the 2D kernel is their outer product.
  - blur2d: direct 5x5 convolution (25 taps).
  - blur_sep: horizontal 1x5 into a float buffer, then vertical 5x1 (10 taps).
- Sobel: Gx = [[-1,0,1],[-2,0,2],[-1,0,1]], Gy = [[-1,-2,-1],[0,0,0],[1,2,1]], integer accumulation, output min(255, round(sqrt(Gx^2 + Gy^2))).
- Borders: clamp-to-edge everywhere, including MPI halos at image edges.
- pipeline: gray, then blur_sep, then sobel, as separate passes over full-size buffers.
- fused: the same computation in one pass.
- For gray, pipeline and fused the input is RGB. For blur2d, blur_sep and sobel the input is a grayscale image prepared outside the timed region.
- Required tolerance against seq: gray and sobel exact, blur at most 1 per pixel. Pipeline and fused are also allowed 1. Measured difference was 0 everywhere.

Why bit-exactness is achieved: fused multiply-add is disabled on every compiler (-ffp-contract=off for GCC and Clang, --fmad=false for nvcc, -Mnofma -Kieee -gpu=nofma for nvc++), and every vector and GPU version keeps the sequential summation order.

## 5. Implementations

### 5.1 Common structure

C++17, CMake, one command-line interface for all binaries, each backend a build option. CPU backends share row-level drivers: a backend supplies a table of row kernels (gray, blur2d, blur horizontal, blur vertical, sobel), and drivers apply them to a row range. This means OpenMP and MPI reuse the sequential kernels, so their speedup isolates threading or decomposition.

CPU fused variant: one streaming pass with two ring buffers (8 rows of horizontally blurred floats, 4 rows of fully blurred bytes), so intermediates stay in cache. Rows just outside a range are recomputed, so disjoint ranges can run in parallel.

### 5.2 Sequential (seq)

Plain loops, compiled with -O3 and no native-architecture flag. It is the correctness reference. It has an extra cache-blocked variant of blur2d (tiled) for the locality study.

An implementation detail worth reporting: passing an array of row pointers into the row kernel made blur_sep about 50% slower, because a uint8_t output pointer may legally alias that array, forcing the compiler to reload the pointers after every store. Copying the pointers into local variables fixed it.

### 5.3 Auto-vectorization (autovec)

The same scalar arithmetic written for the vectorizer: __restrict pointers, row pointers held in locals, no clamping inside inner loops (border pixels use scalar code). Built with -mcpu=native or -march=native and -fno-math-errno (so sqrt can vectorize).

Compiler reports: all five main inner loops vectorized. Clang 23 on arm64 used width 16 for gray, blur vertical and sobel and width 4 for blur2d and blur horizontal. GCC 13.3 on x86 vectorized all five with 32-byte and 16-byte vectors.

### 5.4 Hand-written SIMD (simd)

16 pixels per iteration; scalar code for borders and remainders; separate multiply and add.

- NEON (arm64): vld3q_u8 de-interleaves RGB; widening to four float32x4; Sobel gradients in int16, magnitude through int32 and float square root.
- AVX2 (x86-64): u8 to two __m256 float registers; gray de-interleaves RGB with a scalar loop into temporary arrays (this limits its gray speedup relative to auto-vectorization, which is a likely explanation, hypothesis); Sobel gradients in int16.

### 5.5 OpenMP (omp)

parallel for over image rows. Schedules static, dynamic and guided through schedule(runtime) with default chunk sizes. fused splits the image into blocks of 64 rows.

Synchronization experiments (gray plus counting pixels with Y >= 128):

| variant | description |
|---|---|
| false_sharing | per-thread relaxed atomic counters packed in one array |
| padded | the same counters, one per 128-byte line |
| padded64 | the same counters, 64 bytes apart |
| false_sharing_volatile | packed volatile long counters |
| padded_volatile | volatile counters 64 bytes apart |
| reduction | reduction(+:count) |
| atomic | one shared counter, omp atomic per bright pixel |

Relaxed atomics are used because with plain volatile stores the M5 showed no false-sharing effect (hypothesis: store-buffer merging on weakly ordered arm64).

### 5.6 MPI (mpi)

- 1D row-block decomposition; rank 0 distributes with MPI_Scatterv and collects with MPI_Gatherv.
- Halo radius: 2 rows for blur, 1 for Sobel. pipeline exchanges 2 rows after gray and then 1 row after blur. fused exchanges 3 RGB rows once and recomputes the extra rows locally.
- Edge ranks receive no halo; clamping to the local buffer reproduces clamp-to-edge.
- Active ranks = min(np, height / 3), so halos only come from immediate neighbours.
- Variants: blocking (MPI_Sendrecv, then compute) and overlap (MPI_Isend and MPI_Irecv, compute interior rows, MPI_Waitall, compute boundary rows). gray has no halo, so only blocking.
- Timing: each repetition starts after MPI_Barrier; reported time is the slowest rank. comm_ms is the slowest rank's time inside MPI calls, so it includes waiting for other ranks, and includes scatter and gather of the whole image.
- Single node only. A two-machine run was an optional stretch goal and was not done.

### 5.7 CUDA (cuda)

One thread per output pixel, 2D blocks (default 16x16; sweep 8x8, 16x16, 32x8, 32x32).

| variant | description |
|---|---|
| naive | global memory only; Gaussian weights in a global array |
| const | Gaussian weights in __constant__ memory (not offered for gray or sobel) |
| tiled | each block loads its input tile plus halo into shared memory, __syncthreads(), then computes |
| fused (tiled) | gray, horizontal blur, vertical blur and Sobel in one kernel with three shared-memory buffers and three barriers |

Transfers and kernels are timed separately with cudaEvent_t. An optional --pinned flag allocates host buffers with cudaMallocHost. Built for sm_75.

### 5.8 OpenACC (acc)

The sequential loops with directives; per-pixel functions are acc routine seq; weights in a device-resident array.

| variant | description |
|---|---|
| parallel | acc parallel loop collapse(2), data kept on device with enter data and update |
| kernels | acc kernels, compiler decides |
| kernels_indep | acc kernels with loop independent collapse(2) |
| copy | acc parallel loop with copyin and copyout on every stage (no persistent data region) |

The acc fused variant recomputes everything per pixel: 8 blurred values per output pixel, each needing 25 grayscale conversions, about 200 grayscale conversions per pixel. It is a deliberately naive fusion with no intermediate storage.

The same source also builds with -acc=multicore; that build was tested for correctness only and was not benchmarked. A compiler bug was met and worked around: nvc++ 26.11 narrows a unary minus on a byte to an i8 subtraction and then crashes in NVVM.

### 5.9 Code size

Non-blank, non-comment lines of each backend's own source. All CPU backends also reuse 173 lines of shared row drivers and per-pixel kernels.

| backend | own SLOC | relative to seq | driver SLOC | directives |
|---|---:|---:|---:|---:|
| seq | 107 | 1.0x | 2 | |
| autovec | 116 | 1.1x | 2 | |
| simd NEON / AVX2 | 156 / 170 | 1.5x / 1.6x | 2 | |
| omp | 196 | 1.8x | 2 | 17 |
| mpi | 215 | 2.0x | 123 | |
| cuda | 415 | 3.9x | 108 | |
| acc | 351 | 3.3x | 100 | 22 |

## 6. Experimental setup

### 6.1 Machines

| tag | hardware | software |
|---|---|---|
| mac-m5 | MacBook, Apple M5, arm64, 10 cores (4 performance + 6 efficiency), 16 GB | macOS 27.2, Homebrew clang 23.1.5 with libomp, Open MPI 5.0.11, CMake 4.4.4 |
| wsl-x86 | AMD Ryzen 5 7520U, 4 cores / 8 threads, 16 GB | Ubuntu 24.04.5 on WSL2 (kernel 6.18.58.1), Windows 11, GCC 13.3.0, Open MPI 4.1.6, CMake 3.28.3 |
| colab-t4 | NVIDIA Tesla T4, 15360 MiB, compute capability 7.5, driver 580.82.07 | Google Colab free tier, nvcc 13.0, g++ 13.3.0, NVIDIA HPC SDK 26.11 |

Compiler flags: -O3 -ffp-contract=off on all targets; native-architecture flags only on simd and autovec so the scalar baseline stays comparable.

Colab CPUs were never used for CPU benchmarks.

### 6.2 Protocol

- Sizes: 512x512, 1024x1024, 2048x2048, 4096x4096, 7680x4320 (8K), 16384x16384. The MPI sweep used 1024x1024 to 7680x4320.
- 2 untimed warm-up runs, then 10 timed repetitions; median reported (minimum also recorded).
- Only the compute region is timed. CUDA and OpenACC report host-to-device, compute and device-to-host separately; end to end is their sum. MPI times include scatter and gather.
- Input images are synthetic and deterministic: horizontal and vertical colour gradients, a checkerboard, an inverted disc, and noise in the range -16 to +16 from a hash of the coordinates.
- Strong scaling: fixed size (2048x2048 and 7680x4320 for OpenMP, 7680x4320 for MPI). Weak scaling: pipeline at 4096 x (1024 x workers).
- Mac threads and ranks: 1, 2, 4, 6, 8, 10. Ryzen: 1, 2, 4, 6, 8. On the Ryzen, MPI above 4 ranks needed oversubscription (OMPI_MCA_rmaps_base_oversubscribe=1).
- Derived metrics: speedup = T_seq / T_parallel; efficiency = speedup / workers; weak-scaling efficiency = T_1 / T_p; throughput in megapixels per second.

### 6.3 Validation

Every benchmark run used --validate, comparing the output with seq. Unit tests run every operation and variant on 9 small and irregular sizes (1x1, 2x3, 3x7, 5x5, 16x16, 64x64, 257x131, 640x37, 33x300), including MPI at 1, 3 and 4 ranks. Result files: mac-m5 CPU 414 rows, mac-m5 MPI 158, wsl-x86 CPU 380, wsl-x86 MPI 144, CUDA 150 and 36 (pinned), OpenACC 114. All maximum differences are 0.

## 7. Overall comparison (4096x4096)

### 7.1 Apple M5, median ms (speedup)

| op | seq | autovec | NEON | omp 10t | mpi blocking 10r |
|---|---:|---:|---:|---:|---:|
| gray | 4.53 | 5.64 (0.80x) | 4.49 (1.01x) | 0.80 (5.67x) | 12.13 (0.38x) |
| blur2d | 76.60 | 33.07 (2.32x) | 29.42 (2.60x) | 16.67 (4.60x) | 31.14 (2.46x) |
| blur_sep | 20.52 | 11.50 (1.78x) | 8.97 (2.29x) | 4.40 (4.67x) | 10.12 (2.05x) |
| sobel | 19.57 | 6.64 (2.95x) | 3.87 (5.05x) | 4.02 (4.87x) | 10.67 (1.85x) |
| pipeline | 43.57 | 20.75 (2.10x) | 16.73 (2.61x) | 9.59 (4.54x) | 25.47 (1.99x) |
| fused | 45.28 | 20.45 (2.21x) | 16.25 (2.79x) | 9.13 (4.96x) | 16.16 (2.74x) |

MPI overlap at 10 ranks is the better pipeline configuration: 17.13 ms, 2.96x.

### 7.2 Ryzen 5 7520U, median ms (speedup)

| op | seq | autovec | AVX2 | omp 8t | mpi blocking 8r |
|---|---:|---:|---:|---:|---:|
| gray | 130.20 | 39.34 (3.31x) | 48.24 (2.70x) | 35.64 (3.65x) | 55.21 (2.15x) |
| blur2d | 805.55 | 164.61 (4.89x) | 142.65 (5.65x) | 232.74 (3.46x) | 231.18 (3.47x) |
| blur_sep | 128.31 | 51.18 (2.51x) | 42.46 (3.02x) | 72.17 (1.78x) | 62.80 (3.14x) |
| sobel | 292.82 | 54.53 (5.37x) | 44.16 (6.63x) | 79.84 (3.67x) | 74.74 (3.24x) |
| pipeline | 553.87 | 138.22 (4.01x) | 115.22 (4.81x) | 182.68 (3.03x) | 192.53 (2.68x) |
| fused | 581.14 | 157.22 (3.70x) | 114.85 (5.06x) | 257.75 (2.25x) | 219.45 (2.48x) |

### 7.3 GPU (Tesla T4) against Apple M5 seq (cross-machine, indicative)

Median ms (speedup). cuda = naive 16x16 (fused: tiled); acc = parallel.

| op | M5 seq | M5 omp 10t | CUDA kernel | CUDA end to end | ACC compute | ACC end to end |
|---|---:|---:|---:|---:|---:|---:|
| gray | 4.53 | 0.80 (5.7x) | 0.51 (8.9x) | 14.85 (0.3x) | 0.42 (10.8x) | 15.36 (0.3x) |
| blur2d | 76.60 | 16.67 (4.6x) | 3.02 (25.3x) | 11.09 (6.9x) | 1.56 (49.1x) | 8.87 (8.6x) |
| blur_sep | 20.52 | 4.40 (4.7x) | 1.23 (16.6x) | 8.27 (2.5x) | 1.92 (10.7x) | 9.26 (2.2x) |
| sobel | 19.57 | 4.02 (4.9x) | 0.91 (21.6x) | 7.93 (2.5x) | 0.94 (20.8x) | 9.15 (2.1x) |
| pipeline | 43.57 | 9.59 (4.5x) | 2.10 (20.8x) | 16.38 (2.7x) | 2.77 (15.7x) | 17.55 (2.5x) |
| fused | 45.28 | 9.13 (5.0x) | 3.91 (11.6x) | 18.53 (2.4x) | 24.36 (1.9x) | 39.18 (1.2x) |

### 7.4 Best configuration per backend, pipeline

| backend | machine | configuration | ms | speedup | efficiency | geomean speedup, 6 ops |
|---|---|---|---:|---:|---:|---:|
| seq | mac-m5 | naive | 43.57 | 1.00x | | 1.00x |
| autovec | mac-m5 | autovec | 20.75 | 2.10x | | 1.89x |
| simd | mac-m5 | NEON | 16.73 | 2.61x | | 2.46x |
| omp | mac-m5 | static, 10 threads | 9.59 | 4.54x | 45% | 4.87x |
| mpi | mac-m5 | overlap, 10 ranks | 17.13 | 2.96x | 30% | 1.75x |
| cuda | colab-t4 | const, 16x16 | 1.96 kernel / 16.22 e2e | 22.2x / 2.7x | | 2.2x e2e |
| acc | colab-t4 | kernels_indep | 2.62 kernel / 17.44 e2e | 16.6x / 2.5x | | 1.8x e2e |
| autovec | wsl-x86 | autovec | 138.22 | 4.01x | | 3.84x |
| simd | wsl-x86 | AVX2 | 115.22 | 4.81x | | 4.42x |
| omp | wsl-x86 | static, 8 threads | 182.68 | 3.03x | 38% | 2.87x |
| mpi | wsl-x86 | overlap, 8 ranks | 189.37 | 2.72x | 34% | 2.83x |

## 8. SIMD, cache locality and hardware counters

- On the M5, seq gray is already auto-vectorized at -O3, so NEON gives about 1x for gray.
- Sobel gains most from SIMD (5.05x NEON, 6.63x AVX2): integer work in 16-bit lanes plus vector square root.
- Hand-written intrinsics beat the auto-vectorizer on every stencil on both machines, by a smaller margin on x86 (pipeline 4.81x against 4.01x) than on the M5 (2.61x against 2.10x). Exception: AVX2 gray is slower than autovec gray.
- Speedups over scalar are much larger on x86 because its baseline build has no AVX (SSE2 only), while NEON is already in the arm64 baseline.
- Separability: seq blur_sep is 3.7x faster than blur2d on the M5 (20.52 against 76.60 ms) and 6.3x on the Ryzen (128.31 against 805.55 ms), from 10 taps instead of 25, even though it moves more bytes.
- Cache tiling of blur2d does not help: on both machines tiled and naive are about equal at 4096x4096, and on the M5 tiled is slower at 16384x16384 (1566 against 1312 ms). A 5-row window already fits in cache.

Hardware counters (Ryzen, perf stat under WSL2, 4096x4096, whole process including 2 warm-ups, 5 repetitions and image generation):

| run | median ms | instructions | IPC | cache miss % | branches | branch miss % |
|---|---:|---:|---:|---:|---:|---:|
| seq blur2d naive | 822.16 | 20.60 G | 1.86 | 6.55 | 489 M | 0.04 |
| seq blur2d tiled | 822.11 | 24.75 G | 2.23 | 20.37 | 2387 M | 0.09 |
| seq blur_sep | 206.93 | 8.37 G | 2.26 | 1.32 | 731 M | 0.03 |
| seq sobel | 276.36 | 8.15 G | 1.76 | 4.37 | 841 M | 0.02 |
| AVX2 blur2d | 136.24 | 4.64 G | 1.57 | 3.00 | 182 M | 0.07 |
| AVX2 blur_sep | 40.28 | 2.68 G | 1.47 | 1.24 | 153 M | 0.10 |
| AVX2 sobel | 26.76 | 2.35 G | 1.39 | 3.02 | 146 M | 0.08 |
| omp blur2d 8t | 205.24 | 20.67 G | 1.07 | 3.16 | 508 M | 0.05 |
| omp blur_sep 8t | 49.91 | 8.42 G | 1.38 | 1.26 | 743 M | 0.03 |
| omp sobel 8t | 76.88 | 8.21 G | 1.16 | 5.13 | 858 M | 0.36 |

- Tiling adds 4.9x more branches and triples the miss rate with no time benefit.
- AVX2 cuts executed instructions 4.4x (blur2d), 3.1x (blur_sep) and 3.5x (sobel).
- OpenMP executes about the same instruction count as seq; per-thread IPC drops from 1.76 to 2.26 down to 1.07 to 1.38 with SMT and shared bandwidth.

No counters were collected on macOS.

## 9. OpenMP: scaling, scheduling, synchronization

Full tables in Appendix A.

Scheduling and load balance (M5, 4 P + 6 E cores):

- static scales well to 4 threads, then flattens: at 7680x4320 pipeline it goes 25.51 ms (4t), 24.43 (6t), 19.55 (8t), 22.66 (10t). The same 10-thread configuration measured in the comparison sweep gave 18.19 ms, so run-to-run variation is large here.
- static can get worse with more threads (blur2d 7680x4320: 40.01 ms at 6t, 50.97 ms at 8t).
- At 10 threads dynamic and guided usually beat static (7680x4320 pipeline, scaling sweep: static 22.66, dynamic 17.12, guided 15.81 ms). Explanation: static gives equal rows to unequal cores, so P cores wait for E cores.
- On the homogeneous Ryzen the three schedules are broadly similar up to 4 threads; SMT adds a modest gain from 4 to 8. These measurements are noisy, so do not rank schedules on this machine.

Synchronization, M5, 4096x4096 gray at 10 threads:

| variant | ms |
|---|---:|
| plain static (no counting) | 0.91 |
| reduction | 3.17 |
| padded (128 B) | 6.78 |
| padded64 | 11.84 |
| false_sharing | 88.08 |
| atomic (shared counter) | 292.49 |

- Packed counters are 13x slower than 128-byte padded ones.
- 64-byte padding is not enough on the M5, consistent with its 128-byte cache line.
- reduction is the right tool: private copies combined once.
- The packed result is noisy (192 ms at 8 threads, 88 ms at 10).

Synchronization, Ryzen:

- false_sharing against padded64: 196.42 against 64.60 ms at 4 threads (3.04x), 124.71 against 39.47 ms at 8 threads (3.16x), consistent with 64-byte line bouncing.
- With volatile stores, the packed version scales to 4 threads (62.72 ms) then degrades (77.84 ms at 8), while the padded one keeps scaling (40.34 ms, 1.93x faster at 8).

## 10. MPI

Full tables in Appendix A.

M5, 7680x4320:

- Near-linear to 2 ranks, good to 4; best speedups about 3x to 3.8x at 8 ranks (blur2d 40.13 ms against 151.72 ms seq, 3.78x); flat or worse at 10, where E cores are in use.
- comm_ms is 1 to 2 ms up to 4 ranks and 6 to 17 ms at 6 to 10 ranks (excluding the anomaly below).
- overlap and blocking are about equal on one node: halos are a few rows, so there is little latency to hide.
- gray gains at most 1.6x: the work per pixel is tiny, so scatter and gather dominate (at 10 ranks, 6.71 of 7.71 ms is communication).

Ryzen, 7680x4320:

- Sobel scales 501.57, 291.37, 183.47, 161.67 ms at 1, 2, 4, 6 ranks (blocking).
- At 8 oversubscribed ranks blocking regresses for sobel (190.16 ms, comm 77.96) and fused (428.07 ms, comm 192.18), while overlap stays low (sobel 142.89 ms, comm 35.18).

### 10.1 The 8K pipeline anomaly at 4 ranks (M5)

Symptom: pipeline at 7680x4320 took 68.53 ms with comm_ms 43.37 at np = 4, slower than np = 2 (50.40 ms) and far slower than np = 6 (30.47 ms). It reproduced across both variants, with both shared-memory and TCP transports, did not appear at 4096x4096 or in fused, and did not reproduce on x86.

Diagnosis using temporary per-rank timers (an earlier run measured 65 ms total):

| np | rank | gray | blur_sep | sobel |
|---|---|---|---|---|
| 4 | 0 | 2.3 ms | 11.8 ms | 47.7 ms |
| 4 | 1-3 | 2.3-2.4 ms | 11.7-12.2 ms | 10.8-11.1 ms |
| 3 | 0-2 | 3.0 ms | 13.7 ms | 24.9-25.1 ms |

- Only Sobel was slow, and it was compute time: the other ranks waited in MPI_Gatherv, which was counted as communication.
- With a freshly allocated output buffer the same rows took 11 to 13 ms.

Microbenchmark: sequential Sobel on a 7680 x 1080 block, output fixed, input placed at a chosen distance (distance = input minus output, in rows of 7680 bytes):

| distance (rows) | median ms |
|---:|---:|
| -4352 | 48.88 |
| -3264 | 28.87 |
| -2176 | 48.96 |
| -1152 | 8.66 |
| -1090 | 8.69 |
| -1089 | 44.22 |
| -1088 | 38.85 |
| -1087 | 44.02 |
| -1086 | 8.67 |
| -1024 | 8.68 |
| -1000 | 8.68 |
| -545 | 44.22 |
| -544 | 39.15 |
| -543 | 44.02 |
| -272 | 8.66 |
| +1088 | 30.21 |
| +2176 | 13.88 |
| -1088 rows + 64 B | 8.67 |
| -1088 rows + 4 KiB | 8.67 |
| -1088 rows + 8 KiB | 8.67 |

- The slowdown is up to 5.6x at multiples of 544 rows and one row either side (Sobel reads rows y-1, y, y+1 while writing row y). Its size varies with the multiple and with the sign of the distance.
- 544 rows x 7680 B = 4,177,920 B = 255 pages of 16 KiB. Shifting by only 64 B removes it.
- In the np = 4 run, rank 0's Sobel input and output buffers were 1088 rows apart.
- Hypothesis: a memory-dependence prediction effect similar to x86 4K aliasing, with a hashed address comparison. Not verified with counters.
- This microbenchmark was run on battery; only relative timings are meaningful.

Lesson: "communication time" measured as time inside MPI calls includes load imbalance.

## 11. CUDA

Full tables in Appendix A.

### 11.1 Variants and block shape

- blur2d at 4096x4096: naive 2.85, const 1.39, tiled 1.28 ms. Moving the weights to constant memory roughly halves the time.
- Separable blur and Sobel: tiled is about 1.3x to 2.3x slower than naive at 4096x4096 and above.
- Block shape: 32x8 is often the fastest and 8x8 or 32x32 usually the slowest, but not uniformly. Repeats of the same configuration vary by 10% to 30% (GPU clock behaviour).
- Fused kernel against three separate passes: slower at 4096x4096 (3.84 against 2.27 ms naive), faster at 7680x4320 (3.88 against 4.76 ms), slower at 16384x16384 (31.87 against 28.68 ms). No consistent gain, and no transfer saving.

### 11.2 Why tiling loses (Nsight Compute, 4096x4096, 16x16)

| kernel | time ms | DRAM read MB | L1 hit % | L2 hit % | instructions M | barrier stall | registers |
|---|---:|---:|---:|---:|---:|---:|---|
| blur2d naive | 3.54 | 76.1 | 92.8 | 77.4 | 133 | 0 | 58 |
| blur2d const | 2.45 | 75.6 | 90.4 | 78.3 | 126 | 0 | 38 |
| blur2d tiled | 2.19 | 70.7 | 15.9 | 76.6 | 135 | 348 | 36 |
| blur_sep naive | 1.87 | 162 | 69.7 | 60.5 | 89.1 | 0 | 20/24 |
| blur_sep const | 1.62 | 150 | 62.0 | 60.2 | 82.8 | 0 | 17/22 |
| blur_sep tiled | 3.01 | 173 | 5.8 | 59.7 | 179 | 447 | 38/38 |
| sobel naive | 1.04 | 63.0 | 75.3 | 75.4 | 62.5 | 0 | 30 |
| sobel tiled | 1.59 | 66.7 | 15.5 | 74.8 | 98.2 | 370 | 36 |

Profiled times are slightly above benchmark medians because the profiler replays kernels.

- DRAM traffic is essentially the same for naive and tiled: overlapping reads of neighbouring threads already hit in L1 and L2, so there is nothing left to save.
- Tiling adds work: 1.6x (sobel) to 2x (blur_sep) more instructions, plus stalls at __syncthreads().
- Shared-memory bank conflicts are zero in all kernels.
- blur2d, with high reuse per pixel, is the exception: tiled wins, though most of the gain over naive comes from constant memory.

### 11.3 Transfer overhead and pinned memory

- At 16384x16384, transfers are about 75% to 97% of end-to-end time for every CUDA and OpenACC configuration with a separate data region, except acc fused (about 31%).
- Gray on the GPU is slower end to end than sequential CPU code at 4096x4096 (0.3x).
- Bandwidth for large images: pageable about 4.6 GB/s host to device and 4.4 GB/s back; pinned about 12.4 and 13.1 GB/s. Pageable copies go through a driver staging buffer; pinned memory is transferred directly by DMA.
- Pipeline end to end, pageable to pinned: 4096x4096 17.50 to 7.96 ms; 7680x4320 34.87 to 16.73 ms; 16384x16384 264.35 to 114.31 ms. Kernel time is unchanged.
- Even pinned, pipeline transfers are about 1.7x to 3x the kernel time at 4096x4096 and above.

## 12. OpenACC

- Plain kernels: the compiler reported "Loop carried dependence due to exposed use of o prevents parallelization" and generated a serial GPU kernel (gray, sobel, fused) or parallelized only the inner weight loops (blur). Times at 512x512: gray 19.05 ms against 0.02 for parallel; blur2d 98.80 against 0.03; fused 4226.91 against 0.36. It was measured only at 512x512.
- kernels with loop independent performs about the same as parallel loop.
- Data regions matter: pipeline at 16384x16384 takes 1006 ms with per-stage copies against about 266 ms (233 transfer + 33 compute) with data kept on the device.
- OpenACC compute time is comparable to CUDA: faster than CUDA naive for blur2d at 4096x4096 (1.56 against 2.85 ms), slower elsewhere at large sizes (pipeline 16384x16384: 33.25 against 28.68 ms; sobel 20.22 against 9.27 ms).
- Naive fusion is costly: 534.83 ms at 16384x16384 against 31.87 ms for the CUDA fused kernel with shared-memory intermediates.

## 13. Roofline analysis (7680x4320)

Ceilings measured with the project's own microbenchmark: STREAM-style triad for bandwidth (256 MiB arrays), independent multiply-add chains without FMA for peak arithmetic rate.

| machine | threads | triad GB/s | peak GFLOP/s |
|---|---:|---:|---:|
| mac-m5 | 1 | 116.85 | 71.13 |
| mac-m5 | 4 | 118.94 | 264.74 |
| mac-m5 | 10 | 124.05 | 436.75 |
| wsl-x86 | 1 | 10.47 | 15.13 (underestimate) |
| wsl-x86 | 4 | 10.13 | 45.75 (underestimate) |
| wsl-x86 | 8 | 9.70 | 63.18 (underestimate) |

Work model per output pixel (conversions and comparisons not counted; bytes assume each buffer is read or written once, no write-allocate):

| op | operations | bytes | arithmetic intensity (ops/byte) |
|---|---:|---:|---:|
| gray | 6 | 4 | 1.5 |
| blur2d | 51 | 2 | 25.5 |
| blur_sep | 21 | 10 | 2.1 |
| sobel | 19 | 2 | 9.5 |
| pipeline | 46 | 16 | 2.9 |
| fused | 46 | 4 | 11.5 |

M5 attained GOP/s (percent of attainable):

| op | bound at 1 / 10 threads | seq | NEON | omp 10t | omp effective GB/s |
|---|---|---:|---:|---:|---:|
| gray | compute / memory | 22.3 (31%) | 23.6 (33%) | 134.1 (72%) | 89 |
| blur2d | compute / compute | 11.2 (16%) | 29.6 (42%) | 52.6 (12%) | 2 |
| blur_sep | compute / memory | 17.9 (25%) | 40.1 (56%) | 84.4 (32%) | 40 |
| sobel | compute / compute | 16.5 (23%) | 88.5 (124%) | 80.0 (18%) | 8 |
| pipeline | compute / memory | 19.0 (27%) | 46.6 (66%) | 67.4 (19%) | 23 |
| fused | compute / compute | 18.9 (27%) | 47.5 (67%) | 80.3 (18%) | 7 |

- Ridge point on the M5: 0.6 ops/byte at 1 thread (one core nearly saturates memory) and 3.5 at 10 threads. So gray, blur_sep and pipeline become memory-bound only with all cores.
- fused has 4x the arithmetic intensity of pipeline (11.5 against 2.9) for the same operations.
- Sobel exceeds 100% because its work is mostly 16-bit integer but is compared with a float peak.
- OpenMP percentages are against the 10-thread peak and use scalar kernels, so low values are expected.
- Ryzen: triad about 10 GB/s and flat from 1 to 8 threads, ridge 1.4 (1 thread) and 6.5 (8 threads) with the underestimated peak. Do not quote Ryzen peak values or percent-of-peak figures (see section 16).

## 14. Conclusions, limitations, future work

Conclusions (concept by concept):

- Data-level parallelism: intrinsics give 2.6x to 6.6x on stencils; the auto-vectorizer gets most of the way when code is written for it.
- Shared memory: OpenMP gives the best CPU speedup on the M5 with two directive-level choices that matter: schedule on heterogeneous cores, and reduction instead of shared or packed counters.
- Distributed memory: MPI on one node pays for scatter and gather; it helps compute-heavy stencils and not gray; measured communication time can hide load imbalance.
- GPU: kernel speedups of 2x to 50x shrink to 0.3x to 9x end to end; transfers decide.
- Memory hierarchy: manual tiling did not help where hardware caches already captured reuse (CPU blur2d, GPU Sobel and separable blur).
- Directives: OpenACC reaches near-CUDA compute time with far less restructuring, but only with explicit independence and data management.
- The best simple CPU strategy would combine threads and SIMD; this combination was not measured.

Limitations:

- GPU and CPU results are from different machines.
- Free-tier Colab GPU and laptop CPUs: clock, thermal and virtualization noise. Repeated identical configurations differ by up to about 20% on the M5 (seq pipeline 4096x4096: 43.57, 44.47 and 50.67 ms in different sweeps) and more on WSL2 and Colab.
- Synthetic images only (filter run time does not depend on content except through the counting experiment).
- Single-node MPI; no multicore OpenACC benchmark; no counters on macOS; counters on x86 cover the whole process.
- Throughput of the whole system including file input and output was not measured.

Future work: threads combined with SIMD, two-node MPI, OpenACC multicore benchmarks, a better acc fused version with cached intermediates, GPU data kept resident across a stream of images, larger filter radii to find where tiling pays off, and counter-based verification of the buffer-placement effect.

## 15. Figures

Copy these from the repository folder /Users/manish/Projects/PAGP/Theory into the paper folder.

| path | shows |
|---|---|
| report/figs/samples/montage.png | input, gray, blur, Sobel, pipeline outputs (512x512 synthetic) |
| report/figs/mac-m5/compare_4096x4096.png | all CPU backends per operation, M5 |
| report/figs/mac-m5/strong_speedup_7680x4320.png | OpenMP speedup against threads |
| report/figs/mac-m5/strong_efficiency_7680x4320.png | OpenMP efficiency |
| report/figs/mac-m5/weak_pipeline.png | weak scaling, OpenMP and MPI |
| report/figs/mac-m5/sync_counters.png | false sharing, padding, reduction, atomic |
| report/figs/mac-m5/throughput_vs_size.png | throughput against image size |
| report/figs/mac-m5/mpi_strong_speedup_7680x4320.png | MPI speedup |
| report/figs/mac-m5/mpi_strong_efficiency_7680x4320.png | MPI efficiency |
| report/figs/mac-m5/mpi_comm_7680x4320.png | MPI compute and communication split |
| report/figs/mac-m5/roofline_7680x4320.png | M5 roofline |
| report/figs/wsl-x86/ (same names) | the same set for the Ryzen |
| report/figs/colab-t4/gpu_breakdown_16384x16384.png | transfer and compute breakdown |
| report/figs/colab-t4/cuda_variants_16384x16384.png | CUDA variants |
| report/figs/colab-t4/cuda_blocks_7680x4320.png | block shape sweep |
| report/figs/colab-t4/acc_variants_16384x16384.png | OpenACC variants |
| report/figs/colab-t4/gpu_pinned_bandwidth.png | pageable against pinned bandwidth |
| report/figs/colab-t4/gpu_throughput_vs_size.png | GPU throughput against size |

For a short paper, the most useful set is: sample montage, M5 compare, OpenMP speedup, synchronization, MPI communication split, GPU breakdown, roofline.

## 16. Open items and weak points (read before writing)

1. Authors, guide, affiliation, target venue, template and page limit are not decided.
2. WSL peak FLOP/s was measured without native flags and the benchmark spilled registers, so it is too low. Re-run pagp_ceilings on the WSL laptop, or omit the Ryzen peak and percent-of-peak values.
3. Ryzen results look slow and noisy. Sequential gray is about 29x slower than on the M5, and triad bandwidth of 10 GB/s is low for this hardware. WSL2 virtualization or power limits are possible causes (hypothesis; the laptop was recorded as charging at 27%). Consider re-running before submission.
4. Known Ryzen outliers: autovec fused 7680x4320 (165.93 ms, against 283.46 for autovec pipeline); OpenMP weak scaling at 6 threads (557.95 ms); guided blur2d at 8 threads 2048x2048; dynamic sobel at 8 threads 7680x4320; MPI blur2d blocking at 4 ranks; MPI fused overlap at 1 rank.
5. Some configurations were measured twice in one sweep (comparison and scaling or synchronization sections). Section 7 and Appendix A may show different repeats of the same configuration (for example M5 omp gray 4096x4096: 0.80 and 0.91 ms; M5 seq pipeline: 43.57 and 44.47 ms). Use section 7 for headline numbers.
6. Hypotheses not to be stated as facts: store-buffer merging hiding false sharing on arm64; the buffer-placement mechanism; the cause of slow AVX2 gray.
7. The ILP and branch-prediction discussion is limited to the x86 counter table. Memory consistency was not measured; do not claim it.
8. Related work has not been surveyed. The references below are standard sources from general knowledge, not checked against the originals during this project.

## 17. Candidate references (verify every entry before citing)

1. S. Williams, A. Waterman, D. Patterson, "Roofline: an insightful visual performance model for multicore architectures," Communications of the ACM, vol. 52, no. 4, 2009.
2. G. M. Amdahl, "Validity of the single processor approach to achieving large scale computing capabilities," AFIPS Spring Joint Computer Conference, 1967.
3. J. L. Gustafson, "Reevaluating Amdahl's law," Communications of the ACM, vol. 31, no. 5, 1988.
4. L. Dagum, R. Menon, "OpenMP: an industry standard API for shared-memory programming," IEEE Computational Science and Engineering, vol. 5, no. 1, 1998.
5. J. Nickolls, I. Buck, M. Garland, K. Skadron, "Scalable parallel programming with CUDA," ACM Queue, vol. 6, no. 2, 2008.
6. J. D. McCalpin, "Memory bandwidth and machine balance in current high performance computers," IEEE TCCA Newsletter, 1995.
7. Message Passing Interface Forum, "MPI: A Message-Passing Interface Standard," version 4.0, 2021.
8. OpenACC-Standard.org, "The OpenACC Application Programming Interface."
9. J. L. Hennessy, D. A. Patterson, "Computer Architecture: A Quantitative Approach," Morgan Kaufmann.
10. R. C. Gonzalez, R. E. Woods, "Digital Image Processing," Pearson.
11. I. Sobel, G. Feldman, "A 3x3 isotropic gradient operator for image processing," 1968 (usually cited as a talk at the Stanford Artificial Intelligence Project).

## 18. Suggested paper outline

1. Abstract (section 2.2)
2. Introduction (section 3)
3. Background and related work (section 17 plus a literature search)
4. Filters and implementations (sections 4 and 5)
5. Experimental setup (section 6)
6. Results and discussion: overall, SIMD and cache, OpenMP, MPI, GPU, roofline (sections 7 to 13)
7. Conclusion and future work (section 14)

# Appendix A: complete measured data

All times are medians of 10 repetitions, in milliseconds.

### mac-m5: all sizes, median ms

mac-m5, op = gray

| size | seq | autovec | neon | omp static 10t |
|---|---:|---:|---:|---:|
| 512x512 | 0.07 | 0.16 | 0.17 | 0.06 |
| 1024x1024 | 0.27 | 0.27 | 0.28 | 0.08 |
| 2048x2048 | 1.17 | 1.13 | 1.16 | 0.24 |
| 4096x4096 | 4.53 | 5.64 | 4.49 | 0.91 |
| 7680x4320 | 8.92 | 8.61 | 8.44 | 1.47 |
| 16384x16384 | 64.61 | 64.60 | 66.61 | 11.78 |

mac-m5, op = blur2d

| size | seq | seq tiled | autovec | neon | omp static 10t |
|---|---:|---:|---:|---:|---:|
| 512x512 | 2.20 | 1.54 | 0.59 | 0.51 | 0.31 |
| 1024x1024 | 5.17 | 5.17 | 2.24 | 1.87 | 1.13 |
| 2048x2048 | 21.44 | 19.71 | 8.22 | 7.15 | 4.32 |
| 4096x4096 | 76.60 | 76.88 | 33.07 | 29.42 | 16.67 |
| 7680x4320 | 151.72 | 152.58 | 65.47 | 57.21 | 31.90 |
| 16384x16384 | 1311.83 | 1566.00 | 530.68 | 473.69 | 246.80 |

mac-m5, op = blur_sep

| size | seq | autovec | neon | omp static 10t |
|---|---:|---:|---:|---:|
| 512x512 | 0.29 | 0.16 | 0.14 | 0.17 |
| 1024x1024 | 1.27 | 0.72 | 0.59 | 0.36 |
| 2048x2048 | 5.09 | 2.91 | 2.38 | 1.15 |
| 4096x4096 | 20.52 | 11.50 | 8.97 | 4.40 |
| 7680x4320 | 39.03 | 21.00 | 17.36 | 8.24 |
| 16384x16384 | 289.83 | 166.14 | 136.42 | 64.79 |

mac-m5, op = sobel

| size | seq | autovec | neon | omp static 10t |
|---|---:|---:|---:|---:|
| 512x512 | 0.30 | 0.10 | 0.06 | 0.10 |
| 1024x1024 | 1.23 | 0.42 | 0.26 | 0.29 |
| 2048x2048 | 5.24 | 1.74 | 1.02 | 1.02 |
| 4096x4096 | 19.57 | 6.64 | 3.87 | 4.02 |
| 7680x4320 | 38.17 | 11.81 | 7.12 | 7.93 |
| 16384x16384 | 314.21 | 96.36 | 57.79 | 61.44 |

mac-m5, op = pipeline

| size | seq | autovec | neon | omp static 10t |
|---|---:|---:|---:|---:|
| 512x512 | 0.68 | 0.34 | 0.28 | 0.31 |
| 1024x1024 | 2.93 | 1.43 | 1.14 | 0.72 |
| 2048x2048 | 11.62 | 5.71 | 4.55 | 2.40 |
| 4096x4096 | 44.47 | 20.75 | 16.73 | 9.59 |
| 7680x4320 | 80.49 | 40.87 | 32.74 | 18.19 |
| 16384x16384 | 668.70 | 327.30 | 264.85 | 140.39 |

mac-m5, op = fused

| size | seq | autovec | neon | omp static 10t |
|---|---:|---:|---:|---:|
| 512x512 | 0.68 | 0.34 | 0.28 | 0.19 |
| 1024x1024 | 2.88 | 1.43 | 1.14 | 0.63 |
| 2048x2048 | 11.70 | 5.72 | 4.57 | 2.29 |
| 4096x4096 | 45.28 | 20.45 | 16.25 | 9.13 |
| 7680x4320 | 80.95 | 40.43 | 32.13 | 18.26 |
| 16384x16384 | 700.96 | 328.09 | 260.80 | 142.30 |

mac-m5 OpenMP strong scaling, gray, 2048x2048, median ms (columns = threads)

| variant | 1 | 2 | 4 | 6 | 8 | 10 |
|---|---:|---:|---:|---:|---:|---:|
| static | 1.03 | 0.52 | 0.29 | 0.29 | 0.23 | 0.22 |
| dynamic | 1.05 | 0.59 | 0.39 | 0.27 | 0.25 | 0.22 |
| guided | 1.09 | 0.55 | 0.29 | 0.24 | 0.21 | 0.19 |

mac-m5 OpenMP strong scaling, blur2d, 2048x2048, median ms (columns = threads)

| variant | 1 | 2 | 4 | 6 | 8 | 10 |
|---|---:|---:|---:|---:|---:|---:|
| static | 19.17 | 9.99 | 5.97 | 5.99 | 4.67 | 4.43 |
| dynamic | 21.42 | 10.60 | 5.94 | 4.87 | 4.26 | 3.78 |
| guided | 21.42 | 10.71 | 5.91 | 4.82 | 4.07 | 3.92 |

mac-m5 OpenMP strong scaling, blur_sep, 2048x2048, median ms (columns = threads)

| variant | 1 | 2 | 4 | 6 | 8 | 10 |
|---|---:|---:|---:|---:|---:|---:|
| static | 5.36 | 2.69 | 1.58 | 1.42 | 1.14 | 1.12 |
| dynamic | 5.33 | 2.92 | 1.66 | 1.37 | 1.24 | 1.15 |
| guided | 5.32 | 2.67 | 1.46 | 1.18 | 1.57 | 1.36 |

mac-m5 OpenMP strong scaling, sobel, 2048x2048, median ms (columns = threads)

| variant | 1 | 2 | 4 | 6 | 8 | 10 |
|---|---:|---:|---:|---:|---:|---:|
| static | 5.08 | 2.60 | 2.00 | 1.43 | 1.07 | 1.03 |
| dynamic | 5.07 | 2.81 | 1.47 | 1.19 | 1.02 | 0.88 |
| guided | 5.05 | 2.44 | 1.36 | 1.12 | 0.95 | 0.85 |

mac-m5 OpenMP strong scaling, pipeline, 2048x2048, median ms (columns = threads)

| variant | 1 | 2 | 4 | 6 | 8 | 10 |
|---|---:|---:|---:|---:|---:|---:|
| static | 11.65 | 5.61 | 3.13 | 3.12 | 2.45 | 2.41 |
| dynamic | 11.62 | 6.18 | 3.53 | 2.99 | 2.59 | 2.38 |
| guided | 11.61 | 5.62 | 3.21 | 2.58 | 2.26 | 2.17 |

mac-m5 OpenMP strong scaling, fused, 2048x2048, median ms (columns = threads)

| variant | 1 | 2 | 4 | 6 | 8 | 10 |
|---|---:|---:|---:|---:|---:|---:|
| static | 12.37 | 5.94 | 3.33 | 3.41 | 2.47 | 2.34 |
| dynamic | 12.22 | 5.95 | 3.33 | 2.80 | 2.25 | 2.04 |
| guided | 12.19 | 5.95 | 3.29 | 2.81 | 2.25 | 2.11 |

mac-m5 OpenMP strong scaling, gray, 7680x4320, median ms (columns = threads)

| variant | 1 | 2 | 4 | 6 | 8 | 10 |
|---|---:|---:|---:|---:|---:|---:|
| static | 9.11 | 4.47 | 2.24 | 2.12 | 1.65 | 1.48 |
| dynamic | 8.07 | 4.32 | 2.42 | 1.96 | 1.66 | 1.46 |
| guided | 7.99 | 4.08 | 2.31 | 1.79 | 1.49 | 1.28 |

mac-m5 OpenMP strong scaling, blur2d, 7680x4320, median ms (columns = threads)

| variant | 1 | 2 | 4 | 6 | 8 | 10 |
|---|---:|---:|---:|---:|---:|---:|
| static | 152.34 | 86.69 | 47.29 | 40.01 | 50.97 | 32.16 |
| dynamic | 153.08 | 84.30 | 47.10 | 38.22 | 32.44 | 28.39 |
| guided | 153.88 | 84.72 | 47.91 | 39.00 | 33.09 | 29.10 |

mac-m5 OpenMP strong scaling, blur_sep, 7680x4320, median ms (columns = threads)

| variant | 1 | 2 | 4 | 6 | 8 | 10 |
|---|---:|---:|---:|---:|---:|---:|
| static | 40.18 | 20.74 | 11.33 | 10.90 | 8.32 | 8.26 |
| dynamic | 40.57 | 21.26 | 12.10 | 9.56 | 8.17 | 7.59 |
| guided | 40.54 | 20.61 | 11.33 | 8.92 | 7.47 | 6.80 |

mac-m5 OpenMP strong scaling, sobel, 7680x4320, median ms (columns = threads)

| variant | 1 | 2 | 4 | 6 | 8 | 10 |
|---|---:|---:|---:|---:|---:|---:|
| static | 38.45 | 20.03 | 11.39 | 10.86 | 8.36 | 7.88 |
| dynamic | 39.54 | 21.63 | 11.41 | 9.22 | 7.73 | 6.73 |
| guided | 38.52 | 20.07 | 10.64 | 8.77 | 7.36 | 6.42 |

mac-m5 OpenMP strong scaling, pipeline, 7680x4320, median ms (columns = threads)

| variant | 1 | 2 | 4 | 6 | 8 | 10 |
|---|---:|---:|---:|---:|---:|---:|
| static | 85.10 | 46.39 | 25.51 | 24.43 | 19.55 | 22.66 |
| dynamic | 86.85 | 49.11 | 27.03 | 21.56 | 17.88 | 17.12 |
| guided | 87.74 | 46.66 | 25.35 | 20.09 | 16.82 | 15.81 |

mac-m5 OpenMP strong scaling, fused, 7680x4320, median ms (columns = threads)

| variant | 1 | 2 | 4 | 6 | 8 | 10 |
|---|---:|---:|---:|---:|---:|---:|
| static | 88.92 | 47.91 | 26.26 | 23.10 | 18.75 | 19.01 |
| dynamic | 87.14 | 47.45 | 26.02 | 21.16 | 17.47 | 16.03 |
| guided | 89.78 | 47.67 | 25.96 | 21.17 | 19.19 | 17.68 |

mac-m5 synchronization variants, gray 4096x4096, median ms (columns = threads)

| variant | 1 | 2 | 4 | 6 | 8 | 10 |
|---|---:|---:|---:|---:|---:|---:|
| static | 4.62 | 2.19 | 1.19 | 1.10 | 0.86 | 0.91 |
| false_sharing | 35.52 | 61.22 | 95.58 | 90.43 | 192.49 | 88.08 |
| padded | 33.29 | 18.54 | 13.69 | 9.40 | 7.18 | 6.78 |
| padded64 | 35.83 | 18.34 | 12.65 | 12.29 | 10.41 | 11.84 |
| false_sharing_volatile | - | - | - | - | - | - |
| padded_volatile | - | - | - | - | - | - |
| reduction | 15.35 | 7.27 | 4.10 | 4.26 | 3.26 | 3.17 |
| atomic | 36.48 | 66.10 | 91.60 | 248.03 | 229.04 | 292.49 |

mac-m5 weak scaling, pipeline, 4096 x (1024 x workers), median ms

| workers | seq (same size) | omp static | mpi blocking | mpi overlap |
|---|---:|---:|---:|---:|
| 1 | 11.18 | 11.16 | 12.00 | 11.81 |
| 2 | 21.73 | 11.79 | 13.46 | 13.61 |
| 4 | 44.47 | 12.93 | 18.62 | 19.13 |
| 6 | 66.69 | 18.47 | 30.23 | 28.07 |
| 8 | 89.60 | 19.72 | 34.56 | 28.14 |
| 10 | 128.42 | 23.44 | 36.49 | 38.17 |

mac-m5 MPI strong scaling, 7680x4320: median ms / comm ms (columns = ranks). seq from the same file in the second column.

| op, variant | seq | 1 | 2 | 4 | 6 | 8 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| gray, blocking | 8.92 | 11.34 / 2.47 | 7.35 / 3.20 | 5.64 / 3.32 | 6.23 / 4.68 | 6.95 / 5.74 | 7.71 / 6.71 |
| blur2d, blocking | 151.72 | 152.97 / 1.19 | 82.66 / 1.42 | 48.53 / 1.69 | 44.82 / 10.79 | 40.13 / 9.91 | 42.89 / 9.19 |
| blur2d, overlap | 151.72 | 153.68 / 1.18 | 85.79 / 1.77 | 49.70 / 2.07 | 44.01 / 6.39 | 40.45 / 10.84 | 43.47 / 10.19 |
| blur_sep, blocking | 39.44 | 39.42 / 1.18 | 23.77 / 1.55 | 13.09 / 1.74 | 13.84 / 5.83 | 12.38 / 6.02 | 12.34 / 7.25 |
| blur_sep, overlap | 39.44 | 41.77 / 1.16 | 22.62 / 1.61 | 13.33 / 1.72 | 13.65 / 5.68 | 11.96 / 6.09 | 12.22 / 7.46 |
| sobel, blocking | 39.20 | 40.15 / 1.14 | 22.09 / 1.70 | 13.03 / 1.87 | 14.41 / 7.00 | 12.59 / 6.60 | 17.79 / 7.82 |
| sobel, overlap | 39.20 | 40.78 / 1.15 | 23.09 / 2.04 | 13.07 / 1.80 | 15.45 / 6.07 | 12.71 / 6.91 | 17.49 / 7.47 |
| pipeline, blocking | 84.07 | 87.39 / 2.31 | 50.40 / 3.22 | 68.53 / 43.37 | 30.47 / 12.82 | 28.66 / 12.34 | 32.93 / 15.21 |
| pipeline, overlap | 84.07 | 91.74 / 2.43 | 49.59 / 3.26 | 69.44 / 44.15 | 30.88 / 12.15 | 27.79 / 13.99 | 29.03 / 11.85 |
| fused, blocking | 79.81 | 89.37 / 2.42 | 49.50 / 3.28 | 31.52 / 6.12 | 27.21 / 8.14 | 25.75 / 10.46 | 26.19 / 15.46 |
| fused, overlap | 79.81 | 87.79 / 2.32 | 49.07 / 2.98 | 29.53 / 4.29 | 26.20 / 7.93 | 22.90 / 6.82 | 27.52 / 16.89 |

### wsl-x86: all sizes, median ms

wsl-x86, op = gray

| size | seq | autovec | avx2 | omp static 8t |
|---|---:|---:|---:|---:|
| 512x512 | 2.13 | 0.60 | 0.74 | 2.76 |
| 1024x1024 | 7.33 | 2.48 | 3.08 | 8.16 |
| 2048x2048 | 30.68 | 9.72 | 12.34 | 10.18 |
| 4096x4096 | 130.20 | 39.34 | 48.24 | 30.24 |
| 7680x4320 | 239.51 | 72.94 | 101.20 | 66.08 |
| 16384x16384 | 1973.90 | 630.01 | 806.31 | 641.08 |

wsl-x86, op = blur2d

| size | seq | seq tiled | autovec | avx2 | omp static 8t |
|---|---:|---:|---:|---:|---:|
| 512x512 | 12.39 | 11.56 | 2.69 | 2.44 | 8.42 |
| 1024x1024 | 50.16 | 49.21 | 10.08 | 8.94 | 19.36 |
| 2048x2048 | 194.02 | 204.49 | 37.44 | 35.82 | 55.76 |
| 4096x4096 | 805.55 | 803.53 | 164.61 | 142.65 | 232.74 |
| 7680x4320 | 1594.12 | 1581.82 | 286.66 | 267.69 | 468.96 |
| 16384x16384 | 12806.93 | 12876.16 | 2479.69 | 2199.23 | 3458.02 |

wsl-x86, op = blur_sep

| size | seq | autovec | avx2 | omp static 8t |
|---|---:|---:|---:|---:|
| 512x512 | 3.02 | 0.80 | 0.59 | 14.83 |
| 1024x1024 | 12.22 | 3.25 | 2.52 | 7.16 |
| 2048x2048 | 47.89 | 12.82 | 10.18 | 13.28 |
| 4096x4096 | 128.31 | 51.18 | 42.46 | 72.17 |
| 7680x4320 | 374.52 | 99.16 | 78.04 | 114.39 |
| 16384x16384 | 3109.32 | 868.45 | 705.06 | 1075.03 |

wsl-x86, op = sobel

| size | seq | autovec | avx2 | omp static 8t |
|---|---:|---:|---:|---:|
| 512x512 | 4.29 | 0.89 | 0.48 | 7.96 |
| 1024x1024 | 15.34 | 3.47 | 1.95 | 5.03 |
| 2048x2048 | 55.70 | 12.84 | 6.61 | 18.32 |
| 4096x4096 | 292.82 | 54.53 | 44.16 | 79.84 |
| 7680x4320 | 571.28 | 103.78 | 54.06 | 156.88 |
| 16384x16384 | 4041.40 | 860.78 | 575.38 | 1417.02 |

wsl-x86, op = pipeline

| size | seq | autovec | avx2 | omp static 8t |
|---|---:|---:|---:|---:|
| 512x512 | 8.79 | 2.38 | 1.94 | 6.79 |
| 1024x1024 | 34.82 | 9.06 | 7.64 | 14.90 |
| 2048x2048 | 138.39 | 36.00 | 29.66 | 52.61 |
| 4096x4096 | 562.03 | 138.22 | 115.22 | 182.68 |
| 7680x4320 | 1117.18 | 283.46 | 233.38 | 300.08 |
| 16384x16384 | 9428.49 | 2279.21 | 1853.06 | 2687.70 |

wsl-x86, op = fused

| size | seq | autovec | avx2 | omp static 8t |
|---|---:|---:|---:|---:|
| 512x512 | 8.82 | 2.39 | 1.92 | 5.20 |
| 1024x1024 | 34.83 | 8.93 | 7.32 | 12.53 |
| 2048x2048 | 134.71 | 35.69 | 26.35 | 43.85 |
| 4096x4096 | 581.14 | 157.22 | 114.85 | 257.75 |
| 7680x4320 | 1120.00 | 165.93 | 233.37 | 367.39 |
| 16384x16384 | 9072.03 | 2275.02 | 1890.60 | 2165.81 |

wsl-x86 OpenMP strong scaling, gray, 2048x2048, median ms (columns = threads)

| variant | 1 | 2 | 4 | 6 | 8 |
|---|---:|---:|---:|---:|---:|
| static | 30.14 | 15.04 | 13.11 | 9.47 | 11.11 |
| dynamic | 31.64 | 16.20 | 10.62 | 8.63 | 11.47 |
| guided | 29.78 | 15.16 | 11.96 | 11.51 | 10.00 |

wsl-x86 OpenMP strong scaling, blur2d, 2048x2048, median ms (columns = threads)

| variant | 1 | 2 | 4 | 6 | 8 |
|---|---:|---:|---:|---:|---:|
| static | 202.75 | 116.67 | 70.15 | 58.90 | 81.58 |
| dynamic | 201.28 | 110.22 | 68.84 | 56.08 | 54.45 |
| guided | 204.87 | 114.08 | 72.86 | 58.03 | 95.72 |

wsl-x86 OpenMP strong scaling, blur_sep, 2048x2048, median ms (columns = threads)

| variant | 1 | 2 | 4 | 6 | 8 |
|---|---:|---:|---:|---:|---:|
| static | 48.74 | 24.74 | 21.46 | 16.02 | 18.79 |
| dynamic | 47.21 | 28.52 | 19.32 | 13.89 | 14.46 |
| guided | 48.32 | 24.25 | 18.01 | 13.34 | 14.72 |

wsl-x86 OpenMP strong scaling, sobel, 2048x2048, median ms (columns = threads)

| variant | 1 | 2 | 4 | 6 | 8 |
|---|---:|---:|---:|---:|---:|
| static | 59.96 | 34.09 | 25.88 | 18.56 | 16.97 |
| dynamic | 62.65 | 36.18 | 20.96 | 21.61 | 14.93 |
| guided | 63.17 | 32.88 | 20.70 | 18.64 | 15.77 |

wsl-x86 OpenMP strong scaling, pipeline, 2048x2048, median ms (columns = threads)

| variant | 1 | 2 | 4 | 6 | 8 |
|---|---:|---:|---:|---:|---:|
| static | 139.39 | 80.30 | 58.08 | 45.60 | 36.11 |
| dynamic | 139.57 | 87.74 | 47.30 | 38.26 | 35.22 |
| guided | 143.93 | 82.26 | 45.67 | 40.11 | 37.14 |

wsl-x86 OpenMP strong scaling, fused, 2048x2048, median ms (columns = threads)

| variant | 1 | 2 | 4 | 6 | 8 |
|---|---:|---:|---:|---:|---:|
| static | 146.79 | 77.78 | 49.57 | 39.69 | 34.50 |
| dynamic | 149.34 | 82.29 | 45.18 | 36.48 | 36.17 |
| guided | 148.27 | 83.24 | 47.87 | 38.61 | 34.30 |

wsl-x86 OpenMP strong scaling, gray, 7680x4320, median ms (columns = threads)

| variant | 1 | 2 | 4 | 6 | 8 |
|---|---:|---:|---:|---:|---:|
| static | 240.57 | 136.08 | 83.82 | 68.07 | 63.39 |
| dynamic | 237.83 | 132.72 | 78.22 | 61.44 | 58.99 |
| guided | 241.83 | 131.31 | 77.60 | 61.87 | 60.19 |

wsl-x86 OpenMP strong scaling, blur2d, 7680x4320, median ms (columns = threads)

| variant | 1 | 2 | 4 | 6 | 8 |
|---|---:|---:|---:|---:|---:|
| static | 1578.41 | 844.49 | 527.39 | 420.98 | 412.25 |
| dynamic | 1603.79 | 878.53 | 530.50 | 411.76 | 382.27 |
| guided | 1617.59 | 885.11 | 506.11 | 413.83 | 392.25 |

wsl-x86 OpenMP strong scaling, blur_sep, 7680x4320, median ms (columns = threads)

| variant | 1 | 2 | 4 | 6 | 8 |
|---|---:|---:|---:|---:|---:|
| static | 379.67 | 214.47 | 132.81 | 105.72 | 96.56 |
| dynamic | 382.74 | 220.30 | 121.22 | 118.18 | 92.37 |
| guided | 375.15 | 211.74 | 128.41 | 104.15 | 131.19 |

wsl-x86 OpenMP strong scaling, sobel, 7680x4320, median ms (columns = threads)

| variant | 1 | 2 | 4 | 6 | 8 |
|---|---:|---:|---:|---:|---:|
| static | 490.97 | 274.91 | 161.38 | 141.45 | 128.01 |
| dynamic | 494.26 | 276.94 | 158.10 | 144.44 | 297.52 |
| guided | 705.12 | 262.50 | 158.55 | 136.51 | 123.61 |

wsl-x86 OpenMP strong scaling, pipeline, 7680x4320, median ms (columns = threads)

| variant | 1 | 2 | 4 | 6 | 8 |
|---|---:|---:|---:|---:|---:|
| static | 1059.80 | 584.62 | 367.07 | 300.60 | 282.84 |
| dynamic | 1062.35 | 588.22 | 366.59 | 284.56 | 276.98 |
| guided | 1041.44 | 616.99 | 359.29 | 282.50 | 262.03 |

wsl-x86 OpenMP strong scaling, fused, 7680x4320, median ms (columns = threads)

| variant | 1 | 2 | 4 | 6 | 8 |
|---|---:|---:|---:|---:|---:|
| static | 1145.98 | 618.46 | 387.65 | 292.19 | 259.68 |
| dynamic | 1228.19 | 582.64 | 325.89 | 268.10 | 254.28 |
| guided | 1099.37 | 599.73 | 350.53 | 272.48 | 254.97 |

wsl-x86 synchronization variants, gray 4096x4096, median ms (columns = threads)

| variant | 1 | 2 | 4 | 6 | 8 |
|---|---:|---:|---:|---:|---:|
| static | 119.14 | 60.19 | 43.93 | 34.73 | 30.24 |
| false_sharing | 208.96 | 184.80 | 196.42 | 107.57 | 124.71 |
| padded | 212.99 | 117.48 | 64.16 | 57.39 | 37.74 |
| padded64 | 212.12 | 119.50 | 64.60 | 67.30 | 39.47 |
| false_sharing_volatile | 158.85 | 108.23 | 62.72 | 69.80 | 77.84 |
| padded_volatile | 156.01 | 83.83 | 56.04 | 42.22 | 40.34 |
| reduction | 116.11 | 58.36 | 43.29 | 34.12 | 29.11 |
| atomic | 201.86 | 247.09 | 280.45 | 280.68 | 199.93 |

wsl-x86 weak scaling, pipeline, 4096 x (1024 x workers), median ms

| workers | seq (same size) | omp static | mpi blocking | mpi overlap |
|---|---:|---:|---:|---:|
| 1 | 144.68 | 141.44 | 133.80 | 134.45 |
| 2 | 272.40 | 149.07 | 158.04 | 154.13 |
| 4 | 562.03 | 208.90 | 203.13 | 200.13 |
| 6 | 818.45 | 557.95 | 243.87 | 238.33 |
| 8 | 1039.59 | 294.65 | 327.48 | 313.65 |

wsl-x86 MPI strong scaling, 7680x4320: median ms / comm ms (columns = ranks). seq from the same file in the second column.

| op, variant | seq | 1 | 2 | 4 | 6 | 8 |
|---|---:|---:|---:|---:|---:|---:|
| gray, blocking | 237.50 | 261.41 / 27.28 | 165.91 / 38.35 | 123.81 / 54.70 | 100.09 / 53.63 | 152.97 / 105.33 |
| blur2d, blocking | 1541.97 | 1598.78 / 13.42 | 874.88 / 21.75 | 1100.87 / 243.82 | 430.70 / 51.69 | 438.24 / 69.04 |
| blur2d, overlap | 1541.97 | 1584.02 / 14.05 | 860.95 / 21.30 | 524.60 / 54.72 | 447.65 / 63.18 | 409.64 / 48.88 |
| blur_sep, blocking | 366.19 | 389.51 / 13.92 | 220.76 / 19.08 | 153.29 / 35.04 | 160.16 / 57.42 | 126.05 / 36.87 |
| blur_sep, overlap | 366.19 | 426.97 / 19.90 | 349.11 / 67.31 | 187.32 / 40.19 | 127.63 / 36.62 | 145.04 / 59.83 |
| sobel, blocking | 490.74 | 501.57 / 13.98 | 291.37 / 20.87 | 183.47 / 40.94 | 161.67 / 44.59 | 190.16 / 77.96 |
| sobel, overlap | 490.74 | 531.54 / 15.27 | 295.88 / 26.75 | 185.32 / 37.89 | 153.76 / 42.41 | 142.89 / 35.18 |
| pipeline, blocking | 1105.05 | 1132.22 / 28.32 | 640.70 / 41.81 | 401.13 / 77.54 | 321.59 / 78.03 | 327.15 / 83.47 |
| pipeline, overlap | 1105.05 | 1153.84 / 29.80 | 637.16 / 43.78 | 381.59 / 72.54 | 329.62 / 71.00 | 321.06 / 90.45 |
| fused, blocking | 1099.96 | 1136.29 / 28.81 | 607.85 / 41.98 | 387.63 / 67.88 | 321.19 / 72.79 | 428.07 / 192.18 |
| fused, overlap | 1099.96 | 1696.07 / 53.36 | 611.28 / 42.30 | 355.05 / 58.61 | 304.11 / 57.27 | 301.30 / 70.68 |

### colab-t4 CUDA, block 16x16: h2d / kernel / d2h in ms

| op, variant | 512x512 | 1024x1024 | 2048x2048 | 4096x4096 | 7680x4320 | 16384x16384 |
|---|---:|---:|---:|---:|---:|---:|
| gray, naive | 0.23 / 0.02 / 0.09 | 0.74 / 0.02 / 0.35 | 2.61 / 0.10 / 0.98 | 10.67 / 0.51 / 3.67 | 21.77 / 1.05 / 7.30 | 180.02 / 8.20 / 60.53 |
| blur2d, naive | 0.08 / 0.04 / 0.08 | 0.31 / 0.09 / 0.31 | 0.91 / 0.34 / 0.98 | 3.41 / 2.85 / 3.69 | 6.98 / 5.73 / 7.21 | 57.11 / 21.92 / 57.56 |
| blur2d, const | 0.08 / 0.03 / 0.08 | 0.29 / 0.07 / 0.32 | 0.94 / 0.25 / 1.00 | 3.53 / 1.39 / 3.77 | 6.98 / 3.57 / 7.12 | 57.68 / 15.12 / 56.76 |
| blur2d, tiled | 0.08 / 0.02 / 0.09 | 0.31 / 0.06 / 0.32 | 0.94 / 0.24 / 0.98 | 3.45 / 1.28 / 3.68 | 7.69 / 3.33 / 7.72 | 57.84 / 14.51 / 57.72 |
| blur_sep, naive | 0.08 / 0.02 / 0.09 | 0.30 / 0.07 / 0.31 | 1.00 / 0.28 / 1.04 | 3.40 / 1.23 / 3.63 | 6.99 / 2.60 / 7.08 | 59.58 / 14.41 / 60.20 |
| blur_sep, const | 0.08 / 0.02 / 0.08 | 0.30 / 0.06 / 0.31 | 0.94 / 0.29 / 1.03 | 3.49 / 1.17 / 3.64 | 7.05 / 2.25 / 7.14 | 56.93 / 14.03 / 56.68 |
| blur_sep, tiled | 0.08 / 0.03 / 0.08 | 0.30 / 0.10 / 0.32 | 0.92 / 0.48 / 1.00 | 3.38 / 2.44 / 3.63 | 7.03 / 5.94 / 7.09 | 58.04 / 23.16 / 58.30 |
| sobel, naive | 0.08 / 0.01 / 0.09 | 0.32 / 0.03 / 0.35 | 0.93 / 0.16 / 1.01 | 3.57 / 0.74 / 3.79 | 6.95 / 1.57 / 7.08 | 57.07 / 9.27 / 56.33 |
| sobel, tiled | 0.08 / 0.02 / 0.08 | 0.30 / 0.04 / 0.32 | 1.03 / 0.24 / 1.09 | 3.91 / 0.98 / 4.13 | 7.10 / 2.92 / 7.24 | 57.65 / 13.14 / 57.36 |
| pipeline, naive | 0.22 / 0.04 / 0.09 | 0.78 / 0.12 / 0.33 | 2.62 / 0.56 / 1.02 | 11.00 / 2.27 / 3.74 | 24.21 / 4.76 / 7.91 | 170.60 / 28.68 / 57.14 |
| pipeline, const | 0.22 / 0.03 / 0.09 | 0.72 / 0.12 / 0.32 | 2.68 / 0.55 / 1.11 | 10.80 / 2.86 / 3.71 | 21.34 / 4.55 / 7.13 | 171.99 / 28.12 / 59.27 |
| pipeline, tiled | 0.23 / 0.05 / 0.09 | 0.74 / 0.16 / 0.31 | 2.64 / 0.81 / 1.00 | 11.04 / 4.57 / 3.76 | 21.39 / 5.75 / 7.20 | 180.75 / 43.03 / 61.52 |
| fused, tiled | 0.22 / 0.04 / 0.09 | 0.70 / 0.12 / 0.31 | 2.82 / 0.65 / 1.05 | 10.91 / 3.84 / 3.75 | 21.34 / 3.88 / 7.10 | 175.69 / 31.87 / 57.31 |

CUDA block-shape sweep, 4096x4096, kernel ms (repeated 16x16 rows: the first one is shown)

| op, variant | 8x8 | 16x16 | 32x8 | 32x32 |
|---|---:|---:|---:|---:|
| blur2d, naive | 4.29 | 2.85 | 2.18 | 2.77 |
| blur2d, const | 2.84 | 1.39 | 1.05 | 1.67 |
| blur2d, tiled | 1.39 | 1.28 | 1.51 | 2.13 |
| sobel, naive | 1.22 | 0.74 | 0.81 | 1.09 |
| sobel, tiled | 1.26 | 0.98 | 1.19 | 1.67 |
| pipeline, naive | 3.33 | 2.27 | 2.28 | 2.82 |
| pipeline, const | 2.64 | 2.86 | 2.30 | 2.64 |
| pipeline, tiled | 3.17 | 4.57 | 4.36 | 6.15 |
| fused, tiled | 4.53 | 3.84 | 3.83 | 3.55 |

CUDA block-shape sweep, 7680x4320, kernel ms (repeated 16x16 rows: the first one is shown)

| op, variant | 8x8 | 16x16 | 32x8 | 32x32 |
|---|---:|---:|---:|---:|
| blur2d, naive | 6.51 | 5.73 | 3.73 | 4.78 |
| blur2d, const | 8.15 | 3.57 | 2.78 | 4.73 |
| blur2d, tiled | 3.47 | 3.33 | 2.76 | 5.95 |
| sobel, naive | 2.31 | 1.57 | 1.25 | 2.22 |
| sobel, tiled | 2.72 | 2.92 | 2.83 | 3.82 |
| pipeline, naive | 5.75 | 4.76 | 4.75 | 5.07 |
| pipeline, const | 4.54 | 4.55 | 3.09 | 5.66 |
| pipeline, tiled | 5.92 | 5.75 | 4.88 | 6.47 |
| fused, tiled | 4.96 | 3.88 | 5.57 | 5.11 |

Pageable vs pinned host memory (naive, 16x16): h2d / kernel / d2h in ms, then end-to-end

| op | size | pageable | e2e | pinned | e2e |
|---|---|---:|---:|---:|---:|
| gray | 512x512 | 0.22 / 0.02 / 0.09 | 0.34 | 0.08 / 0.01 / 0.03 | 0.12 |
| gray | 1024x1024 | 0.70 / 0.02 / 0.32 | 1.05 | 0.27 / 0.02 / 0.09 | 0.38 |
| gray | 2048x2048 | 2.69 / 0.11 / 1.10 | 3.90 | 1.06 / 0.12 / 0.33 | 1.52 |
| gray | 4096x4096 | 10.69 / 0.48 / 3.90 | 15.07 | 4.08 / 0.50 / 1.29 | 5.88 |
| gray | 7680x4320 | 21.22 / 0.94 / 7.63 | 29.79 | 8.07 / 1.14 / 2.54 | 11.75 |
| gray | 16384x16384 | 174.71 / 7.61 / 61.30 | 243.63 | 65.09 / 6.28 / 20.42 | 91.79 |
| sobel | 512x512 | 0.08 / 0.02 / 0.09 | 0.19 | 0.03 / 0.01 / 0.03 | 0.07 |
| sobel | 1024x1024 | 0.32 / 0.04 / 0.36 | 0.71 | 0.10 / 0.03 / 0.09 | 0.22 |
| sobel | 2048x2048 | 0.94 / 0.16 / 1.09 | 2.19 | 0.35 / 0.16 / 0.33 | 0.85 |
| sobel | 4096x4096 | 3.33 / 0.65 / 3.86 | 7.83 | 1.37 / 0.78 / 1.29 | 3.44 |
| sobel | 7680x4320 | 6.80 / 1.56 / 7.57 | 15.93 | 2.70 / 1.71 / 2.54 | 6.96 |
| sobel | 16384x16384 | 58.03 / 9.64 / 60.81 | 128.48 | 21.72 / 7.52 / 20.43 | 49.66 |
| pipeline | 512x512 | 0.22 / 0.04 / 0.09 | 0.35 | 0.07 / 0.03 / 0.03 | 0.14 |
| pipeline | 1024x1024 | 0.70 / 0.12 / 0.33 | 1.15 | 0.27 / 0.12 / 0.09 | 0.48 |
| pipeline | 2048x2048 | 2.53 / 0.58 / 1.03 | 4.14 | 1.03 / 0.56 / 0.33 | 1.93 |
| pipeline | 4096x4096 | 10.79 / 2.77 / 3.94 | 17.50 | 4.08 / 2.58 / 1.29 | 7.96 |
| pipeline | 7680x4320 | 21.43 / 5.78 / 7.66 | 34.87 | 8.07 / 6.12 / 2.54 | 16.73 |
| pipeline | 16384x16384 | 175.11 / 28.18 / 61.06 | 264.35 | 65.11 / 28.78 / 20.43 | 114.31 |

### colab-t4 OpenACC GPU: h2d / compute / d2h in ms; copy variant is one number (transfers included)

| op, variant | 512x512 | 1024x1024 | 2048x2048 | 4096x4096 | 7680x4320 | 16384x16384 |
|---|---:|---:|---:|---:|---:|---:|
| gray, parallel | 0.23 / 0.02 / 0.08 | 0.70 / 0.04 / 0.28 | 2.66 / 0.13 / 1.00 | 11.02 / 0.42 / 3.92 | 21.76 / 0.80 / 7.74 | 177.98 / 13.23 / 62.48 |
| gray, kernels_indep | 0.23 / 0.02 / 0.07 | 0.72 / 0.04 / 0.28 | 2.60 / 0.13 / 1.02 | 10.90 / 0.42 / 3.86 | 23.21 / 1.08 / 8.28 | 180.26 / 12.52 / 63.61 |
| gray, kernels | 0.23 / 19.05 / 0.10 | - | - | - | - | - |
| gray, copy | 0.38 | 1.07 | 3.71 | 15.22 | 34.37 | 249.88 |
| blur2d, parallel | 0.08 / 0.03 / 0.08 | 0.33 / 0.09 / 0.32 | 0.93 / 0.34 / 0.95 | 3.43 / 1.56 / 3.87 | 7.37 / 4.69 / 7.81 | 57.91 / 39.42 / 61.50 |
| blur2d, kernels_indep | 0.08 / 0.03 / 0.08 | 0.32 / 0.09 / 0.33 | 0.94 / 0.38 / 0.87 | 3.44 / 1.42 / 3.85 | 7.29 / 3.75 / 7.77 | 58.03 / 38.57 / 61.13 |
| blur2d, kernels | 0.09 / 98.80 / 0.12 | - | - | - | - | - |
| blur2d, copy | 0.20 | 0.66 | 2.21 | 8.77 | 19.85 | 170.12 |
| blur_sep, parallel | 0.08 / 0.04 / 0.08 | 0.30 / 0.09 / 0.27 | 1.02 / 0.36 / 0.95 | 3.44 / 1.92 / 3.90 | 7.27 / 3.81 / 7.68 | 58.10 / 36.00 / 61.33 |
| blur_sep, kernels_indep | 0.08 / 0.04 / 0.07 | 0.30 / 0.09 / 0.26 | 0.92 / 0.35 / 0.88 | 3.50 / 1.56 / 3.88 | 7.42 / 3.95 / 7.71 | 61.09 / 36.86 / 62.96 |
| blur_sep, kernels | 0.09 / 53.25 / 0.10 | - | - | - | - | - |
| blur_sep, copy | 0.94 | 2.64 | 9.71 | 38.98 | 81.59 | 643.93 |
| sobel, parallel | 0.08 / 0.02 / 0.07 | 0.30 / 0.05 / 0.26 | 1.00 / 0.19 / 0.99 | 3.79 / 0.94 / 4.42 | 7.16 / 2.25 / 7.58 | 57.61 / 20.22 / 63.85 |
| sobel, kernels_indep | 0.08 / 0.02 / 0.07 | 0.31 / 0.05 / 0.27 | 0.91 / 0.18 / 0.87 | 3.50 / 0.90 / 4.08 | 7.37 / 2.34 / 7.74 | 58.76 / 20.04 / 61.48 |
| sobel, kernels | 0.09 / 42.51 / 0.10 | - | - | - | - | - |
| sobel, copy | 0.18 | 0.64 | 1.99 | 9.12 | 16.56 | 140.71 |
| pipeline, parallel | 0.23 / 0.07 / 0.07 | 0.77 / 0.17 / 0.28 | 2.66 / 0.71 / 0.99 | 10.91 / 2.77 / 3.87 | 21.54 / 7.62 / 7.66 | 172.98 / 33.25 / 60.36 |
| pipeline, kernels_indep | 0.23 / 0.08 / 0.07 | 0.72 / 0.17 / 0.26 | 2.70 / 0.71 / 1.07 | 10.96 / 2.62 / 3.86 | 21.62 / 8.21 / 7.66 | 174.33 / 31.82 / 61.05 |
| pipeline, kernels | 0.25 / 111.91 / 0.12 | - | - | - | - | - |
| pipeline, copy | 1.39 | 4.31 | 16.84 | 63.10 | 133.41 | 1006.16 |
| fused, parallel | 0.23 / 0.36 / 0.07 | 0.70 / 1.39 / 0.26 | 2.68 / 7.58 / 1.10 | 10.93 / 24.36 / 3.89 | 21.97 / 50.85 / 7.81 | 174.34 / 534.83 / 64.78 |
| fused, kernels_indep | 0.26 / 0.37 / 0.09 | 0.73 / 1.39 / 0.26 | 2.90 / 7.22 / 1.17 | 11.04 / 24.53 / 3.88 | 22.05 / 50.73 / 7.82 | 177.25 / 551.29 / 62.55 |
| fused, kernels | 0.25 / 4226.91 / 0.14 | - | - | - | - | - |
| fused, copy | 0.70 | 2.46 | 9.60 | 39.50 | 80.40 | 779.12 |
