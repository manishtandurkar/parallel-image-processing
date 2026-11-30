# Hardware Performance Counters — `wsl-x86` (Ryzen 5 7520U)

Measured in WSL2 using `/usr/lib/linux-tools-6.8.0-151/perf stat -e cycles,instructions,cache-references,cache-misses,branches,branch-misses` on `4096x4096` (`--reps 5`, plus 2 untimed warm-ups and synthetic image generation). Raw outputs live in [`report/counters/wsl-x86/`](../counters/wsl-x86/).

| Backend | Op / Variant | Median (ms) | Cycles | Instructions | IPC | Cache Refs | Cache Misses | Cache Miss % | Branches | Branch Misses | Branch Miss % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `seq` | `blur2d / naive` | 822.16 | 11,092,765,305 | 20,601,445,185 | 1.86 | 33,618,188 | 2,203,019 | 6.55% | 488,951,737 | 175,230 | 0.04% |
| `seq` | `blur2d / tiled` | 822.11 | 11,082,541,873 | 24,748,960,212 | 2.23 | 41,289,280 | 8,411,664 | 20.37% | 2,386,580,073 | 2,050,347 | 0.09% |
| `seq` | `blur_sep / naive` | 206.93 | 3,700,148,626 | 8,374,897,322 | 2.26 | 82,594,714 | 1,088,574 | 1.32% | 731,426,063 | 194,003 | 0.03% |
| `seq` | `sobel / naive` | 276.36 | 4,640,639,734 | 8,151,995,902 | 1.76 | 20,627,617 | 900,743 | 4.37% | 841,242,213 | 197,061 | 0.02% |
| `simd` | `blur2d / avx2` | 136.24 | 2,958,447,906 | 4,641,658,236 | 1.57 | 22,892,382 | 686,380 | 3.00% | 181,926,353 | 132,604 | 0.07% |
| `simd` | `blur_sep / avx2` | 40.28 | 1,824,576,408 | 2,676,880,541 | 1.47 | 77,789,811 | 961,525 | 1.24% | 153,111,157 | 154,914 | 0.10% |
| `simd` | `sobel / avx2` | 26.76 | 1,693,399,574 | 2,353,861,342 | 1.39 | 17,153,896 | 517,483 | 3.02% | 145,942,734 | 123,462 | 0.08% |
| `omp` | `blur2d / static` (8t) | 205.24 | 19,251,542,459 | 20,670,715,265 | 1.07 | 68,464,963 | 2,161,527 | 3.16% | 508,478,193 | 266,707 | 0.05% |
| `omp` | `blur_sep / static` (8t) | 49.91 | 6,096,662,256 | 8,418,697,577 | 1.38 | 98,019,378 | 1,231,582 | 1.26% | 743,423,199 | 224,760 | 0.03% |
| `omp` | `sobel / static` (8t) | 76.88 | 7,073,052,523 | 8,212,106,216 | 1.16 | 21,884,256 | 1,122,064 | 5.13% | 858,147,764 | 3,070,547 | 0.36% |

## Takeaways
- **Why `seq blur2d/tiled` does not beat `naive` at 4096²:** A 5-row sliding window of 4096 bytes (~20 KiB) already fits in L1/L2 cache, so `naive` achieves a 6.55% cache-miss rate. Tiling adds 4.9× more branches (`2.39B` vs `489M`) for boundary clamping and increases cache misses to 20.37% (`8.41M` vs `2.20M`), leaving wall time unchanged (`822.1 ms`).
- **AVX2 efficiency:** `pagp_simd` reduces executed instructions by 4.4× on `blur2d`, 3.1× on `blur_sep`, and 3.5× on `sobel` compared to `seq`, while keeping cache-miss rates at 1.24–3.02%.
- **OpenMP SMT scaling:** `pagp_omp` (`static`, 8 threads) executes essentially the same total instructions as `seq`, with lower per-thread IPC (`1.07–1.38` vs `1.76–2.26`) due to 2-way SMT sharing across 4 physical cores and shared memory bandwidth.
