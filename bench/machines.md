# Benchmark machines

Raw times are only comparable within one machine. Speedups are always vs `seq` on the same machine.

## mac-m5 (Person A)

| Item | Value |
|---|---|
| CPU | Apple M5, arm64, 10 cores (4 performance + 6 efficiency) |
| RAM | 16 GB |
| OS | macOS 27.2 (build 26B123) |
| Compiler | Homebrew clang 23.1.5 (`/opt/homebrew/opt/llvm`; 23.1.3 before 2026-11-09), OpenMP via LLVM's bundled libomp |
| MPI | Open MPI 5.0.11 (Homebrew) |
| CMake | 4.4.4 |
| Python | 3.13 (project `.venv`: numpy, pandas, matplotlib, pillow) |
| Flags | `-O3 -ffp-contract=off` for all targets; `-mcpu=native` only on simd/autovec |
| Notes | Run plugged in, other heavy apps closed. Heterogeneous cores: `schedule(static)` is expected to be imbalanced. |

## wsl-x86 (Person B)

| Item | Value |
|---|---|
| CPU | AMD Ryzen 5 7520U with Radeon Graphics, 4 physical cores / 8 logical CPUs |
| RAM | 16 GB installed (15.2 GB usable per Windows system information) |
| OS | Ubuntu 24.04.5 LTS on WSL2; Windows 11 Home 26H2 (Build 26300.10075; registry `ProductName` reports `Windows 10 Home`) |
| WSL2 kernel | `6.18.58.1-microsoft-standard-WSL2` |
| Compiler | GCC / G++ 13.3.0 |
| CMake | 3.28.3 |
| MPI | Open MPI 4.1.6 |
| AC power | Online (plugged in, 27% charging) |
| Flags | `-O3 -ffp-contract=off` for all targets; `-march=native` only on simd/autovec |

## colab-t4

| Item | Value |
|---|---|
| GPU | Tesla T4, 15360 MiB, compute capability 7.5 (`nvidia-smi`, 2026-11-09) |
| Driver | 580.82.07 |
| CUDA | nvcc 13.0 (V13.0.88), built for `sm_75` with `--fmad=false` |
| Host compiler | g++ 13.3.0 (Ubuntu 24.04), CMake 3.31.10 |
| nvc++ | NVIDIA HPC SDK 26.11 (`nvhpc-26-11` from NVIDIA's apt repo, installed per session, 2026-11-21), `-acc=gpu -gpu=cc75,nofma -Mnofma -Kieee`; also `-acc=multicore` (tested only) |
| Notes | Free tier via the Colab CLI. Host buffers are pageable (`std::vector`), so h2d/d2h are not pinned-memory rates. CPU numbers from this VM are never used. |
