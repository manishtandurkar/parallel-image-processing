# bench/run_mpi.sh wsl-x86 compare scaling weak  (REPS=10 RANKS='1 2 4 6 8')
build-wsl/pagp_seq --gen 1024x1024 --op gray --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 1024x1024 --op gray --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
build-wsl/pagp_seq --gen 1024x1024 --op blur2d --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 1024x1024 --op blur2d --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 1024x1024 --op blur2d --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
build-wsl/pagp_seq --gen 1024x1024 --op blur_sep --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 1024x1024 --op blur_sep --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 1024x1024 --op blur_sep --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
build-wsl/pagp_seq --gen 1024x1024 --op sobel --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 1024x1024 --op sobel --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 1024x1024 --op sobel --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
build-wsl/pagp_seq --gen 1024x1024 --op pipeline --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 1024x1024 --op pipeline --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 1024x1024 --op pipeline --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
build-wsl/pagp_seq --gen 1024x1024 --op fused --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 1024x1024 --op fused --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 1024x1024 --op fused --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
build-wsl/pagp_seq --gen 2048x2048 --op gray --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 2048x2048 --op gray --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
build-wsl/pagp_seq --gen 2048x2048 --op blur2d --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 2048x2048 --op blur2d --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 2048x2048 --op blur2d --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
build-wsl/pagp_seq --gen 2048x2048 --op blur_sep --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 2048x2048 --op blur_sep --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 2048x2048 --op blur_sep --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
build-wsl/pagp_seq --gen 2048x2048 --op sobel --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 2048x2048 --op sobel --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 2048x2048 --op sobel --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
build-wsl/pagp_seq --gen 2048x2048 --op pipeline --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 2048x2048 --op pipeline --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 2048x2048 --op pipeline --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
build-wsl/pagp_seq --gen 2048x2048 --op fused --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 2048x2048 --op fused --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 2048x2048 --op fused --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
build-wsl/pagp_seq --gen 4096x4096 --op gray --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 4096x4096 --op gray --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
build-wsl/pagp_seq --gen 4096x4096 --op blur2d --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 4096x4096 --op blur2d --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 4096x4096 --op blur2d --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
build-wsl/pagp_seq --gen 4096x4096 --op blur_sep --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 4096x4096 --op blur_sep --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 4096x4096 --op blur_sep --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
build-wsl/pagp_seq --gen 4096x4096 --op sobel --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 4096x4096 --op sobel --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 4096x4096 --op sobel --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
build-wsl/pagp_seq --gen 4096x4096 --op pipeline --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 4096x4096 --op pipeline --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 4096x4096 --op pipeline --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
build-wsl/pagp_seq --gen 4096x4096 --op fused --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 4096x4096 --op fused --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 4096x4096 --op fused --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
build-wsl/pagp_seq --gen 7680x4320 --op gray --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 7680x4320 --op gray --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
build-wsl/pagp_seq --gen 7680x4320 --op blur2d --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 7680x4320 --op blur2d --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 7680x4320 --op blur2d --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
build-wsl/pagp_seq --gen 7680x4320 --op blur_sep --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 7680x4320 --op blur_sep --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 7680x4320 --op blur_sep --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
build-wsl/pagp_seq --gen 7680x4320 --op sobel --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 7680x4320 --op sobel --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 7680x4320 --op sobel --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
build-wsl/pagp_seq --gen 7680x4320 --op pipeline --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 7680x4320 --op pipeline --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 7680x4320 --op pipeline --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
build-wsl/pagp_seq --gen 7680x4320 --op fused --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 7680x4320 --op fused --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 7680x4320 --op fused --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
build-wsl/pagp_seq --gen 7680x4320 --op gray --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 1 build-wsl/pagp_mpi --gen 7680x4320 --op gray --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 2 build-wsl/pagp_mpi --gen 7680x4320 --op gray --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 4 build-wsl/pagp_mpi --gen 7680x4320 --op gray --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 6 build-wsl/pagp_mpi --gen 7680x4320 --op gray --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 7680x4320 --op gray --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
build-wsl/pagp_seq --gen 7680x4320 --op blur2d --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 1 build-wsl/pagp_mpi --gen 7680x4320 --op blur2d --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 2 build-wsl/pagp_mpi --gen 7680x4320 --op blur2d --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 4 build-wsl/pagp_mpi --gen 7680x4320 --op blur2d --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 6 build-wsl/pagp_mpi --gen 7680x4320 --op blur2d --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 7680x4320 --op blur2d --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 1 build-wsl/pagp_mpi --gen 7680x4320 --op blur2d --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 2 build-wsl/pagp_mpi --gen 7680x4320 --op blur2d --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 4 build-wsl/pagp_mpi --gen 7680x4320 --op blur2d --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 6 build-wsl/pagp_mpi --gen 7680x4320 --op blur2d --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 7680x4320 --op blur2d --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
build-wsl/pagp_seq --gen 7680x4320 --op blur_sep --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 1 build-wsl/pagp_mpi --gen 7680x4320 --op blur_sep --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 2 build-wsl/pagp_mpi --gen 7680x4320 --op blur_sep --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 4 build-wsl/pagp_mpi --gen 7680x4320 --op blur_sep --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 6 build-wsl/pagp_mpi --gen 7680x4320 --op blur_sep --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 7680x4320 --op blur_sep --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 1 build-wsl/pagp_mpi --gen 7680x4320 --op blur_sep --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 2 build-wsl/pagp_mpi --gen 7680x4320 --op blur_sep --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 4 build-wsl/pagp_mpi --gen 7680x4320 --op blur_sep --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 6 build-wsl/pagp_mpi --gen 7680x4320 --op blur_sep --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 7680x4320 --op blur_sep --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
build-wsl/pagp_seq --gen 7680x4320 --op sobel --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 1 build-wsl/pagp_mpi --gen 7680x4320 --op sobel --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 2 build-wsl/pagp_mpi --gen 7680x4320 --op sobel --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 4 build-wsl/pagp_mpi --gen 7680x4320 --op sobel --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 6 build-wsl/pagp_mpi --gen 7680x4320 --op sobel --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 7680x4320 --op sobel --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 1 build-wsl/pagp_mpi --gen 7680x4320 --op sobel --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 2 build-wsl/pagp_mpi --gen 7680x4320 --op sobel --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 4 build-wsl/pagp_mpi --gen 7680x4320 --op sobel --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 6 build-wsl/pagp_mpi --gen 7680x4320 --op sobel --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 7680x4320 --op sobel --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
build-wsl/pagp_seq --gen 7680x4320 --op pipeline --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 1 build-wsl/pagp_mpi --gen 7680x4320 --op pipeline --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 2 build-wsl/pagp_mpi --gen 7680x4320 --op pipeline --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 4 build-wsl/pagp_mpi --gen 7680x4320 --op pipeline --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 6 build-wsl/pagp_mpi --gen 7680x4320 --op pipeline --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 7680x4320 --op pipeline --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 1 build-wsl/pagp_mpi --gen 7680x4320 --op pipeline --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 2 build-wsl/pagp_mpi --gen 7680x4320 --op pipeline --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 4 build-wsl/pagp_mpi --gen 7680x4320 --op pipeline --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 6 build-wsl/pagp_mpi --gen 7680x4320 --op pipeline --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 7680x4320 --op pipeline --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
build-wsl/pagp_seq --gen 7680x4320 --op fused --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 1 build-wsl/pagp_mpi --gen 7680x4320 --op fused --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 2 build-wsl/pagp_mpi --gen 7680x4320 --op fused --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 4 build-wsl/pagp_mpi --gen 7680x4320 --op fused --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 6 build-wsl/pagp_mpi --gen 7680x4320 --op fused --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 7680x4320 --op fused --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 1 build-wsl/pagp_mpi --gen 7680x4320 --op fused --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 2 build-wsl/pagp_mpi --gen 7680x4320 --op fused --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 4 build-wsl/pagp_mpi --gen 7680x4320 --op fused --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 6 build-wsl/pagp_mpi --gen 7680x4320 --op fused --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 7680x4320 --op fused --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
build-wsl/pagp_seq --gen 4096x1024 --op pipeline --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 1 build-wsl/pagp_mpi --gen 4096x1024 --op pipeline --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 1 build-wsl/pagp_mpi --gen 4096x1024 --op pipeline --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
build-wsl/pagp_seq --gen 4096x2048 --op pipeline --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 2 build-wsl/pagp_mpi --gen 4096x2048 --op pipeline --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 2 build-wsl/pagp_mpi --gen 4096x2048 --op pipeline --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
build-wsl/pagp_seq --gen 4096x4096 --op pipeline --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 4 build-wsl/pagp_mpi --gen 4096x4096 --op pipeline --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 4 build-wsl/pagp_mpi --gen 4096x4096 --op pipeline --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
build-wsl/pagp_seq --gen 4096x6144 --op pipeline --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 6 build-wsl/pagp_mpi --gen 4096x6144 --op pipeline --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 6 build-wsl/pagp_mpi --gen 4096x6144 --op pipeline --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
build-wsl/pagp_seq --gen 4096x8192 --op pipeline --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 4096x8192 --op pipeline --variant blocking --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
mpirun -np 8 build-wsl/pagp_mpi --gen 4096x8192 --op pipeline --variant overlap --reps 10 --validate --csv bench/results/wsl-x86_mpi_20261130-141807.csv --machine wsl-x86
