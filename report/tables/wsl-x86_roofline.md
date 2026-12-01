Roofline at 7680x4320. Ceilings measured with bench/ceilings.cpp: 1 thread 10 GB/s, 15 GFLOP/s; 8 threads 10 GB/s, 63 GFLOP/s.
Attainable = min(peak, AI x bandwidth) for the backend's thread count; % = attained / attainable. Ridge point (peak / bandwidth): 1.4 ops/byte at 1 thread, 6.5 at 8. Sobel ops are mostly integer (int16 lanes in AVX2) measured against a float peak, so simd can exceed 100%.

| op | ops/px | bytes/px | AI | bound at 1 / 8 threads | seq | simd | omp 8t | omp effective GB/s |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| gray | 6 | 4 | 1.5 | compute / memory | 0.8 G (5%) | 2.0 G (13%) | 3.1 G (22%) | 2 |
| blur2d | 51 | 2 | 25.5 | compute / compute | 1.1 G (7%) | 6.3 G (42%) | 4.1 G (6%) | 0 |
| blur_sep | 21 | 10 | 2.1 | compute / memory | 1.9 G (12%) | 8.9 G (59%) | 7.2 G (35%) | 3 |
| sobel | 19 | 2 | 9.5 | compute / compute | 1.1 G (7%) | 11.7 G (77%) | 4.9 G (8%) | 1 |
| pipeline | 46 | 16 | 2.9 | compute / memory | 1.4 G (9%) | 6.5 G (43%) | 5.4 G (19%) | 2 |
| fused | 46 | 4 | 11.5 | compute / compute | 1.4 G (9%) | 6.5 G (43%) | 5.9 G (9%) | 1 |
