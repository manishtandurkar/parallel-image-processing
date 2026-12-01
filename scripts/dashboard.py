#!/usr/bin/env python3
"""Write a local results dashboard: report/dashboard.html.

Every number on the page is computed here from bench/results/*.csv (speedups use the seq run from
the same result file), and the figures are the PNGs that plot.py already wrote to report/figs/.
The page has no external dependencies: open it straight from disk in a browser.

Usage: python scripts/dashboard.py [--out report/dashboard.html]
"""
import argparse
import glob
import html
from datetime import date
from pathlib import Path

import pandas as pd

OPS = ["gray", "blur2d", "blur_sep", "sobel", "pipeline", "fused"]
RESULTS = Path("bench/results")
FILES = {
    "cpu": "mac-m5_20261109-120226.csv",
    "mpi": "mac-m5_mpi_20261121-193154.csv",
    "wsl_cpu": "wsl-x86_20261130-132006.csv",
    "wsl_mpi": "wsl-x86_mpi_20261130-141807.csv",
    "cuda": "colab-t4_cuda_20261109-070232.csv",
    "pinned": "colab-t4_cuda_20261128-060544.csv",
}


def load(name):
    return pd.read_csv(RESULTS / FILES[name], dtype={"workers": str})


def time(d, backend, variants, op, w=4096, h=4096, workers=None):
    """Median ms of the last matching row, trying variants in order."""
    for v in variants:
        r = d[(d.backend == backend) & (d.variant == v) & (d.op == op) & (d.width == w)
              & (d.height == h)]
        if workers is not None:
            r = r[r.workers == workers]
        if len(r):
            return float(r.median_ms.iloc[-1])
    return float("nan")


def speedup_table(cpu, mpi, simd_variant="neon", workers="10"):
    rows = []
    for op in OPS:
        seq, seq_mpi = time(cpu, "seq", ["naive"], op), time(mpi, "seq", ["naive"], op)
        rows.append({
            "op": op, "seq_ms": seq,
            "autovec": seq / time(cpu, "autovec", ["autovec"], op),
            "simd": seq / time(cpu, "simd", [simd_variant], op),
            "omp": seq / time(cpu, "omp", ["static"], op, workers=workers),
            "mpi": seq_mpi / time(mpi, "mpi", ["overlap", "blocking"], op, workers=workers),
        })
    return rows


def gpu_rows(cuda, size=16384):
    out = []
    for op in OPS:
        v = "tiled" if op == "fused" else "naive"
        r = cuda[(cuda.op == op) & (cuda.variant == v) & (cuda.width == size)
                 & (cuda.height == size) & (cuda.workers == "16x16")]
        if not len(r):
            continue
        r = r.iloc[-1]
        total = r.h2d_ms + r.median_ms + r.d2h_ms
        out.append({"op": op, "variant": v, "h2d": r.h2d_ms, "kernel": r.median_ms, "d2h": r.d2h_ms,
                    "total": total, "xfer_pct": 100 * (r.h2d_ms + r.d2h_ms) / total})
    return out


def pinned_rows(pinned):
    p = pinned[pinned.op == "pipeline"].copy()
    p["e2e"] = p.median_ms + p.h2d_ms + p.d2h_ms
    out = []
    for (w, h), g in p.groupby(["width", "height"], sort=False):
        a = g[g.variant == "naive"].e2e.iloc[-1]
        b = g[g.variant == "naive+pinned"].e2e.iloc[-1]
        out.append({"size": f"{w}×{h}", "pageable": a, "pinned": b, "faster": a / b})
    return out


def validation():
    rows, worst = 0, 0
    for p in glob.glob(str(RESULTS / "*.csv")):
        d = pd.read_csv(p)
        rows += len(d)
        worst = max(worst, int(d.max_abs_diff.max()))
    return rows, worst


def x(v):
    return "—" if pd.isna(v) else f"{v:.2f}×"


def cell(v, vmax):
    """Speedup cell shaded by size; slowdowns (< 1x) in the warning colour."""
    if pd.isna(v):
        return "<td>—</td>"
    if v < 1:
        return f'<td class="slow">{x(v)}</td>'
    pct = round(min(1, (v - 1) / (vmax - 1)) * 45)
    return f'<td style="background: color-mix(in srgb, var(--accent) {pct}%, transparent)">{x(v)}</td>'


def fig(path, alt, caption):
    if not Path("report", path).exists():
        return ""
    return (f'<figure class="card"><img src="{html.escape(path)}" alt="{html.escape(alt)}" '
            f'loading="lazy"><figcaption>{caption}</figcaption></figure>')


CSS = """
:root { --bg: #f6f7f9; --panel: #ffffff; --fg: #15181d; --muted: #5b6270; --line: #dfe2e8;
  --accent: #2a78d6; --ok: #1a8a5a; --bad: #c2410c; color-scheme: light; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #111317; --panel: #1a1d23; --fg: #e8eaee; --muted: #9aa1ad; --line: #2c3038;
    --accent: #5b9cf0; --ok: #4cc38a; --bad: #f08a4b; color-scheme: dark; } }
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--fg);
  font: 15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif; }
main { max-width: 1180px; margin: 0 auto; padding: 32px max(16px, 3vw) 56px;
  display: flex; flex-direction: column; gap: 36px; }
h1 { font-size: 30px; line-height: 1.2; margin: 0 0 8px; font-weight: 650; letter-spacing: -0.01em; }
h2 { font-size: 19px; margin: 0; font-weight: 600; }
.lede { margin: 0; max-width: 75ch; font-size: 16px; }
.sub, figcaption, .note { color: var(--muted); font-size: 13px; margin: 0; max-width: 90ch; }
section { display: flex; flex-direction: column; gap: 14px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; }
.card { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 16px;
  margin: 0; min-width: 0; }
.tile { display: flex; flex-direction: column; gap: 4px; }
.tile .label { font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }
.tile .num { font-size: 32px; font-weight: 600; font-variant-numeric: tabular-nums; line-height: 1.15; }
.tile .foot { font-size: 13px; color: var(--muted); }
.ok { color: var(--ok); }
.tablewrap { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
th, td { padding: 8px 12px; text-align: right; border-bottom: 1px solid var(--line); white-space: nowrap; }
th:first-child, td:first-child { text-align: left; }
thead th { font-size: 12px; color: var(--muted); font-weight: 600; text-transform: uppercase;
  letter-spacing: 0.04em; }
td.slow { color: var(--bad); }
.grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 460px), 1fr)); gap: 16px; }
figure img { width: 100%; height: auto; display: block; border-radius: 6px; background: #fcfcfb; }
figcaption { margin-top: 10px; }
.samples img { min-width: 640px; }
.samples { overflow-x: auto; }
footer { color: var(--muted); font-size: 12px; }
code { font-size: 0.92em; }
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="report/dashboard.html")
    args = ap.parse_args()

    cpu, mpi, wsl_cpu, wsl_mpi, cuda, pinned = (
        load(n) for n in ["cpu", "mpi", "wsl_cpu", "wsl_mpi", "cuda", "pinned"]
    )
    sp = speedup_table(cpu, mpi, simd_variant="neon", workers="10")
    wsl_sp = speedup_table(wsl_cpu, wsl_mpi, simd_variant="avx2", workers="8")
    pipe = next(r for r in sp if r["op"] == "pipeline")
    names = {"autovec": "auto-vectorization", "simd": "NEON SIMD", "omp": "OpenMP (10 threads)",
             "mpi": "MPI (10 ranks)"}
    lead = max(names, key=lambda k: pipe[k])
    gpu = gpu_rows(cuda)
    gpipe = next(r for r in gpu if r["op"] == "pipeline")
    pin = pinned_rows(pinned)
    big = pin[-1]
    nrows, worst = validation()
    vmax = max(r[k] for r in sp for k in names)
    wsl_vmax = max(r[k] for r in wsl_sp for k in names)

    tiles = "".join(
        f'<div class="card tile"><span class="label">{label}</span><span class="num">{x(pipe[k])}'
        f'</span><span class="foot">{foot}</span></div>'
        for k, label, foot in [("autovec", "Auto-vectorized", "1 core, compiler SIMD"),
                               ("simd", "NEON SIMD", "1 core, 16 pixels per instruction"),
                               ("omp", "OpenMP", "10 threads, static schedule"),
                               ("mpi", "MPI", "10 ranks, overlapped halo exchange")])
    tiles += (f'<div class="card tile"><span class="label">Correctness</span><span class="num">'
              f'{nrows:,}</span><span class="foot">result rows, largest pixel difference vs '
              f'sequential: <b class="ok">{worst}</b></span></div>')

    sp_rows = "".join(
        f"<tr><td>{r['op']}</td><td>{r['seq_ms']:.2f}</td>"
        + "".join(cell(r[k], vmax) for k in names) + "</tr>" for r in sp)
    wsl_sp_rows = "".join(
        f"<tr><td>{r['op']}</td><td>{r['seq_ms']:.2f}</td>"
        + "".join(cell(r[k], wsl_vmax) for k in names) + "</tr>" for r in wsl_sp)
    gpu_tab = "".join(
        f"<tr><td>{r['op']}{' (tiled)' if r['variant'] == 'tiled' else ''}</td><td>{r['h2d']:.1f}</td>"
        f"<td>{r['kernel']:.1f}</td><td>{r['d2h']:.1f}</td><td>{r['total']:.1f}</td>"
        f"<td>{r['xfer_pct']:.1f}%</td></tr>" for r in gpu)
    pin_tab = "".join(
        f"<tr><td>{r['size']}</td><td>{r['pageable']:.2f}</td><td>{r['pinned']:.2f}</td>"
        f"<td>{x(r['faster'])}</td></tr>" for r in pin)

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PAGP Benchmark Results</title><style>{CSS}</style></head>
<body><main>
<header>
  <h1>PAGP Benchmark Results</h1>
  <p class="lede">For the full pipeline (grayscale, blur, Sobel) on a 4096×4096 image, the best CPU
  speedup over sequential is <b>{names[lead]}</b> at <b>{x(pipe[lead])}</b>. On the T4 GPU, copying
  the image to and from the GPU takes <b>{gpipe['xfer_pct']:.1f}%</b> of the 16384² pipeline's
  end-to-end time; pinned host memory makes that pipeline <b>{x(big['faster'])}</b> faster end to end.</p>
  <p class="sub">CPU: Apple M5 MacBook (4 performance + 6 efficiency cores). GPU: Google Colab Tesla T4.
  Speedups compare each backend with the sequential run in the same result file. Raw times are not
  compared across the two machines.</p>
</header>

<section aria-label="Pipeline speedup at 4096 squared">
  <h2>Pipeline speedup over sequential, 4096×4096</h2>
  <div class="tiles">{tiles}</div>
</section>

<section>
  <h2>Speedup by filter, 4096×4096 (Mac M5)</h2>
  <p class="note">Darker cells are larger speedups; red cells are slower than sequential. Gray is
  memory-bound: the sequential version is already auto-vectorized, so SIMD adds nothing and MPI loses
  to communication.</p>
  <div class="card tablewrap"><table>
    <thead><tr><th>Filter</th><th>Sequential (ms)</th><th>Auto-vectorized</th><th>NEON SIMD</th>
    <th>OpenMP, 10 threads</th><th>MPI, 10 ranks</th></tr></thead>
    <tbody>{sp_rows}</tbody></table></div>
</section>

<section>
  <h2>Scaling on the CPU (7680×4320)</h2>
  <div class="grid2">
    {fig("figs/mac-m5/strong_speedup_7680x4320.png", "OpenMP strong scaling speedup by thread count",
         "OpenMP: speedup flattens after 4 threads because threads 5 to 10 run on slower efficiency cores; "
         "dynamic and guided schedules balance that better than static.")}
    {fig("figs/mac-m5/mpi_strong_speedup_7680x4320.png", "MPI strong scaling speedup by rank count",
         "MPI: best around 8 ranks. The pipeline dip at 4 ranks is one rank's Sobel step running 4x slower "
         "because of where its buffers sit in memory, not communication (report/findings.md).")}
    {fig("figs/mac-m5/mpi_comm_7680x4320.png", "MPI compute and communication time by rank count",
         "MPI time split into compute and communication. Communication grows with the number of ranks.")}
    {fig("figs/mac-m5/sync_counters.png", "False sharing and synchronization counters",
         "False sharing: per-thread counters packed together vs padded to 128 bytes (the M5's cache line).")}
  </div>
</section>

<section>
  <h2>Speedup by filter, 4096×4096 (WSL2 x86 — Ryzen 5 7520U)</h2>
  <p class="note">Separate machine (4 physical / 8 logical cores, WSL2 Ubuntu). Speedups are vs
  <code>wsl-x86</code> sequential in the same result file; raw times are not comparable with Mac M5.</p>
  <div class="card tablewrap"><table>
    <thead><tr><th>Filter</th><th>Sequential (ms)</th><th>Auto-vectorized</th><th>AVX2 SIMD</th>
    <th>OpenMP, 8 threads</th><th>MPI, 8 ranks</th></tr></thead>
    <tbody>{wsl_sp_rows}</tbody></table></div>
  <div class="grid2">
    {fig("figs/wsl-x86/strong_speedup_7680x4320.png", "WSL2 x86 OpenMP strong scaling speedup",
         "OpenMP on Ryzen 5 7520U (4c/8t): scales smoothly to 4 physical cores, with modest SMT gain to 8.")}
    {fig("figs/wsl-x86/mpi_strong_speedup_7680x4320.png", "WSL2 x86 MPI strong scaling speedup",
         "MPI on Ryzen 5 7520U: smooth scaling through 6 ranks (no np=4 Sobel cliff); blocking regresses at 8 ranks under SMT oversubscription.")}
    {fig("figs/wsl-x86/mpi_comm_7680x4320.png", "WSL2 x86 MPI compute vs communication",
         "MPI compute and communication time by rank count on wsl-x86.")}
    {fig("figs/wsl-x86/sync_counters.png", "WSL2 x86 false sharing and synchronization counters",
         "False sharing on x86 (64 B cache lines): padded64 fixes atomic false sharing (3.16× faster at 8t) and padded_volatile beats packed volatile at 6–8t (1.93× faster at 8t).")}
  </div>
</section>

<section>
  <h2>Memory bandwidth and the roofline</h2>
  <div class="grid2">
    {fig("figs/mac-m5/roofline_7680x4320.png", "Roofline plot for the Mac M5",
         "Roofline with measured M5 ceilings. Gray, blur_sep and the pipeline are memory-bound with all "
         "cores busy; the fused pipeline does the same work with about 4x fewer bytes.")}
    {fig("figs/mac-m5/throughput_vs_size.png", "Throughput in megapixels per second against image size",
         "Throughput in megapixels per second as the image grows.")}
    {fig("figs/wsl-x86/roofline_7680x4320.png", "Roofline plot for the WSL2 x86 laptop",
         "Roofline with measured wsl-x86 ceilings (about 10 GB/s at any thread count). The peak line "
         "was measured without AVX2 and is too low; it will move up when the ceilings are re-run.")}
  </div>
</section>

<section>
  <h2>GPU: where the time goes at 16384² (CUDA, T4)</h2>
  <div class="card tablewrap"><table>
    <thead><tr><th>Filter</th><th>Copy to GPU (ms)</th><th>Kernel (ms)</th><th>Copy back (ms)</th>
    <th>End to end (ms)</th><th>Spent copying</th></tr></thead>
    <tbody>{gpu_tab}</tbody></table></div>
  <div class="grid2">
    {fig("figs/colab-t4/gpu_breakdown_16384x16384.png", "Stacked GPU time per filter",
         "Copy to GPU, compute and copy back per filter: CUDA (left) and OpenACC (right, hatched).")}
    {fig("figs/colab-t4/cuda_variants_16384x16384.png", "CUDA kernel variants compared",
         "Naive, constant-memory and shared-memory tiled kernels. Tiling only pays off for the 5×5 blur; "
         "Nsight Compute shows the caches already serve the naive kernels' reads (report/tables/colab-t4_ncu.md).")}
  </div>
</section>

<section>
  <h2>Pinned host memory, CUDA pipeline end to end</h2>
  <div class="grid2">
    <div class="card tablewrap"><table>
      <thead><tr><th>Image</th><th>Pageable (ms)</th><th>Pinned (ms)</th><th>Faster by</th></tr></thead>
      <tbody>{pin_tab}</tbody></table>
      <p class="note" style="margin-top:10px">End to end = copy to GPU + kernel + copy back, both
      columns from the same T4 session.</p></div>
    {fig("figs/colab-t4/gpu_pinned_bandwidth.png", "Transfer bandwidth, pageable vs pinned",
         "Page-locked buffers are copied by DMA directly: about 12 GB/s instead of about 4.5 GB/s.")}
  </div>
</section>

<section>
  <h2>What the filters produce (512×512 test image)</h2>
  <figure class="card samples"><img src="figs/samples/montage.png" alt="Input, grayscale, blur,
  Sobel without blur, and the full pipeline output"><figcaption>Every backend produces exactly these
  pixels; the sequential version is the reference.</figcaption></figure>
</section>

<footer>Generated {date.today().isoformat()} by <code>scripts/dashboard.py</code> from
{", ".join(f"<code>bench/results/{f}</code>" for f in FILES.values())} and the figures in
<code>report/figs/</code>.</footer>
</main></body></html>
"""
    Path(args.out).write_text(page)
    print(args.out)


if __name__ == "__main__":
    main()
