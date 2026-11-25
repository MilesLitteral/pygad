# Optional DAG execution for MilesLitteral/pygad

This patch adds **`dag.py`**, a minimal dependency-aware DAG with per-run memoization, and **`dag_run.py`**, a standalone image-processing + PyGAD runner that uses it. The existing `main.py`, `dct.py`, `dwt.py` and remote Supabase integration are left unchanged.

## Install

From the repository root, add the patch files and install:

```bash
python -m pip install numpy pillow pygad pyyaml
# Optional transform backends:
python -m pip install scipy pywavelets
```

## Run

```bash
python dag_run.py --target target.jpg --options GA_Options.yaml --output-dir dag_output --transform fft
python -m unittest discover -s tests -v
```

Use `--transform dct` (needs SciPy) or `--transform dwt` (needs PyWavelets) to select the alternative transforms. The runner writes per-iteration PNGs and a `report.json` containing best solutions, scalar predictions, and per-node execution/cache statistics.

## What is actually optimized?

The repo's original `fitness_func` compares a six-gene weighted sum against `desired_output=44`. This patch preserves that optimization objective. **It does not claim the GA is learning to reconstruct the target image.** It takes the GA's scalar predictions and renders a visual representation of each prediction using a reusable transform of the target image.

The original script loads the image and calculates FFT during every outer loop iteration. In this optional DAG runner, `image -> spectrum -> log -> normalized` executes once per run; rendering recomputes for each candidate prediction. This reduces repeated preprocessing, but the graph executor has its own overhead and should be benchmarked for your actual workload.

## Cache semantics

- Graphs reject undefined dependencies, duplicate nodes, and cycles. Each graph is evaluated in dependency order.
- Static nodes cache their computed value once per `DAG` instance. Shared ancestors are reused.
- Dynamic values can be provided using `evaluate(name, inputs={"node": value})`. All descendants of supplied inputs bypass the persistent cache, avoiding stale outputs.
- Node functions should be **pure** relative to their dependencies; mutable global state and source-file changes require `clear_cache()` or rebuilding the graph.
- Caching is in memory, not persistent content-addressed storage. The project's Merkle experiment is not currently a cache-key implementation.
- Large image arrays remain resident while the graph exists; this trades memory for computation.

## Next development step

Add a fitness-function DAG that evaluates image reconstruction **against** the target using defined metrics (e.g. PSNR or SSIM), then benchmark it against the current pipeline. This is separate from the weighted-sum demonstration and should only be done after selecting the intended objective.
