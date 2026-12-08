# PyGAD image-transform experiments

This project uses the [PyGAD library](https://github.com/ahmedfgad/GeneticAlgorithmPython) to explore genetic algorithms alongside image transforms and a small dependency graph. The local runner searches for six weights whose weighted sum approaches 44. It uses each run's best prediction to scale a visualization of the input image's transform. Image reconstruction is outside the current fitness objective.

## Quick start

Clone this repository and run these commands from its root in a Python 3 virtual environment. The local runner works without a Supabase account or credentials.

```bash
python -m pip install numpy pillow pygad pyyaml
python dag_run.py --target path/to/image.jpg --output-dir dag_output
```

Supply a JPEG, PNG, or another image Pillow can open. The default transform is FFT. Set `--transform dct` after installing SciPy or `--transform dwt` after installing PyWavelets.

```bash
python -m pip install scipy PyWavelets
python dag_run.py --target path/to/image.jpg --transform dct --output-dir dct_output
python dag_run.py --target path/to/image.jpg --transform dwt --output-dir dwt_output
```

## Settings and outputs

[GA_Options.yaml](GA_Options.yaml) controls the number of runs and generations, population size, parent selection, crossover, and mutation. Use `--options path/to/options.yaml` to load a different configuration and `--seed 7` to choose the initial seed. Each successive run increments the seed by one.

- `iteration_000.png`, `iteration_001.png`, and so on are grayscale visualizations of the normalized transform scaled by the magnitude of each best prediction.
- `report.json` records each run's best genes, fitness, scalar prediction, and output path. It also includes execution and cache statistics for the dependency graph.

The runner computes the grayscale image, transform, log magnitude, and normalization once per invocation. It then renders a new image for each prediction. See [DAG_README.md](DAG_README.md) for the cache rules.

## Repository layout

| File | Purpose |
| --- | --- |
| [dag_run.py](dag_run.py) | Local CLI for the PyGAD and image-transform pipeline |
| [dag.py](dag.py) | Dependency graph with validation and in-memory caching |
| [main.py](main.py) | Earlier prototype with FFT visualization, Merkle-tree experiments, and Supabase integration |
| [dct.py](dct.py) and [dwt.py](dwt.py) | Standalone bitmap compression experiments with their own encode and decode commands |

## Tests

From the repository root, with the quick-start dependencies installed:

```bash
python -m unittest discover -s tests -v
```
