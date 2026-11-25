"""Optional DAG pipeline for the existing project's PyGAD scalar example.

Run: python dag_run.py --target target.jpg --output-dir dag_output
The GA's objective is still the weighted-sum example; image output visualizes
its prediction. It is NOT an image-reconstruction fitness function.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from dag import DAG

FUNCTION_INPUTS = np.array([4, -2, 3.5, 5, -11, -4.7], dtype=float)
DESIRED_OUTPUT = 44.0


def build_image_dag(target_path, transform="fft"):
    """Build graph once, sharing the image's transform across GA iterations."""
    if transform not in ("fft", "dct", "dwt"):
        raise ValueError("transform must be fft, dct or dwt")
    graph = DAG()
    graph.add("image", lambda: np.asarray(Image.open(target_path).convert("L"), dtype=float))

    def transform_image(im):
        if transform == "fft":
            return np.abs(np.fft.fftshift(np.fft.fft2(im)))
        if transform == "dct":
            # SciPy is optional: only needed for the DCT mode.
            from scipy.fft import dctn
            return np.abs(dctn(im, norm="ortho"))
        import pywt  # Optional: only needed for the DWT mode.
        # One-level wavelet coefficients packed into an image-sized array.
        # periodization keeps output compact for both odd and even dimensions.
        coeffs = pywt.wavedec2(im, "haar", level=1, mode="periodization")
        packed, _ = pywt.coeffs_to_array(coeffs)
        return np.abs(packed)

    graph.add("spectrum", transform_image, ("image",))
    graph.add("log", lambda values: np.log1p(values), ("spectrum",))

    def normalize(values):
        finite = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        span = finite.max() - finite.min()
        return (finite - finite.min()) / span if span > 0 else np.zeros_like(finite)

    graph.add("normalized", normalize, ("log",))
    graph.add("prediction", lambda: 0.0, cache=False)
    graph.add("render", lambda image, prediction: np.clip(image * abs(prediction), 0, 1),
              ("normalized", "prediction"), cache=False)
    return graph


def run(target_path, output_dir, options_path="GA_Options.yaml", transform="fft", seed=0):
    import pygad
    import yaml

    target_path, output_dir = Path(target_path), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(options_path, encoding="utf-8") as f:
        settings = yaml.safe_load(f)

    graph = build_image_dag(target_path, transform)
    # Warm up to make the static image pipeline explicitly once-per-run.
    graph.evaluate("normalized")
    history = []

    def fitness_func(ga, solution, solution_idx):
        error = abs(float(np.dot(solution, FUNCTION_INPUTS)) - DESIRED_OUTPUT)
        return 1.0 / (error + 1e-12)

    for iteration in range(int(settings["NUM_ITERATIONS"])):
        ga = pygad.GA(
            num_generations=int(settings["NUM_GENERATIONS"]),
            num_parents_mating=int(settings["NUM_PARENTS_MATING"]),
            fitness_func=fitness_func,
            sol_per_pop=int(settings["SOL_PER_POP"]),
            num_genes=len(FUNCTION_INPUTS),
            init_range_low=float(settings["INIT_RANGE_LOW"]),
            init_range_high=float(settings["INIT_RANGE_HIGH"]),
            parent_selection_type=settings["PARENT_SELECTION_TYPE"],
            keep_parents=int(settings["KEEP_PARENTS"]),
            crossover_type=settings["CROSSOVER_TYPE"],
            mutation_type=settings["MUTATION_TYPE"],
            mutation_percent_genes=float(settings["MUTATION_PERCENT_GENES"]),
            random_seed=seed + iteration,
        )
        ga.run()
        solution, fitness, idx = ga.best_solution()
        prediction = float(np.dot(solution, FUNCTION_INPUTS))
        rendered = graph.evaluate("render", inputs={"prediction": prediction})
        output_file = output_dir / f"iteration_{iteration:03d}.png"
        Image.fromarray(np.uint8(np.round(rendered * 255))).save(output_file)
        history.append({"iteration": iteration, "solution_index": int(idx),
                        "solution": [float(x) for x in solution],
                        "fitness": float(fitness), "prediction": prediction,
                        "image": str(output_file)})

    report = {"objective": "weighted_sum", "desired_output": DESIRED_OUTPUT,
              "transform": transform, "iterations": history, "dag_stats": graph.stats()}
    (output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"dag_stats": graph.stats(), "report": str(output_dir / "report.json")}, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description="DAG-enabled optional runner for pygad repo")
    parser.add_argument("--target", required=True, help="Input image")
    parser.add_argument("--output-dir", default="dag_output")
    parser.add_argument("--options", default="GA_Options.yaml")
    parser.add_argument("--transform", choices=("fft", "dct", "dwt"), default="fft")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run(args.target, args.output_dir, args.options, args.transform, args.seed)


if __name__ == "__main__":
    main()
