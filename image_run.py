"""Evolve sparse image reconstructions and replay their mutation history."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from dag import DAG


def encode(image, transform):
    if transform == "dct":
        from scipy.fft import dctn

        return dctn(image, norm="ortho")

    import pywt

    bands = pywt.dwt2(image, "haar", mode="periodization")
    return pywt.coeffs_to_array([bands[0], bands[1]])[0]


def decode(coefficients, transform, shape):
    if transform == "dct":
        from scipy.fft import idctn

        image = idctn(coefficients, norm="ortho")
    else:
        import pywt

        height, width = (size // 2 for size in coefficients.shape)
        bands = (
            coefficients[:height, :width],
            (
                coefficients[height:, :width],
                coefficients[:height, width:],
                coefficients[height:, width:],
            ),
        )
        image = pywt.idwt2(bands, "haar", mode="periodization")
    return np.rint(image[:shape[0], :shape[1]]).clip(0, 255).astype(np.uint8)


def reconstruct(coefficients, genes, keep, transform, shape):
    indices = np.argsort(-genes, kind="stable")[:keep]
    sparse = np.zeros_like(coefficients)
    sparse.flat[indices] = coefficients.flat[indices]
    return decode(sparse, transform, shape)


def crossover(population, step):
    left, right = step["parents"]
    cut = step["cut"]
    return np.concatenate((population[left, :cut], population[right, cut:]))


def mutate(genes, step):
    result = genes.copy()
    indices, values = step["mutation"]
    result[indices] = values
    return result


def replay_images(archive, candidates):
    manifest = json.loads((archive / "history.json").read_text(encoding="utf-8"))
    coefficients = np.load(archive / "coefficients.npy", allow_pickle=False)
    population = np.asarray(manifest["initial_population"])
    generations = manifest["generations"]

    graph = DAG()
    graph.add("population", lambda: None, cache=False)
    graph.add("step", lambda: None, cache=False)
    graph.add("crossover", crossover, ("population", "step"))
    graph.add("mutation", mutate, ("crossover", "step"))
    graph.add("render", lambda genes: reconstruct(
        coefficients, genes, manifest["keep"], manifest["transform"], manifest["shape"]
    ), ("mutation",))

    images = {}
    requested = {}
    for generation, slot in candidates:
        if not 0 <= generation <= len(generations) or not 0 <= slot < len(population):
            raise ValueError(f"Unknown candidate {generation}:{slot}")
        requested.setdefault(generation, set()).add(slot)

    for slot in requested.get(0, ()):
        images[0, slot] = graph.evaluate("render", inputs={"mutation": population[slot]})
    for generation, steps in enumerate(generations[:max(requested)], start=1):
        next_population = []
        for slot, step in enumerate(steps):
            inputs = {"population": population, "step": step}
            genes = graph.evaluate("mutation", inputs=inputs)
            next_population.append(genes)
            if slot in requested.get(generation, ()):
                images[generation, slot] = graph.evaluate("render", inputs={"mutation": genes})
        population = np.asarray(next_population)
    return images


def merkle_page(records, winner):
    level = []
    for record in records:
        payload = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
        digest = hashlib.sha256(b"\x00" + payload).digest()
        candidate = record["candidate"]
        status = " · best" if candidate == winner else ""
        filename = candidate.replace(":", "-") + ".png"
        label = f'{candidate}{status} · MSE {record["mse"]:.2f}'
        html = (
            f'<li><figure><img loading="lazy" src="previews/{filename}" alt="{label}">'
            f'<figcaption>{label}<br><code title="{digest.hex()}">'
            f'{digest.hex()[:12]}</code></figcaption></figure></li>'
        )
        level.append((digest, html))
    while len(level) > 1:
        next_level = []
        for index in range(0, len(level), 2):
            left, left_html = level[index]
            if index + 1 == len(level):
                next_level.append((left, left_html))
                continue
            right, right_html = level[index + 1]
            digest = hashlib.sha256(b"\x01" + left + right).digest()
            html = (
                f'<li><details><summary title="{digest.hex()}">{digest.hex()[:12]}</summary>'
                f'<ul>{left_html}{right_html}</ul></details></li>'
            )
            next_level.append((digest, html))
        level = next_level
    root, tree = level[0]
    tree = tree.replace("<details>", "<details open>", 1)
    return root.hex(), (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<title>Image evolution</title>'
        '<style>body{font:1rem system-ui;margin:2rem}ul{padding-left:1.5rem}'
        'li{list-style:none;margin:.5rem 0}summary{cursor:pointer}'
        'figure{margin:0}img{width:10rem;height:10rem;object-fit:contain}'
        'code{overflow-wrap:anywhere}</style>'
        f'<h1>Image evolution</h1><p>Best candidate {winner}</p>'
        f'<p>Merkle root <code>{root.hex()}</code></p><ul>{tree}</ul></html>'
    )


def run(args):
    import pygad

    if args.population < 2 or args.generations < 1 or args.max_size < 1:
        raise ValueError("Use at least two candidates, one generation and a positive max size")

    with Image.open(args.target) as source:
        source = source.convert("L")
        source.thumbnail((args.max_size, args.max_size), Image.Resampling.LANCZOS)
        target = np.asarray(source)
    coefficients = encode(target, args.transform)
    if not 1 <= args.keep <= coefficients.size:
        raise ValueError(f"--keep must be between 1 and {coefficients.size}")
    archive = args.archive
    archive.mkdir()
    previews = archive / "previews"
    previews.mkdir()
    np.save(archive / "coefficients.npy", coefficients, allow_pickle=False)
    Image.fromarray(target).save(archive / "target.png")
    target_float = target.astype(float)

    def render(genes):
        return reconstruct(coefficients, genes, args.keep, args.transform, target.shape)

    def mse(image):
        return float(np.mean((image - target_float) ** 2))

    def fitness(ga, genes, index):
        return 1 / (1 + mse(render(genes)))

    manifest = {
        "version": 1,
        "shape": list(target.shape),
        "transform": args.transform,
        "keep": args.keep,
        "seed": args.seed,
        "generations": [],
    }
    rng = np.random.default_rng(args.seed)
    initial = rng.random((args.population, coefficients.size))
    magnitudes = np.abs(coefficients.ravel())
    initial[0] = magnitudes / max(float(magnitudes.max()), 1.0)
    manifest["initial_population"] = initial.tolist()
    records = []
    pending = []
    before_mutation = None
    best = None
    best_genes = None

    def custom_crossover(parents, offspring_size, ga):
        pending.clear()
        for _ in range(offspring_size[0]):
            left, right = rng.integers(len(parents), size=2)
            pending.append({
                "parents": [int(ga.last_generation_parents_indices[i]) for i in (left, right)],
                "cut": int(rng.integers(1, offspring_size[1])) if offspring_size[1] > 1 else 0,
            })
        return np.asarray([crossover(ga.population, step) for step in pending])

    def on_crossover(ga, offspring):
        nonlocal before_mutation
        before_mutation = offspring.copy()

    def on_mutation(ga, offspring):
        for step, before, after in zip(pending, before_mutation, offspring):
            changed = np.flatnonzero(before != after)
            step["mutation"] = [changed.tolist(), after[changed].tolist()]
        manifest["generations"].append(list(pending))

    def record_population(population, generation, steps=None):
        nonlocal best, best_genes
        for slot, genes in enumerate(population):
            candidate = f"{generation}:{slot}"
            image = render(genes)
            Image.fromarray(image).save(previews / f"{generation}-{slot}.png")
            record = {
                "candidate": candidate,
                "mse": mse(image),
                "pixels_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                "step": steps[slot] if steps is not None else genes.tolist(),
            }
            records.append(record)
            if best is None or record["mse"] < best["mse"]:
                best = record
                best_genes = genes.copy()

    def on_generation(ga):
        record_population(ga.population, ga.generations_completed, pending)

    record_population(initial, 0)
    ga = pygad.GA(
        num_generations=args.generations,
        num_parents_mating=max(2, args.population // 2),
        fitness_func=fitness,
        initial_population=initial,
        keep_elitism=0,
        keep_parents=0,
        crossover_type=custom_crossover,
        mutation_type="random",
        mutation_num_genes=max(1, coefficients.size // 20),
        on_crossover=on_crossover,
        on_mutation=on_mutation,
        on_generation=on_generation,
        random_seed=args.seed,
    )
    ga.run()

    winner = best["candidate"]
    generation, slot = map(int, winner.split(":"))
    indices = np.sort(np.argsort(-best_genes, kind="stable")[:args.keep])
    np.savez_compressed(
        archive / "best.npz",
        indices=indices,
        values=coefficients.flat[indices],
        coefficient_shape=coefficients.shape,
        shape=target.shape,
        transform=args.transform,
    )
    (archive / "best.png").write_bytes((previews / f"{generation}-{slot}.png").read_bytes())
    root, page = merkle_page(records, winner)
    manifest.update({
        "winner": winner,
        "merkle_root": root,
        "candidates": [{key: value for key, value in record.items() if key != "step"}
                       for record in records],
    })
    (archive / "history.json").write_text(json.dumps(manifest), encoding="utf-8")
    (archive / "index.html").write_text(page, encoding="utf-8")
    print(f"Best candidate {winner}, MSE {best['mse']:.2f}. Open {archive / 'index.html'}.")


def candidate_id(value):
    try:
        generation, slot = map(int, value.split(":"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use GENERATION:SLOT") from exc
    return generation, slot


def replay(args):
    images = replay_images(args.archive, args.candidates)
    panels = [images[candidate] for candidate in args.candidates]
    if len(panels) == 2:
        difference = np.abs(panels[0].astype(np.int16) - panels[1]).astype(np.uint8)
        print(f"Candidate MSE: {np.mean(difference.astype(float) ** 2):.2f}")
        panels.append(difference)
    Image.fromarray(np.concatenate(panels, axis=1)).save(args.output)


def unpack(args):
    with np.load(args.input, allow_pickle=False) as compressed:
        coefficients = np.zeros(tuple(compressed["coefficient_shape"]), dtype=float)
        coefficients.flat[compressed["indices"]] = compressed["values"]
        image = decode(coefficients, compressed["transform"].item(), tuple(compressed["shape"]))
    Image.fromarray(image).save(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    evolve = commands.add_parser("run", help="Evolve image reconstructions")
    evolve.add_argument("target", type=Path)
    evolve.add_argument("archive", type=Path, help="New directory for this run")
    evolve.add_argument("--transform", choices=("dct", "dwt"), default="dct")
    evolve.add_argument("--keep", type=int, required=True, help="Coefficient budget per candidate")
    evolve.add_argument("--max-size", type=int, default=64, help="Longest image side in pixels")
    evolve.add_argument("--population", type=int, default=8)
    evolve.add_argument("--generations", type=int, default=12)
    evolve.add_argument("--seed", type=int, default=0)
    evolve.set_defaults(handler=run)

    restore = commands.add_parser("replay", help="Restore one candidate or compare two")
    restore.add_argument("archive", type=Path)
    restore.add_argument("candidates", type=candidate_id, nargs="+")
    restore.add_argument("--output", type=Path, required=True)
    restore.set_defaults(handler=replay)

    extract = commands.add_parser("unpack", help="Decode a standalone compressed image")
    extract.add_argument("input", type=Path)
    extract.add_argument("output", type=Path)
    extract.set_defaults(handler=unpack)

    args = parser.parse_args()
    if args.command == "replay" and len(args.candidates) > 2:
        parser.error("replay accepts one or two candidates")
    try:
        args.handler(args)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
