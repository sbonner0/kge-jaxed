"""Compare kge-jaxed and PyKEEN on the same link prediction task.

Run from the repository root with `uv run python experiments/compare_with_pykeen.py`.

Quick check
    --datasets nations --embedding-dims 32 --epochs 3 --seeds 0
Predictive parity
    --datasets fb15k237 wn18rr --embedding-dims 256 --epochs 100
Scaling
    --datasets fb15k237 yago310 --embedding-dims 64 256 512 --epochs 10 --eval-batch-size 8

Each run starts in a fresh process. Training includes first-use costs inside the native
training loop. Scoring cycles through up to five resident test batches in both
directions for at least 30 repetitions and one second. Unless --skip-evaluation is
set, evaluation then runs the entire filtered test split once.
Both libraries use optimistic ranks, Adam, no regularisation and one uniform negative.
TransE uses L1 distance and margin 1. DistMult and ComplEx use softplus. ComplEx uses
normal initialisation (std 0.05 per component) and separate real and imaginary Adam
moments. Native samplers and shuffling produce different draws for the same seed.

By default, each library runs five seeds. Scoring repetitions are averaged within
each seed. results.csv stores each run and summary.csv gives means
and sample standard deviations across seeds (blank for a single seed). Speedups
and metric differences are computed for each matched pair before averaging.
Speedups above 1x favour kge-jaxed. Metric differences are kge-jaxed minus PyKEEN.
To resume, repeat the same command with --resume and the original --output-dir.
Successful runs are reused. Failed or missing runs are retried. A failed run
leaves its pair out of the summary and the command exits nonzero after the sweep.
"""

import argparse
import hashlib
import json
import logging
import multiprocessing
import platform
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass
from datetime import datetime
from functools import partial
from importlib.metadata import version
from itertools import product
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import optax
import pandas as pd
import torch
from pykeen.datasets import get_dataset
from pykeen.evaluation import RankBasedEvaluator
from pykeen.losses import MarginRankingLoss, SoftplusLoss
from pykeen.metrics.ranking import HitsAtK, InverseHarmonicMeanRank
from pykeen.models import ComplEx, DistMult, Model, TransE
from pykeen.training import SLCWATrainingLoop
from pykeen.training.callbacks import TrainingCallback
from pykeen.triples import CoreTriplesFactory
from pykeen.utils import set_random_seed

from kge_jaxed.evaluation.utils import score_all_entities_batch
from kge_jaxed.pipeline import KGEPipeline
from kge_jaxed.registry import optimizers

MODELS = {"transe": TransE, "distmult": DistMult, "complex": ComplEx}
TIMES = ("train_s", "first_epoch_s", "warm_epoch_s", "score_s", "eval_s")
THROUGHPUTS = ("train_triples_per_s", "score_queries_per_s")
METRICS = ("mrr", "hits@1", "hits@10")
COMPLEX_STD = 0.05
LIBRARIES = ("kge_jaxed", "pykeen")


@dataclass(frozen=True)
class BenchmarkConfig:
    """Settings shared by both libraries for one dataset, model, dimension and seed."""

    dataset: str
    model: str
    embedding_dim: int
    seed: int
    epochs: int
    batch_size: int
    eval_batch_size: int
    device: str
    learning_rate: float = 0.001
    negative_samples: int = 1
    skip_evaluation: bool = False


def _complex_adam(learning_rate: float) -> optax.GradientTransformation:
    # The training step already conjugates gradients. Match PyKEEN's separate Adam moments.
    adam = optax.adam(learning_rate)

    def init(params):
        return adam.init(jax.tree.map(lambda p: jnp.zeros((*p.shape, 2), p.real.dtype), params))

    def update(grads, state, params=None):
        pairs = jax.tree.map(lambda g: jnp.stack((g.real, g.imag), axis=-1), grads)
        updates, state = adam.update(pairs, state)
        return jax.tree.map(lambda u: jax.lax.complex(u[..., 0], u[..., 1]), updates), state

    return optax.GradientTransformation(init, update)


def _jax_pipeline(c: BenchmarkConfig) -> KGEPipeline:
    kwargs = {"entity_regularizer_kwargs": {}, "relation_regularizer_kwargs": {}}
    optimizer = "adam"
    if c.model == "complex":
        init = {"embedding_init": "complex_normal", "embedding_init_kwargs": {"stddev": COMPLEX_STD}}
        optimizer = "benchmark_complex_adam"
        optimizers.register(optimizer, _complex_adam)
        kwargs.update(entity_embedding_kwargs=init, relation_embedding_kwargs=init)
    else:
        kwargs.update(
            entity_embedding_kwargs={"embedding_init": "xavier"},
            relation_embedding_kwargs={"embedding_init": "xavier_uniform_norm"},
            entity_constrainer_kwargs={"name": "unit_norm", "eps": 1e-12},
        )
    return KGEPipeline(
        dataset=c.dataset,
        dataset_kwargs={"batch_size": c.batch_size, "seed": c.seed, "shuffle": True},
        model=c.model,
        model_kwargs=kwargs,
        embedding_dim=c.embedding_dim,
        loss_name="mrl" if c.model == "transe" else "softplus",
        optimizer_name=optimizer,
        learning_rate=c.learning_rate,
        negative_samples=c.negative_samples,
        seed=c.seed,
        device=c.device,
    )


def _normalized_xavier(tensor: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.normalize(torch.nn.init.xavier_uniform_(tensor))


def _torch_model(c: BenchmarkConfig, training: CoreTriplesFactory) -> Model:
    if c.model == "complex":
        entity_init = relation_init = partial(torch.nn.init.normal_, std=COMPLEX_STD)
    else:
        entity_init, relation_init = torch.nn.init.xavier_uniform_, _normalized_xavier
    return MODELS[c.model](
        triples_factory=training,
        embedding_dim=c.embedding_dim,
        random_seed=c.seed,
        entity_initializer=entity_init,
        relation_initializer=relation_init,
        regularizer=None,
        loss=MarginRankingLoss if c.model == "transe" else SoftplusLoss,
        loss_kwargs={"reduction": "mean"},
    ).to(c.device)


def _score_time(test, size: int, put: Callable, score: Callable, sync: Callable) -> dict:
    """Time whole rounds so every full batch contributes equally, excluding transfer and warm-up."""
    size = min(size, len(test))
    if not size:
        raise ValueError("Scoring needs a nonempty test split.")
    count = min(5, len(test) // size)
    batches = [put(test[start : start + size]) for start in range(0, count * size, size)]
    for batch in batches:
        sync(score(batch))
    repeats = 0
    start = perf_counter()
    while repeats < 30 or perf_counter() - start < 1.0:
        for batch in batches:
            sync(score(batch))
        repeats += len(batches)
    seconds = (perf_counter() - start) / repeats
    return {
        "score_s": seconds,
        "queries": 2 * size,
        "score_queries_per_s": 2 * size / seconds,
        "score_repeats": repeats,
        "score_batches": len(batches),
    }


def _run_jax(c: BenchmarkConfig, row: dict) -> None:
    jax.config.update("jax_platforms", c.device)
    runner = _jax_pipeline(c)
    data = runner.dataset
    model = runner.model

    def sync() -> None:
        jax.block_until_ready((model.entity_weights(), model.relation_weights()))

    sync()
    start = perf_counter()
    runner.train(epochs=1)
    sync()
    first = perf_counter() - start
    runner.train(epochs=c.epochs - 1, log_every=c.epochs)
    sync()
    total = perf_counter() - start

    row.update(
        train_s=total,
        first_epoch_s=first,
        train_triples=len(data.train_df),
        test_triples=len(data.test_df),
        entities=data.num_entities,
        relations=data.num_relations,
        hardware=runner.device.device_kind,
    )

    def score(batch):
        return (
            score_all_entities_batch(model, batch, data.num_entities, corruption_side="head"),
            score_all_entities_batch(model, batch, data.num_entities, corruption_side="tail"),
        )

    put = partial(jax.device_put, device=runner.device)
    row.update(_score_time(data.split_array("test"), c.eval_batch_size, put, score, jax.block_until_ready))
    if c.skip_evaluation:
        return

    start = perf_counter()
    metrics, _ = runner.evaluate(split="test", filtered=True, eval_batch_size=c.eval_batch_size, ks=(1, 10))
    row["eval_s"] = perf_counter() - start
    row.update(metrics["avg"].loc[list(METRICS)].to_dict())


class _FixedBatchEvaluator(RankBasedEvaluator):
    """Reject PyKEEN's automatic retries with smaller batches or candidate slices."""

    started = False

    def clear(self) -> None:
        """PyKEEN clears once per attempt. We disable its extra clear on finalize."""
        if self.started:
            raise RuntimeError("PyKEEN retried evaluation after running out of memory. Reduce --eval-batch-size.")
        self.started = True
        super().clear()


def _run_pykeen(c: BenchmarkConfig, row: dict) -> None:
    set_random_seed(c.seed)
    data = get_dataset(dataset=c.dataset)
    model = _torch_model(c, data.training)
    loop = SLCWATrainingLoop(
        model=model,
        triples_factory=data.training,
        optimizer=torch.optim.Adam,
        optimizer_kwargs={"lr": c.learning_rate},
        automatic_memory_optimization=False,
        negative_sampler="basic",
        negative_sampler_kwargs={"num_negs_per_pos": c.negative_samples, "corruption_scheme": ("head", "tail")},
    )

    def sync(_=None) -> None:
        if c.device == "cuda":
            torch.cuda.synchronize()

    class FirstEpoch(TrainingCallback):
        """Record the first epoch without restarting the training loop."""

        def post_epoch(self, epoch: int, **kwargs) -> None:
            if epoch == 1:
                sync()
                self.seconds = perf_counter() - start

    timer = FirstEpoch()
    sync()
    start = perf_counter()
    loop.train(
        triples_factory=data.training,
        num_epochs=c.epochs,
        batch_size=c.batch_size,
        drop_last=False,
        pin_memory=c.device == "cuda",
        callbacks=timer,
        use_tqdm=False,
        use_tqdm_batch=False,
        num_workers=0,
    )
    sync()
    total = perf_counter() - start

    if model.device.type != c.device:
        raise RuntimeError(f"PyKEEN trained on {model.device} instead of {c.device}.")
    model.eval()
    test = data.testing.mapped_triples
    row.update(
        train_s=total,
        first_epoch_s=timer.seconds,
        train_triples=data.training.num_triples,
        test_triples=len(test),
        entities=data.num_entities,
        relations=data.num_relations,
        hardware=torch.cuda.get_device_name() if c.device == "cuda" else "cpu",
    )

    def score(batch):
        return model.score_h(batch[:, 1:]), model.score_t(batch[:, :2])

    with torch.inference_mode():
        row.update(_score_time(test, c.eval_batch_size, lambda batch: batch.to(c.device), score, sync))
    if c.skip_evaluation:
        return

    evaluator = _FixedBatchEvaluator(
        filtered=True,
        add_defaults=False,
        clear_on_finalize=False,
        metrics=[InverseHarmonicMeanRank(), HitsAtK(k=1), HitsAtK(k=10)],
    )
    start = perf_counter()
    result = evaluator.evaluate(
        model=model,
        mapped_triples=test,
        batch_size=c.eval_batch_size,
        additional_filter_triples=[data.training.mapped_triples, data.validation.mapped_triples],
        targets=("head", "tail"),
        device=torch.device(c.device),
        use_tqdm=False,
        do_time_consuming_checks=False,
    )
    sync()
    row["eval_s"] = perf_counter() - start
    if model.device.type != c.device:
        raise RuntimeError("PyKEEN switched device during evaluation. Reduce --eval-batch-size.")
    metrics = result.to_dict()["both"]["optimistic"]
    row["mrr"] = metrics["inverse_harmonic_mean_rank"]
    row["hits@1"] = metrics["hits_at_1"]
    row["hits@10"] = metrics["hits_at_10"]


def _run(c: BenchmarkConfig, library: str) -> dict:
    """Keep measurements from completed phases even if a later phase fails."""
    logging.getLogger("pykeen").setLevel(logging.WARNING)
    run = _run_jax if library == "kge_jaxed" else _run_pykeen
    row = {"status": "ok", "failed_phase": "", "error": ""}
    try:
        run(c, row)
    except Exception as exc:
        phase = "training" if "train_s" not in row else "scoring"
        if "score_s" in row:
            phase = "evaluation"
        row.update(status="failed", failed_phase=phase, error=f"{type(exc).__name__}: {exc}")
    if "train_s" in row:
        epoch = (row["train_s"] - row["first_epoch_s"]) / (c.epochs - 1)
        row.update(warm_epoch_s=epoch, train_triples_per_s=row["train_triples"] / epoch)
    return row


def _summarise(results: pd.DataFrame, skip_evaluation: bool = False) -> pd.DataFrame:
    """Pair runs by seed before computing means and sample standard deviations."""
    keys = ["dataset", "model", "embedding_dim"]
    times = [name for name in TIMES if not skip_evaluation or name != "eval_s"]
    metrics = () if skip_evaluation else METRICS
    measures = [*times, *THROUGHPUTS, *metrics]
    paired = results.pivot(index=[*keys, "seed"], columns="library", values=measures)
    if set(results["library"]) != {"kge_jaxed", "pykeen"} or paired.isna().any().any():
        raise ValueError("Each seed needs complete measurements from both libraries.")

    paired.columns = [f"{name}_{library}" for name, library in paired.columns]
    for name in times:
        paired[f"{name.removesuffix('_s')}_speedup"] = paired[f"{name}_pykeen"] / paired[f"{name}_kge_jaxed"]
    for metric in metrics:
        paired[f"{metric}_delta"] = paired[f"{metric}_kge_jaxed"] - paired[f"{metric}_pykeen"]

    grouped = paired.groupby(level=keys, sort=False)
    summary = grouped.agg(["mean", "std"])
    summary.columns = [name if stat == "mean" else f"{name}_std" for name, stat in summary.columns]
    summary.insert(0, "seeds", grouped.size())
    return summary.reset_index()


def _estimate(row: dict, name: str) -> str:
    mean, std = row[name], row[f"{name}_std"]
    return f"{mean:.5g} ± {std:.3g}" if pd.notna(std) else f"{mean:.5g}"


def _print_summary(summary: pd.DataFrame) -> None:
    """Display each measurement with its across-seed sample standard deviation."""
    for row in summary.to_dict("records"):
        print(f"\n{row['dataset']} {row['model']} dim={row['embedding_dim']} seeds={row['seeds']}")

        table = {}
        for name in (*TIMES, *THROUGHPUTS, *METRICS):
            if f"{name}_kge_jaxed" not in row:
                continue
            comparison = ""
            if name in TIMES:
                comparison = _estimate(row, f"{name.removesuffix('_s')}_speedup") + "×"
            elif name in METRICS:
                comparison = _estimate(row, f"{name}_delta")
            table[name] = [_estimate(row, f"{name}_kge_jaxed"), _estimate(row, f"{name}_pykeen"), comparison]
        print(pd.DataFrame.from_dict(table, orient="index", columns=["kge_jaxed", "pykeen", "speedup / Δ"]).to_string())


def _prepare_results(args: argparse.Namespace) -> dict:
    """Require the same settings, code and environment when reusing measurements."""
    directory = args.output_dir
    metadata = directory / "metadata.json"
    raw = directory / "results.csv"
    study = {
        "settings": {k: v for k, v in vars(args).items() if k not in {"resume", "output_dir"}},
        "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "hardware": torch.cuda.get_device_name() if args.device == "cuda" else platform.machine(),
        "cuda": torch.version.cuda,
        "versions": {p: version(p) for p in ("jax", "jaxlib", "flax", "optax", "torch", "pykeen", "kge-jaxed")},
    }
    if not args.resume:
        if metadata.exists() or raw.exists() or (directory / "summary.csv").exists():
            raise ValueError("Results already exist. Choose a new output directory or use --resume.")
        directory.mkdir(parents=True, exist_ok=True)
        metadata.write_text(json.dumps(study, indent=2) + "\n")
        return {}
    if not metadata.exists() or json.loads(metadata.read_text()) != study:
        raise ValueError("Resume needs matching metadata.json. Check the command, environment and output directory.")
    if not raw.exists():
        return {}
    saved = pd.read_csv(raw)
    return {
        (r["dataset"], r["model"], r["embedding_dim"], r["seed"], r["library"]): r for r in saved.to_dict("records")
    }


def _run_isolated(config: BenchmarkConfig, library: str, order: int) -> dict:
    """Release device allocations and compilation caches between measurements."""
    try:
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as worker:
            result = worker.submit(_run, config, library).result()
    except BrokenProcessPool as exc:
        result = dict(status="failed", failed_phase="worker", error=str(exc))
    return {
        **asdict(config),
        "library": library,
        "run_order": order,
        "loss": "mrl" if config.model == "transe" else "softplus",
        "optimizer": "adam",
        **result,
        "jax": version("jax"),
        "torch": version("torch"),
        "pykeen": version("pykeen"),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=["fb15k237"])
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--embedding-dims", nargs="+", type=int, default=[128])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--skip-evaluation", action="store_true", help="Time training and scoring only.")
    parser.add_argument("--resume", action="store_true", help="Reuse successful runs in --output-dir.")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("experiments/results") / datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    args = parser.parse_args()
    grid = (args.datasets, args.models, args.embedding_dims, args.seeds)
    if any(len(set(values)) != len(values) for values in grid):
        parser.error("Supply each dataset, model, dimension and seed only once.")
    if args.epochs < 2 or min(args.batch_size, args.eval_batch_size, *args.embedding_dims) < 1:
        parser.error("Need at least two epochs and positive batch sizes and dimensions.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in PyTorch. Use --device cpu for both libraries.")
    return args


def main() -> None:
    """Run paired benchmarks sequentially and save completed measurements immediately."""
    args = _parse_args()
    try:
        rows = _prepare_results(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    raw = args.output_dir / "results.csv"
    print(f"Writing {args.device} results to {args.output_dir}", flush=True)
    complete = []
    failures = 0
    grid = product(args.datasets, args.models, args.embedding_dims, args.seeds)
    for index, (dataset, model, dim, seed) in enumerate(grid):
        config = BenchmarkConfig(
            dataset,
            model,
            dim,
            seed,
            args.epochs,
            args.batch_size,
            args.eval_batch_size,
            args.device,
            skip_evaluation=args.skip_evaluation,
        )
        pair = []
        libraries = LIBRARIES if index % 2 == 0 else reversed(LIBRARIES)
        for order, library in enumerate(libraries, start=1):
            key = (dataset, model, dim, seed, library)
            if key not in rows or rows[key]["status"] != "ok":
                print(f"{dataset} {model} dim={dim} seed={seed} {library}", flush=True)
                rows[key] = _run_isolated(config, library, order)
                # Replace atomically so an interruption cannot corrupt previous results.
                temporary = raw.with_suffix(".tmp")
                pd.DataFrame(rows.values()).to_csv(temporary, index=False)
                temporary.replace(raw)
            row = rows[key]
            if row["status"] == "ok":
                pair.append(row)
            else:
                failures += 1
                print(f"Failed during {row['failed_phase']}: {row['error']}", flush=True)
        if len(pair) == 2:
            complete.extend(pair)
    if complete:
        summary = _summarise(pd.DataFrame(complete), args.skip_evaluation)
        summary.to_csv(args.output_dir / "summary.csv", index=False)
        _print_summary(summary)
    if failures:
        raise SystemExit(f"{failures} run(s) failed. Only complete pairs were summarised. See {raw}.")


if __name__ == "__main__":
    main()
