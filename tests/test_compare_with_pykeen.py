"""Check the comparison presets independently of random initialisation and sampling."""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
import torch
from pykeen.datasets import Nations

from experiments import compare_with_pykeen as comparison
from kge_jaxed.datasets import pykeen_datasets
from kge_jaxed.evaluation.utils import score_all_entities_batch
from kge_jaxed.negative_sampling.uniform_negative_sampling import uniform_balanced_sampler
from kge_jaxed.training.steps import train_step_fn


@pytest.mark.parametrize("model", comparison.MODELS)
@jax.default_device(jax.devices("cpu")[0])
def test_matched_step_and_scores(model: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare a fixed update and both all-entity scoring directions on identical weights."""
    data = Nations()
    monkeypatch.setattr(pykeen_datasets, "get_dataset", lambda **kwargs: data)
    config = comparison.BenchmarkConfig("nations", model, 8, 0, 2, 8, 4, "cpu")
    runner = comparison._jax_pipeline(config)
    torch_model = comparison._torch_model(config, data.training)
    optimizer = torch.optim.Adam(torch_model.parameters(), lr=config.learning_rate)
    entity = torch_model.entity_representations[0]
    relation = torch_model.relation_representations[0]
    runner.model.entity_embedding.emb.embedding.set_value(jnp.array(entity().detach().numpy()))
    runner.model.relation_embedding.emb.embedding.set_value(jnp.array(relation().detach().numpy()))

    pos = data.training.mapped_triples[: config.batch_size]
    batch = jnp.asarray(pos.numpy(), dtype=jnp.int32)
    key = jax.random.PRNGKey(config.seed)
    neg = uniform_balanced_sampler(batch, data.num_entities, 1, key)
    loss = (
        torch_model.loss.process_slcwa_scores(
            torch_model.score_hrt(pos), torch_model.score_hrt(torch.tensor(np.asarray(neg[:, 0]), dtype=torch.long))
        )
        + torch_model.collect_regularization_term()
    )
    loss.backward()
    optimizer.step()
    torch_model.post_parameter_update()
    jax_loss = train_step_fn(runner.model, runner.optimizer, key, batch, 1, data.num_entities, runner.loss_fn)
    np.testing.assert_allclose(jax_loss, loss.item(), atol=1e-6)
    np.testing.assert_allclose(runner.model.entity_weights(), entity().detach().numpy(), atol=1e-6)
    np.testing.assert_allclose(runner.model.relation_weights(), relation().detach().numpy(), atol=1e-6)
    for side, scores in (("head", torch_model.score_h(pos[:, 1:])), ("tail", torch_model.score_t(pos[:, :2]))):
        actual = score_all_entities_batch(runner.model, batch, data.num_entities, corruption_side=side)
        np.testing.assert_allclose(actual, scores.detach().numpy(), atol=1e-6)


def _runs() -> pd.DataFrame:
    rows = []
    for dim in (8, 16):
        for seed in (0, 1):
            for library, seconds in (("kge_jaxed", 2 + 2 * seed), ("pykeen", dim)):
                rows.append(
                    {
                        "dataset": "nations",
                        "model": "transe",
                        "embedding_dim": dim,
                        "library": library,
                        "seed": seed,
                        **dict.fromkeys(comparison.TIMES, seconds),
                        **dict.fromkeys(comparison.THROUGHPUTS, 100 / seconds),
                        **dict.fromkeys(comparison.METRICS, 0.2 + 0.1 * seed if library == "kge_jaxed" else 0.1),
                    }
                )
    return pd.DataFrame(rows)


def test_summary_pairs_seeds_before_averaging() -> None:
    summary = comparison._summarise(_runs().sample(frac=1, random_state=0)).sort_values("embedding_dim")
    assert summary["seeds"].tolist() == [2, 2]
    for name in comparison.TIMES:
        np.testing.assert_allclose(summary[f"{name}_kge_jaxed"], 3)
        np.testing.assert_allclose(summary[f"{name}_kge_jaxed_std"], np.std([2, 4], ddof=1))
        np.testing.assert_allclose(summary[f"{name}_pykeen"], [8, 16])
        np.testing.assert_allclose(summary[f"{name}_pykeen_std"], 0)
        speedup = name.removesuffix("_s") + "_speedup"
        np.testing.assert_allclose(summary[speedup], [3, 6])
        np.testing.assert_allclose(summary[f"{speedup}_std"], np.std([[4, 2], [8, 4]], axis=1, ddof=1))
    for name in comparison.THROUGHPUTS:
        np.testing.assert_allclose(summary[f"{name}_kge_jaxed"], 37.5)
        np.testing.assert_allclose(summary[f"{name}_kge_jaxed_std"], np.std([50, 25], ddof=1))
    for metric in comparison.METRICS:
        np.testing.assert_allclose(summary[f"{metric}_kge_jaxed"], 0.25)
        np.testing.assert_allclose(summary[f"{metric}_kge_jaxed_std"], np.std([0.2, 0.3], ddof=1))
        np.testing.assert_allclose(summary[f"{metric}_delta"], 0.15)
        np.testing.assert_allclose(summary[f"{metric}_delta_std"], np.std([0.1, 0.2], ddof=1))


def test_summary_single_seed_has_no_sample_std() -> None:
    summary = comparison._summarise(_runs().query("seed == 0"))
    assert summary.filter(regex="_std$").isna().all().all()


def test_summary_rejects_unpaired_runs() -> None:
    with pytest.raises(ValueError, match="both libraries"):
        comparison._summarise(_runs().iloc[1:])


def test_scoring_uses_equal_batches_and_excludes_warmup(monkeypatch: pytest.MonkeyPatch) -> None:
    # The first 32 repeats take half a second. One more round reaches the time limit.
    clock = iter([0.0, 0.5, 1.0, 1.0])
    monkeypatch.setattr(comparison, "perf_counter", lambda: next(clock))
    seen = []
    result = comparison._score_time(list(range(9)), 2, tuple, seen.append, lambda _: None)
    assert seen == [(0, 1), (2, 3), (4, 5), (6, 7)] * 10
    assert result["score_batches"] == 4
    assert result["score_repeats"] == 36
    assert result["score_s"] == pytest.approx(1 / 36)
    assert result["score_queries_per_s"] == 144


def test_pykeen_cannot_silently_reduce_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    data = Nations()
    config = comparison.BenchmarkConfig("nations", "transe", 8, 0, 2, 8, 4, "cpu")
    model = comparison._torch_model(config, data.training)

    def out_of_memory(**kwargs):
        raise torch.cuda.OutOfMemoryError("simulated failure")

    monkeypatch.setattr(model, "predict", out_of_memory)
    evaluator = comparison._FixedBatchEvaluator(filtered=False, clear_on_finalize=False)
    with pytest.raises(RuntimeError, match="retried evaluation"):
        evaluator.evaluate(model=model, mapped_triples=data.testing.mapped_triples[:8], batch_size=4, use_tqdm=False)


def test_evaluation_failure_preserves_timings(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_evaluation(config, row):
        row.update(train_s=4, first_epoch_s=3, train_triples=100, score_s=0.01)
        raise MemoryError("out of memory")

    monkeypatch.setattr(comparison, "_run_pykeen", fail_evaluation)
    config = comparison.BenchmarkConfig("nations", "transe", 8, 0, 2, 8, 4, "cpu")
    row = comparison._run(config, "pykeen")
    assert row["status"] == "failed"
    assert row["failed_phase"] == "evaluation"
    assert row["train_triples_per_s"] == 100
    assert row["score_s"] == 0.01


def test_resume_retries_only_failed_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = [
        "compare",
        "--output-dir",
        str(tmp_path),
        "--device",
        "cpu",
        "--datasets",
        "nations",
        "--models",
        "transe",
        "--seeds",
        "0",
        "1",
        "--skip-evaluation",
    ]
    monkeypatch.setattr(sys, "argv", args)
    calls = []

    def run(config, library, order):
        calls.append((config.seed, library))
        row = dict(
            dataset=config.dataset,
            model=config.model,
            embedding_dim=config.embedding_dim,
            seed=config.seed,
            library=library,
            status="ok",
        )
        if len(calls) == 2:
            return dict(row, status="failed", failed_phase="training", error="out of memory")
        return row | dict.fromkeys((*comparison.TIMES[:-1], *comparison.THROUGHPUTS), 1.5)

    monkeypatch.setattr(comparison, "_run_isolated", run)
    with pytest.raises(SystemExit, match="1 run"):
        comparison.main()
    assert calls == [(0, "kge_jaxed"), (0, "pykeen"), (1, "pykeen"), (1, "kge_jaxed")]
    assert pd.read_csv(tmp_path / "summary.csv")["seeds"].tolist() == [1]

    args.append("--resume")
    comparison.main()
    assert len(calls) == 5 and calls[-1] == (0, "pykeen")
    assert pd.read_csv(tmp_path / "results.csv")["status"].tolist() == ["ok"] * 4
    summary = pd.read_csv(tmp_path / "summary.csv")
    assert summary["seeds"].tolist() == [2]
    assert "eval_speedup" not in summary and "mrr_delta" not in summary

    args.extend(["--epochs", "20"])
    with pytest.raises(SystemExit, match="matching metadata"):
        comparison.main()
    assert len(calls) == 5
