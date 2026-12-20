import jax
import jax.numpy as jnp
import pandas as pd
import pytest
from flax import nnx

import kge_jaxed.training.setup_training as training_setup
from kge_jaxed.datasets.base import BaseDataset
from kge_jaxed.loss_functions.losses import self_adversarial_negative_sampling_loss
from kge_jaxed.models.distmult import DistMult
from kge_jaxed.models.trans import TranS
from kge_jaxed.models.transe import TransE
from kge_jaxed.pipeline import KGEPipeline
from kge_jaxed.rngs import make_model_rngs


class DummyDataset(BaseDataset):
    def __init__(self) -> None:
        super().__init__(batch_size=2, shuffle=False, seed=0)
        self.train_df = pd.DataFrame([(0, 0, 1)], columns=["head", "relation", "tail"]).astype("int32")
        self.val_df = pd.DataFrame([(1, 0, 2)], columns=["head", "relation", "tail"]).astype("int32")
        self.test_df = pd.DataFrame([(2, 0, 3)], columns=["head", "relation", "tail"]).astype("int32")
        self.num_entities = 4
        self.num_relations = 1

    def load_data(self) -> None:
        return None


class EvaluationDataset(BaseDataset):
    def __init__(self) -> None:
        super().__init__(batch_size=2, shuffle=False, seed=0)
        self.train_df = pd.DataFrame([(0, 0, 0), (2, 0, 1)], columns=["head", "relation", "tail"]).astype("int32")
        self.val_df = pd.DataFrame(columns=["head", "relation", "tail"]).astype("int32")
        self.test_df = pd.DataFrame([(0, 0, 1)], columns=["head", "relation", "tail"]).astype("int32")
        self.num_entities = 4
        self.num_relations = 1

    def load_data(self) -> None:
        return None


def test_pipeline_accepts_prebuilt_model():
    dataset = DummyDataset()
    prebuilt_model = TransE(
        num_entities=dataset.num_entities,
        num_relations=dataset.num_relations,
        entity_embedding_dim=8,
        rngs=make_model_rngs(0),
    )

    pipeline = KGEPipeline(
        model=prebuilt_model,
        loss_name="mrl",
        dataset=dataset,
    )

    assert pipeline.model is prebuilt_model
    assert pipeline.model_name == "transe"


def test_pipeline_rejects_incompatible_prebuilt_model():
    dataset = DummyDataset()
    wrong_model = TransE(
        num_entities=dataset.num_entities + 1,
        num_relations=dataset.num_relations,
        entity_embedding_dim=8,
        rngs=make_model_rngs(0),
    )

    with pytest.raises(ValueError, match="num_entities"):
        KGEPipeline(
            model=wrong_model,
            loss_name="mrl",
            dataset=dataset,
        )


def test_pipeline_rejects_model_kwargs_with_instance():
    dataset = DummyDataset()
    prebuilt_model = TransE(
        num_entities=dataset.num_entities,
        num_relations=dataset.num_relations,
        entity_embedding_dim=8,
        rngs=make_model_rngs(0),
    )

    with pytest.raises(ValueError, match="model_kwargs"):
        KGEPipeline(
            model=prebuilt_model,
            loss_name="mrl",
            dataset=dataset,
            model_kwargs={"foo": "bar"},
        )


def test_pipeline_accepts_model_name_string():
    dataset = DummyDataset()

    pipeline = KGEPipeline(
        model="transe",
        loss_name="mrl",
        dataset=dataset,
        embedding_dim=8,
    )

    assert pipeline.model_name == "transe"


def test_pipeline_places_model_and_optimizer_on_requested_device():
    pipeline = KGEPipeline(
        model="transe",
        loss_name="mrl",
        dataset=DummyDataset(),
        embedding_dim=8,
        device="cpu:0",
    )

    cpu_device = jax.devices("cpu")[0]
    model_leaves = jax.tree_util.tree_leaves(nnx.state(pipeline.model, nnx.Param))
    optimizer_leaves = jax.tree_util.tree_leaves(nnx.state(pipeline.optimizer, nnx.OptState))

    assert pipeline.device == cpu_device
    assert all(value.devices() == {cpu_device} for value in model_leaves)
    assert all(value.devices() == {cpu_device} for value in optimizer_leaves)


def test_pipeline_moves_prebuilt_model_to_requested_device():
    dataset = DummyDataset()
    prebuilt_model = TransE(
        num_entities=dataset.num_entities,
        num_relations=dataset.num_relations,
        entity_embedding_dim=8,
        rngs=make_model_rngs(0),
    )

    pipeline = KGEPipeline(
        model=prebuilt_model,
        loss_name="mrl",
        dataset=dataset,
        device="cpu:0",
    )

    assert pipeline.model is prebuilt_model
    assert prebuilt_model.entity_embedding.weights().devices() == {jax.devices("cpu")[0]}


def test_pipeline_rejects_unknown_device():
    with pytest.raises(ValueError, match="not available"):
        KGEPipeline(
            model="transe",
            loss_name="mrl",
            dataset=DummyDataset(),
            device="missing-platform:0",
        )


def test_pipeline_rejects_malformed_device():
    with pytest.raises(ValueError, match="Invalid device"):
        KGEPipeline(
            model="transe",
            loss_name="mrl",
            dataset=DummyDataset(),
            device="cpu:not-an-index",
        )


def test_pipeline_accepts_rotate_model_name_string():
    dataset = DummyDataset()

    pipeline = KGEPipeline(
        model="rotate",
        loss_name="mrl",
        dataset=dataset,
        embedding_dim=8,
    )

    assert pipeline.model_name == "rotate"


def test_pipeline_accepts_trans_model_name_string():
    dataset = DummyDataset()

    pipeline = KGEPipeline(
        model="trans",
        loss_name="mrl",
        dataset=dataset,
        embedding_dim=8,
    )

    assert pipeline.model_name == "trans"
    assert isinstance(pipeline.model, TranS)
    assert pipeline.model.entity_embedding_dim == 8
    assert pipeline.model.entity_embedding.emb.embedding.shape == (dataset.num_entities, 16)
    assert pipeline.model.relation_embedding.emb.embedding.shape == (dataset.num_relations, 24)


def test_pipeline_forwards_dataset_kwargs_for_dataset_name(monkeypatch):
    captured: dict[str, object] = {}

    class StubPyKEENDataset(DummyDataset):
        def __init__(
            self,
            dataset_name: str,
            batch_size: int = 32,
            shuffle: bool = True,
            seed: int = 0,
        ) -> None:
            super().__init__()
            captured["dataset_name"] = dataset_name
            captured["batch_size"] = batch_size
            captured["shuffle"] = shuffle
            captured["seed"] = seed
            self.dataset_name = dataset_name
            self.batch_size = batch_size
            self.shuffle = shuffle
            self.seed = seed

    monkeypatch.setattr(training_setup, "PyKEENDataset", StubPyKEENDataset)

    pipeline = KGEPipeline(
        model="transe",
        loss_name="mrl",
        dataset="dummy",
        dataset_kwargs={"batch_size": 7, "shuffle": False, "seed": 11},
        seed=11,
    )

    assert captured["dataset_name"] == "dummy"
    assert captured["batch_size"] == 7
    assert captured["shuffle"] is False
    assert captured["seed"] == 11
    assert pipeline.dataset.batch_size == 7
    assert pipeline.dataset.seed == 11


def test_pipeline_forwards_pykeen_dataset_kwargs(monkeypatch):
    captured: dict[str, object] = {}

    class StubPyKEENDataset(DummyDataset):
        def __init__(
            self,
            dataset_name: str,
            batch_size: int = 32,
            shuffle: bool = True,
            pykeen_dataset_kwargs: dict[str, object] | None = None,
        ) -> None:
            super().__init__()
            captured["dataset_name"] = dataset_name
            captured["batch_size"] = batch_size
            captured["shuffle"] = shuffle
            captured["pykeen_dataset_kwargs"] = pykeen_dataset_kwargs
            self.dataset_name = dataset_name
            self.batch_size = batch_size
            self.shuffle = shuffle
            self.pykeen_dataset_kwargs = pykeen_dataset_kwargs

    monkeypatch.setattr(training_setup, "PyKEENDataset", StubPyKEENDataset)

    pykeen_dataset_kwargs = {
        "create_inverse_triples": True,
        "eager": False,
    }
    pipeline = KGEPipeline(
        model="transe",
        loss_name="mrl",
        dataset="dummy",
        dataset_kwargs={
            "batch_size": 7,
            "shuffle": False,
            "pykeen_dataset_kwargs": pykeen_dataset_kwargs,
        },
    )

    assert captured["dataset_name"] == "dummy"
    assert captured["batch_size"] == 7
    assert captured["shuffle"] is False
    assert captured["pykeen_dataset_kwargs"] == pykeen_dataset_kwargs
    assert pipeline.dataset.pykeen_dataset_kwargs == pykeen_dataset_kwargs


def test_pipeline_rejects_dataset_kwargs_with_dataset_instance():
    dataset = DummyDataset()

    with pytest.raises(ValueError, match="dataset_kwargs"):
        KGEPipeline(
            model="transe",
            loss_name="mrl",
            dataset=dataset,
            dataset_kwargs={"batch_size": 7},
        )


def test_pipeline_accepts_nssa_loss_kwargs():
    dataset = DummyDataset()

    pipeline = KGEPipeline(
        model="transe",
        loss_name="nssa",
        dataset=dataset,
        embedding_dim=8,
        loss_kwargs={
            "adversarial_temperature": 1.2,
            "margin": 9.0,
        },
    )

    triples = jnp.array(dataset.train_df[["head", "relation", "tail"]].to_numpy())
    pos_scores = pipeline.model.score_hrt(triples)
    neg_scores = pos_scores[:, None]
    actual = pipeline.loss_fn(pos_scores, neg_scores)
    expected = self_adversarial_negative_sampling_loss(
        pos_scores,
        neg_scores,
        adversarial_temperature=1.2,
        margin=9.0,
    )
    assert actual == pytest.approx(float(expected))


def test_pipeline_evaluate_returns_filtered_ranks_for_known_positives() -> None:
    dataset = EvaluationDataset()
    model = DistMult(
        num_entities=dataset.num_entities,
        num_relations=dataset.num_relations,
        entity_embedding_dim=1,
        entity_constrainer_kwargs={},
        relation_regularizer_kwargs={},
        rngs=make_model_rngs(0),
    )
    model.entity_embedding.emb.embedding.set_value(jnp.array([[1.0], [0.8], [0.4], [0.2]], dtype=jnp.float32))
    model.relation_embedding.emb.embedding.set_value(jnp.array([[1.0]], dtype=jnp.float32))

    pipeline = KGEPipeline(
        model=model,
        loss_name="mrl",
        dataset=dataset,
    )

    filtered_metrics, filtered_ranks = pipeline.evaluate(split="test", filtered=True)
    unfiltered_metrics, unfiltered_ranks = pipeline.evaluate(split="test", filtered=False)

    assert int(filtered_ranks.loc[0, "rank_tail"]) == 1
    assert int(unfiltered_ranks.loc[0, "rank_tail"]) == 2
    assert int(filtered_ranks.loc[0, "rank_head"]) == 1
    assert float(filtered_metrics.loc["mrr", "avg"]) == pytest.approx(1.0)
    assert float(unfiltered_metrics.loc["mrr", "avg"]) == pytest.approx(0.75)


def test_pipeline_evaluate_accepts_custom_hits_at_values() -> None:
    dataset = EvaluationDataset()
    model = DistMult(
        num_entities=dataset.num_entities,
        num_relations=dataset.num_relations,
        entity_embedding_dim=1,
        entity_constrainer_kwargs={},
        relation_regularizer_kwargs={},
        rngs=make_model_rngs(0),
    )
    model.entity_embedding.emb.embedding.set_value(jnp.array([[1.0], [0.8], [0.4], [0.2]], dtype=jnp.float32))
    model.relation_embedding.emb.embedding.set_value(jnp.array([[1.0]], dtype=jnp.float32))

    pipeline = KGEPipeline(
        model=model,
        loss_name="mrl",
        dataset=dataset,
    )

    metrics_df, _ = pipeline.evaluate(split="test", filtered=False, ks=(2, 4))

    assert "hits@2" in metrics_df.index
    assert "hits@4" in metrics_df.index
    assert "hits@1" not in metrics_df.index
    assert float(metrics_df.loc["hits@2", "avg"]) == pytest.approx(1.0)
