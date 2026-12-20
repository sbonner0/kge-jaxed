import jax
import jax.numpy as jnp
from flax import nnx

from kge_jaxed.models.transe import TransE
from kge_jaxed.rngs import RngManager, make_model_rngs


def _param_leaves(model: nnx.Module) -> list[jax.Array]:
    state = nnx.state(model, nnx.Param)
    return jax.tree_util.tree_leaves(state)


def test_model_init_same_seed() -> None:
    model_a = TransE(num_entities=10, num_relations=5, entity_embedding_dim=8, rngs=make_model_rngs(0))
    model_b = TransE(num_entities=10, num_relations=5, entity_embedding_dim=8, rngs=make_model_rngs(0))

    leaves_a = _param_leaves(model_a)
    leaves_b = _param_leaves(model_b)

    assert len(leaves_a) == len(leaves_b)
    assert all(jnp.array_equal(a, b) for a, b in zip(leaves_a, leaves_b, strict=True))


def test_model_init_different_seed() -> None:
    model_a = TransE(num_entities=10, num_relations=5, entity_embedding_dim=8, rngs=make_model_rngs(0))
    model_b = TransE(num_entities=10, num_relations=5, entity_embedding_dim=8, rngs=make_model_rngs(1))

    leaves_a = _param_leaves(model_a)
    leaves_b = _param_leaves(model_b)

    assert len(leaves_a) == len(leaves_b)
    assert any(not jnp.array_equal(a, b) for a, b in zip(leaves_a, leaves_b, strict=True))


def test_rng_manager_creates_keys_on_requested_device() -> None:
    cpu_device = jax.devices("cpu")[0]
    rng_manager = RngManager(7, device="cpu")

    assert rng_manager.base_key.devices() == {cpu_device}
    assert rng_manager.init_key.devices() == {cpu_device}
    assert rng_manager.train_key.devices() == {cpu_device}
    assert rng_manager.step_key(3).devices() == {cpu_device}


def test_make_model_rngs_creates_keys_on_requested_device() -> None:
    cpu_device = jax.devices("cpu")[0]
    rngs = make_model_rngs(7, device="cpu")

    param_key = rngs.params.key.get_value()
    dropout_key = rngs.dropout.key.get_value()

    assert param_key.devices() == {cpu_device}
    assert dropout_key.devices() == {cpu_device}


def test_rng_manager_respects_contextual_default_device() -> None:
    cpu_device = jax.devices("cpu")[0]

    with jax.default_device(cpu_device):
        rng_manager = RngManager(7)

    assert rng_manager.device == cpu_device
    assert rng_manager.step_key(3).devices() == {cpu_device}
