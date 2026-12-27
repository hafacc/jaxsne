"""Tests for the sne function."""

from typing import Any

import numpy as np
import pytest
from jax import Array, random
from jax import numpy as jnp
from jax.scipy import special as jss
from scipy import optimize as spo

import jaxsne
from jaxsne import measure, metric
from jaxsne._sne import _fit_probs  # pyright: ignore[reportPrivateUsage]
from jaxsne.measure import Measure
from jaxsne.metric import Metric


def test_random_sne() -> None:
    """Test default execution reduces dimension."""
    key = random.key(0)
    data = random.normal(key, (100, 5))
    res = jaxsne.sne(data)
    assert res.shape == (100, 2)


def test_small_sne() -> None:
    """Test default works even with a small number of points."""
    key = random.key(0)
    data = random.normal(key, (50, 70))
    res = jaxsne.sne(data)
    assert res.shape == (50, 2)


def test_duplicate_rows() -> None:
    """Test that duplicate input rows don't produce NaN gradients."""
    key = random.key(0)
    data = random.normal(key, (49, 5))
    data = jnp.concatenate([data, data[:1]], 0)
    res = jaxsne.sne(data, perplexity=10)
    assert res.shape == (50, 2)


def test_perplexity_too_large() -> None:
    """Test that a perplexity larger than num - 1 raises a clear error."""
    key = random.key(0)
    data = random.normal(key, (10, 5))
    with pytest.raises(ValueError, match="perplexity"):
        jaxsne.sne(data)


@pytest.mark.parametrize(
    "out_dim,in_metric,in_measure,out_metric,out_measure",
    [
        # tSNE
        (2, metric.euclidean, measure.gaussian, metric.euclidean, measure.cauchy),
        # 3d tSNE
        (3, metric.euclidean, measure.gaussian, metric.euclidean, measure.cauchy),
        # vMF-SNE
        (3, metric.cosine, measure.laplace, metric.cosine, measure.laplace),
        # poincare SNE
        (2, metric.cosine, measure.gaussian, metric.poincare, measure.cauchy),
    ],
)
def test_sne_custom(
    out_dim: int,
    in_metric: Metric,
    in_measure: Measure,
    out_metric: Metric,
    out_measure: Measure,
) -> None:
    """Test that customizations work."""
    key = random.key(0)
    data = random.normal(key, (64, 5))
    res = jaxsne.sne(
        data,
        out_dim,
        in_metric=in_metric,
        in_measure=in_measure,
        out_metric=out_metric,
        out_measure=out_measure,
        max_iter=2048,
    )
    assert res.shape == (64, out_dim)


def test_more_ties_than_perplexity() -> None:
    """Test probabilities stay finite when a row has more duplicates than perplexity."""
    ties = 20
    row = jnp.array([0.0] * ties + [1 + ind / 40 for ind in range(40)] + [jnp.inf])
    (probs,) = _fit_probs(row[None], -np.log(10), measure.gaussian, 1e-6)
    assert jnp.allclose(probs[:ties], jnp.array([1 / ties] * ties))
    assert jnp.allclose(probs[ties:], jnp.array([0.0] * 41))


def test_perplexity_too_small() -> None:
    """Test that a perplexity below one raises a clear error."""
    data = random.normal(random.key(0), (10, 5))
    with pytest.raises(ValueError, match="at least one"):
        jaxsne.sne(data, perplexity=0.5)


@pytest.mark.parametrize("in_measure", [measure.gaussian, measure.laplace])
@pytest.mark.parametrize("dim,perplexity", [(50, 2), (5, 10)])
def test_perplexity_is_matched(
    in_measure: Measure, dim: int, perplexity: float
) -> None:
    """Test every row gets the requested perplexity, even when it's low."""
    data = random.normal(random.key(0), (50, dim))
    dists = metric.euclidean(data[None], data[:, None])
    dists = dists / jnp.mean(dists, 1)[:, None]
    dists = jnp.fill_diagonal(dists, jnp.inf, inplace=False)
    probs = _fit_probs(dists, -np.log(perplexity), in_measure, 1e-6)
    reached = jnp.exp(-jss.xlogy(probs, probs).sum(1))
    assert jnp.allclose(reached, jnp.array([perplexity] * 50), rtol=1e-4)


def test_custom_measure_keeps_mass() -> None:
    """Test that a custom measure's mass doesn't all underflow at low perplexity."""

    def custom(dists: Array) -> Array:
        return jnp.exp(-(dists**2))

    row = jnp.array([1.0] * 4 + [1.5, 2.0, jnp.inf])
    (probs,) = _fit_probs(row[None], -np.log(2), custom, 1e-6)
    assert jnp.allclose(probs, jnp.array([0.25] * 4 + [0.0] * 3))


def test_equidistant_points() -> None:
    """Test that points all equally far apart have no structure to spread them."""
    res = jaxsne.sne(jnp.eye(20), perplexity=5)
    assert jnp.allclose(res, res[:1], atol=0.1)


@pytest.mark.parametrize("perplexity", [1.5, 3])
def test_grid(perplexity: float) -> None:
    """Test that grid neighbors stay closer than other points."""
    data = jnp.array([[row, col] for row in range(5) for col in range(5)])
    res = jaxsne.sne(data, perplexity=perplexity)
    assert jnp.all(jnp.isfinite(res))
    left, right = jnp.triu_indices(25, 1)
    adjacent = metric.euclidean(data[left], data[right]) <= 1.0
    dists = metric.euclidean(res[left], res[right])
    assert jnp.mean(dists[adjacent]) < jnp.mean(dists) / 2


def test_many_duplicates() -> None:
    """Test that more duplicates than the perplexity land together."""
    data = random.normal(random.key(0), (40, 5))
    data = jnp.concatenate([data[:1]] * 20 + [data[20:]], 0)
    res = jaxsne.sne(data, perplexity=10)
    assert jnp.all(jnp.isfinite(res))
    assert jnp.all(res[:20].std(0) < res.std(0) / 10)


def test_low_perplexity() -> None:
    """Test low perplexity on random data."""
    data = random.normal(random.key(0), (30, 30))
    res = jaxsne.sne(data, perplexity=2)
    assert jnp.all(jnp.isfinite(res))
    assert jnp.all(res.std(0) > 0.0)


def test_identical_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that identical rows are all weighted equally."""
    seen: list[Array] = []
    minimize = spo.minimize

    def spy(*args: Any, **kwargs: Any) -> object:
        seen.append(args[2][0])
        return minimize(*args, **kwargs)

    monkeypatch.setattr(spo, "minimize", spy)
    res = jaxsne.sne(jnp.array([[1.0, 2.0, 3.0]] * 12), perplexity=5)
    assert jnp.allclose(res, res[:1])
    (probs,) = seen
    assert jnp.allclose(probs, jnp.array([1 / 66] * 66))


def test_unreachable_perplexity() -> None:
    """Test that a measure that can't reach the perplexity raises a clear error."""
    data = random.normal(random.key(0), (50, 5))
    with pytest.raises(ValueError, match="can't reach perplexity"):
        jaxsne.sne(data, perplexity=2, in_measure=measure.cauchy)


def test_rescaled_duplicates() -> None:
    """Test that rounding in the metric doesn't make duplicates look distinct."""
    data = random.normal(random.key(4), (40, 5))
    copies = data[:1] * jnp.array([[scale] for scale in range(1, 21)])
    data = jnp.concatenate([copies, data[20:]], 0)
    res = jaxsne.sne(data, perplexity=10, in_metric=metric.cosine)
    assert jnp.all(jnp.isfinite(res))
    dists = metric.euclidean(res[None], res[:, None])
    assert jnp.mean(dists[:20, :20].flatten()) < jnp.mean(dists[:20, 20:].flatten())
