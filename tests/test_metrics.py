"""Test that metric functions work as epxected."""

import math

import jax
import pytest
from jax import Array, random
from jax import numpy as jnp

from jaxsne import metric


def test_euclidean_zero_gradient() -> None:
    """Test the euclidean gradient is finite for coincident points."""
    point = jnp.array([0.0, 0.0])

    def dist_to_point(left: Array) -> Array:
        return metric.euclidean(left, point)

    grad = jax.grad(dist_to_point)(point)
    assert jnp.all(jnp.isfinite(grad))
    assert jnp.allclose(grad, point)


def test_euclidean_known() -> None:
    """Test known euclidian distances."""
    left = jnp.array([[3, 4], [3, 4]])
    right = jnp.array([[3, 4], [0, 0]])
    res = metric.euclidean(left, right)
    expected = jnp.array([0, 5])
    assert jnp.allclose(res, expected)


def test_euclidean_shape() -> None:
    """Test euclidean shapes match."""
    key = random.key(0)
    left_key, right_key = random.split(key)
    left = random.normal(left_key, (10, 4, 3))
    right = random.normal(right_key, (1, 4, 3))
    dists = metric.euclidean(left, right)
    assert dists.shape == (10, 4)


def test_cosine_known() -> None:
    """Test known cosine distances."""
    left = jnp.array([[1, 0], [1, 0], [1, 0]])
    right = jnp.array([[1, 0], [0, 1], [-1, 0]])
    res = metric.cosine(left, right)
    expected = jnp.array([0, 1 / 2, 1])
    assert jnp.allclose(res, expected)


def test_cosine_invariant() -> None:
    """Test that normalizing prior to cosine dist doesn't matter."""
    key = random.key(0)
    left_key, right_key = random.split(key)
    left = random.normal(left_key, (10, 4, 3))
    right = random.normal(right_key, (1, 4, 3))
    dists = metric.cosine(left, right)
    assert dists.shape == (10, 4)

    mult_dists = metric.cosine(left * 2, right / 3)
    assert jnp.allclose(dists, mult_dists)


def test_poincare_known() -> None:
    """Test some known poincare distances."""
    left = jnp.array([[0, 1], [0, 1]])  # [0, 1/2]
    right = jnp.array([[0, 0], [0, 1 / 3]])  # [0, 1/4]
    res = metric.poincare(left, right)
    expected = jnp.log(jnp.array([3, 9 / 5]))
    assert jnp.allclose(res, expected)


def test_poncare_shape() -> None:
    """Test poincare shapes match."""
    key = random.key(0)
    left_key, right_key = random.split(key)
    left = random.normal(left_key, (10, 4, 3))
    right = random.normal(right_key, (1, 4, 3))
    dists = metric.poincare(left, right)
    assert dists.shape == (10, 4)


def test_poincare_gradient_at_zero_distance() -> None:
    """Test the poincare gradient is zero for coincident points and at the origin."""
    for point in (jnp.array([0.0, 0.0]), jnp.array([0.3, 0.2])):

        def dist_to_point(left: Array, point: Array = point) -> Array:
            return metric.poincare(left, point)

        assert jnp.allclose(jax.grad(dist_to_point)(point), jnp.array([0.0, 0.0]))


def _poincare_to(left: Array, right: Array) -> Array:
    return metric.poincare(left, right)


@pytest.mark.parametrize(
    "left,right",
    [
        ([3.0], [9.0]),
        ([12468.302734375], [731718.4375]),
        ([24456780.0], [39592.64453125]),
        ([300.0, 400.0], [900.0, 1200.0]),
        ([12000.0, 16000.0], [3000.0, 4000.0]),
    ],
)
def test_poincare_same_side(left: list[float], right: list[float]) -> None:
    """Test distances and gradients along a ray, even far from the origin."""
    # the distance from the origin is log(1 + 2||x||)
    left_norm = math.hypot(*left)
    right_norm = math.hypot(*right)
    expected = math.log((1 + 2 * left_norm) / (1 + 2 * right_norm))
    res = metric.poincare(jnp.array(left), jnp.array(right))
    assert jnp.allclose(res, jnp.array(abs(expected)), rtol=1e-6, atol=0.0)

    slope = math.copysign(2 / (1 + 2 * left_norm), expected)
    expected_grad = jnp.array(left) / left_norm * slope
    grad = jax.grad(_poincare_to)(jnp.array(left), jnp.array(right))
    assert jnp.allclose(grad, expected_grad, rtol=1e-3, atol=0.0)


@pytest.mark.parametrize("point", [[0.003, 0.004], [3.0, 4.0], [626555.7, -519585.7]])
def test_poincare_from_origin(point: list[float]) -> None:
    """Test distances and gradients when only one point is the origin."""
    norm = math.hypot(*point)
    end = jnp.array(point)
    origin = jnp.array([0.0, 0.0])
    expected = jnp.array(math.log1p(2 * norm))
    assert jnp.allclose(metric.poincare(end, origin), expected, rtol=1e-6, atol=0.0)
    assert jnp.allclose(metric.poincare(origin, end), expected, rtol=1e-6, atol=0.0)

    grad = jax.grad(_poincare_to)(end, origin)
    expected_grad = end / norm * (2 / (1 + 2 * norm))
    assert jnp.allclose(grad, expected_grad, rtol=1e-5, atol=0.0)
    # near the origin the metric is twice the euclidean one
    grad = jax.grad(_poincare_to)(origin, end)
    assert jnp.allclose(grad, end / norm * -2.0, rtol=1e-5, atol=0.0)


def test_poincare_symmetric() -> None:
    """Test swapping the points gives the same distance at any scale."""
    left_key, right_key = random.split(random.key(0))
    left = random.normal(left_key, (100, 3))
    right = random.normal(right_key, (100, 3))
    for scale in (1e-6, 1.0, 1e3, 1e6):
        for other in (right, left * 7.0, left * 1.001):
            res = metric.poincare(left * scale, other * scale)
            swapped = metric.poincare(other * scale, left * scale)
            assert jnp.allclose(res, swapped, rtol=1e-6, atol=0.0)
