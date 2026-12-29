from collections.abc import Callable
from typing import TypeAlias

import jax
from jax import Array
from jax import numpy as jnp

Metric: TypeAlias = Callable[[Array, Array], Array]


def _sqrt(vals: Array) -> Array:
    """Compute the square root with a zero gradient at zero."""
    # double where so sqrt's subgradient stays finite
    positive = vals > 0.0
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, vals, 1.0)), 0.0)


def _norm(vecs: Array) -> Array:
    """Compute the l2 norm with a zero gradient at the origin."""
    return _sqrt(jnp.sum(vecs**2, -1))


@jax.jit
def euclidean(left: Array, right: Array) -> Array:
    """Compute the euclidian distance."""
    return _norm(left - right)


@jax.jit
def cosine(left: Array, right: Array) -> Array:
    """Compute the cosine distance.

    Before computing the distance, the points are projected onto the l2-ball.
    It's normalized to be in [0, 1]
    """
    # first project onto the ball
    left_norm = left / jnp.linalg.norm(left, 2, -1)[..., None]
    right_norm = right / jnp.linalg.norm(right, 2, -1)[..., None]
    # then compute
    return 1 / 2 - (left_norm[..., None, :] @ right_norm[..., None])[..., 0, 0] / 2


@jax.jit
def poincare(left: Array, right: Array) -> Array:
    """Compute the hyperbolic distance.

    This metric is a two stage process. First, points are projected onto the
    poincare disk with `u = x / (1 + ||x||)`. Then the standard poincare distance is
    used on those points.

    If data already exists on the poincare-disk, then you need to project it
    onto the plane with `u = x / (1 - ||x||)` before using this metric on it.
    """
    left_norm = _norm(left)
    right_norm = _norm(right)
    # with a = ||x|| >= b = ||y||, the projections' difference times (1 + a)(1 + b) has
    # squared length (a - b)^2 + (b / a)(1 + a)(1 + b)||(b(x - y) - (a - b)y) / b||^2;
    # the parts are separate so rounding in the direction can't swamp the norms
    diff = left - right
    total = left_norm + right_norm
    norm_diff = jnp.sum(diff * (left + right), -1) / jnp.where(total > 0.0, total, 1.0)
    left_far = left_norm > right_norm
    far_norm = jnp.where(left_far, left_norm, right_norm)
    near_norm = jnp.where(left_far, right_norm, left_norm)
    near = jnp.where(left_far[..., None], right, left)
    away = near_norm > 0.0
    turn = near_norm[..., None] * diff - norm_diff[..., None] * near
    turn = turn / jnp.where(away, near_norm, 1.0)[..., None]
    ratio = near_norm / jnp.where(far_norm > 0.0, far_norm, 1.0)
    # at the origin the direction is undefined, but this has the same gradient
    turn_sq = jnp.where(
        away, ratio * jnp.sum(turn**2, -1), -2.0 * jnp.sum(left * right, -1)
    )
    # arcsinh form of the usual arccosh(1 + delta), whose gradient is infinite at
    # zero distance, using 1 - ||u||^2 = (1 + 2||x||) / (1 + ||x||)^2
    left_scale = 1.0 + 2.0 * left_norm
    right_scale = 1.0 + 2.0 * right_norm
    sinh_sq = norm_diff**2 / left_scale / right_scale + turn_sq * (
        (1.0 + left_norm) / left_scale * ((1.0 + right_norm) / right_scale)
    )
    return 2.0 * jnp.arcsinh(_sqrt(sinh_sq))
