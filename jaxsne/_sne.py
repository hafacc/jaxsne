from functools import partial

import jax
import numpy as np
from jax import Array, lax, random
from jax import nn as jnn
from jax import numpy as jnp
from jax.scipy import special as jss
from scipy import optimize as spo

from . import _utils as utils
from .measure import Measure, cauchy, gaussian, laplace
from .metric import Metric, euclidean

# past this multiplier the weights have settled: gaussian and laplace leave mass only
# on points tied for the nearest, but cauchy tends to 1 / x^2 and stays spread out
_MAX_MULT = 2.0**60

# distances within this many float steps of each other can't be told apart
_TIE_STEPS = 8

# relative error in perplexity past which the measure counts as unable to reach it
_PERP_SLACK = 0.01


def _log_masses(dists: Array, mult: Array | float, measure: Measure) -> Array:
    """Compute the log of each point's mass, up to a shared constant."""
    # relative to the nearest point, so that its mass can't underflow
    nearest = jnp.min(dists)
    gaps = (dists - nearest) * mult
    if measure is gaussian:
        return -gaps * ((dists + nearest) * mult)
    elif measure is laplace:
        return -gaps
    else:
        return jnp.log(measure(dists * mult))


@partial(jax.vmap, in_axes=[0, None, None, None])
def _fit_probs(dists: Array, target: float, measure: Measure, tol: float) -> Array:
    """Find the probabilities with negative entropy closest to the target."""
    # jit can keep subnormal masses that are zero outside it, so stay above them
    floor = jnp.log(jnp.finfo(dists.dtype).tiny) + 1.0

    @jax.jit
    def ent(mult: Array | float) -> Array:
        logits = _log_masses(dists, mult, measure)
        probs = jnn.softmax(logits)
        # infinite once all mass vanishes, so that the searches back off
        some_mass = jnp.max(logits) > floor
        return jnp.where(some_mass, jss.xlogy(probs, probs).sum(), jnp.inf)

    def _less() -> tuple[float, float]:
        upper = lax.while_loop(
            lambda upper: (ent(upper) < target) & (upper < _MAX_MULT),
            lambda upper: upper * 2.0,
            2.0,
        )
        return upper / 2.0, upper

    def _more() -> tuple[float, float]:
        lower = lax.while_loop(
            # rounding can keep even uniform probabilities above the target
            lambda lower: (ent(lower) > target) & (lower > 1.0 / _MAX_MULT),
            lambda lower: lower / 2.0,
            0.5,
        )
        return lower, lower * 2.0

    def _bisect_cond(dat: tuple[float, Array, float, float]) -> Array:
        _, err, lower, upper = dat
        mid = lower + (upper - lower) / 2.0
        # the target can be out of reach, so stop once floats can't split further
        return (err > tol) & (lower < mid) & (mid < upper)

    def _bisect_body(
        dat: tuple[float, Array, float, float],
    ) -> tuple[float, Array, float, float]:
        best, best_err, lower, upper = dat
        mid = lower + (upper - lower) / 2.0
        val = ent(mid)
        err = jnp.abs(val - target)
        best, best_err = lax.cond(
            err <= best_err, lambda: (mid, err), lambda: (best, best_err)
        )
        return lax.cond(
            val > target,
            lambda: (best, best_err, lower, mid),
            lambda: (best, best_err, mid, upper),
        )

    lower, upper = lax.cond(ent(1.0) < target, _less, _more)
    mult, *_ = lax.while_loop(
        _bisect_cond, _bisect_body, (lower, jnp.abs(ent(lower) - target), lower, upper)
    )
    return jnn.softmax(_log_masses(dists, mult, measure))


@partial(jax.jit, static_argnames=["metric", "measure", "num", "dim"])
def _fun(  # noqa: PLR0913, PLR0917
    x: Array,
    p: Array,
    scale: float,
    metric: Metric,
    measure: Measure,
    num: int,
    dim: int,
) -> Array:
    points = x.reshape(num, dim)
    xi, yi = jnp.triu_indices(num, 1)
    dists = metric(points[xi], points[yi]) * scale
    q = measure(dists)
    # we omit p.sum() since it's one
    return jnp.log(q.sum()) - p @ jnp.log(q)


ZERO_KEY = random.key(0)


def sne(  # noqa: PLR0913
    data: Array,
    n_components: int = 2,
    *,
    perplexity: float = 30,
    in_metric: Metric = euclidean,
    in_measure: Measure = gaussian,
    out_metric: Metric = euclidean,
    out_measure: Measure = cauchy,
    out_scale: float | None = None,
    max_iter: int = 10024,
    key: Array = ZERO_KEY,
    ptol: float = 1e-6,
    gtol: float = 1e-6,
    xtol: float = 1e-6,
) -> Array:
    """Reduce dimension using Stochastic Neighbor Embeddings.

    The default implementation of this performs exact tSNE, but alternate metric
    spaces and distributions can be passed in to perform other variants. Custom
    metric and distribution functions must be jax jit-able.

    Parameters
    ----------
    data : (n, d)
        The input data in "high dimensional" d space.
    n_components : The dimension of the space to reduce to.
    perplexity : This is effectively a smoothing parameter that should be
        adjusted to gain the insights desired. A recommended range is [20, 50].
        A point with more equally near neighbors than this weights them equally.
    in_metric : The metric space of data.
        (t-SNE = euclidian, vMF-SNE = cosine)
    in_measure : The distribution to use over the input metric space.
        (t-SNE = gaussian, vMF-SNE = laplace)
    out_metric : The desired metric space of the output. See information in the
        metrics for you might want to scale these.
        (t-SNE = euclidian, vMF-SNE = cosine)
    out_measure : The distribution for matching the output metrics.
        (t-SNE = cauchy, vMF-SNE = laplace)
    out_scale : It can be beneficial to scale the output metric space to help
        with alignment.  This is especially import in more fixed spaces like
        cosine and poincare, and matters less for euclidian out_metric.
    max_iter : The maximum number of iterations used to optimize the result.
        This can be adjusted if the optimization is failing for that reason and
        you're willing to wait longer.
    key : The key (seed) used for random projection if necessary to initialize
        the result data. If you're in this regime and want to try different
        initializations you can pass `key=jax.random.key(seed)`
    ptol : Tolerance used for perplexity matching the input.
    gtol : Tolerance used for terminating optimization from gradient norm.
    xtol : Tolerance used for terminating optimization from trust region size.

    Returns
    -------
    result : (n, n_components)
        The resulting data projected into n_components dimensions.

    Raises
    ------
    ValueError
        If perplexity is below one or above n - 1, or if in_measure can't reach
        it on this data. Heavy-tailed measures like cauchy always leave weight on
        far points, and custom ones can round to zero everywhere before reaching a
        low perplexity; use a higher perplexity or another in_measure.

    Remarks
    -------
    Due to the flexibility of this method, it's not as readily amenable to the
    improvements of the Barnes-Hut approximation. As a gneral rule it is also
    alsower than the scikit-learn's TSNE in exact mode, so only use this if want
    alternate metric spaces or distributions.
    """
    num, _ = data.shape
    if perplexity < 1:
        raise ValueError(f"perplexity ({perplexity}) must be at least one")
    if perplexity > num - 1:
        raise ValueError(
            f"perplexity ({perplexity}) must be at most the number of points "
            f"minus one ({num - 1}); the entropy proxy is bounded below by "
            "-log(num - 1), so a larger perplexity has an unreachable target "
            "and produces all-NaN probabilities"
        )
    if out_scale is None:
        out_scale = num / perplexity

    # compute all pairwise distances
    all_dists = in_metric(data[None], data[:, None])
    # this is a proxy for a starting multiplier
    means = jnp.mean(all_dists, 1)[:, None]
    all_dists = all_dists / jnp.where(means > 0.0, means, 1.0)
    all_dists = jnp.fill_diagonal(all_dists, jnp.inf, inplace=False)
    # rounding shouldn't pick which of several equally near points gets the weight, and
    # some metrics give duplicates a tiny distance of either sign
    steps = _TIE_STEPS * jnp.finfo(all_dists.dtype).eps
    all_dists = jnp.where(jnp.abs(all_dists) <= steps, 0.0, all_dists)
    nearest = jnp.min(all_dists, 1)[:, None]
    tied = all_dists <= nearest * (1.0 + steps)
    all_dists = jnp.where(tied, nearest, all_dists)

    # find the optimal distribution for perplexity
    probs = _fit_probs(all_dists, -np.log(perplexity), in_measure, ptol)
    # points tied for the nearest can't be told apart, so they bound the perplexity
    closest = jnp.log(jnp.maximum(tied.sum(1), perplexity))
    miss = jnp.abs(jss.xlogy(probs, probs).sum(1) + closest)
    if jnp.any(miss > max(_PERP_SLACK, 2.0 * ptol)):
        raise ValueError(
            f"in_measure can't reach perplexity ({perplexity}) on this data; use a "
            "higher perplexity or another in_measure"
        )
    xi, yi = jnp.triu_indices(num, 1)
    ps = probs[xi, yi] + probs[yi, xi]
    ps = ps / ps.sum()

    init = utils.init(data, n_components, key)
    res = spo.minimize(
        _fun,  # type: ignore
        init.flatten(),
        (ps, out_scale, out_metric, out_measure, num, n_components),
        jac=jax.grad(_fun),  # type: ignore
        method="trust-constr",
        options={"maxiter": max_iter, "gtol": gtol, "xtol": xtol},
    )
    if not res.success:  # pragma: no cover
        raise RuntimeError(f"optimization failed with: {res.message}")
    return jnp.array(res.x.reshape(num, n_components))
