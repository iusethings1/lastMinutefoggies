"""Conservative decision-time prior reweighting, independent of game code."""
import math

import numpy as np


def _kl(new, prior):
    """Full-distribution KL with a stable expansion close to the prior.

    Sum q log(q/p) as sum [q log(q/p) - q + p] plus the mass difference.
    The first sum has nonnegative terms and avoids near-identity cancellation.
    Zero prior entries are excluded by the caller and remain zero throughout.
    """
    delta = new - prior
    near = np.abs(delta) <= .1 * prior
    terms = np.empty_like(new)
    x = delta[near] / prior[near]
    small = np.abs(x) < 1e-4
    f = np.empty_like(x)
    z = x[small]
    f[small] = z*z*(.5 + z*(-1/6 + z*(1/12 + z*(-1/20 + z/30))))
    z = x[~small]
    f[~small] = (1+z)*np.log1p(z)-z
    terms[near] = prior[near]*f
    far = ~near
    positive = far & (new > 0)
    terms[positive] = (new[positive]*(np.log(new[positive])-np.log(prior[positive]))
                       - new[positive]+prior[positive])
    terms[far & (new == 0)] = prior[far & (new == 0)]
    # A positive rounding-level mass difference makes this conservative; a
    # negative difference is not used to hide positive divergence.
    mass_error = math.fsum(float(x) for x in delta)
    return max(0., math.fsum(float(x) for x in terms) + max(0., mass_error))


def kl_reweight(prior, values, max_kl, evaluated=None, *, max_inverse_temperature=None):
    """Return a tilted distribution and JSON-serializable diagnostics.

    The tilt is proportional to ``prior * exp(values / tau)``. When evaluated
    is a boolean mask, only its conditional distribution changes: its original
    total mass and every tail probability are preserved. ``max_kl`` constrains
    FULL-distribution D_KL(new || prior), not conditional-subset KL.

    Inputs are finite, one-dimensional arrays of matching nonzero length;
    prior must sum to one within 1e-12 and contain nonnegative probabilities.
    A finite inverse-temperature cap bounds the effect of small utility gaps.
    Values must be finite even outside the evaluated subset. Arrays are never
    modified. Zero prior support cannot acquire mass. A zero bound, constant
    utility on evaluated positive support, or zero evaluated mass is a no-op.

    ``tau`` is None for a no-op or an unrepresentable temperature, zero for the
    feasible maximizing limit, and positive otherwise. KL includes a tiny
    conservative correction for floating-point mass error. A numerical-limit
    status can return a suboptimal but still bounded tilt for extreme dynamic
    ranges. This function does not establish accuracy of the supplied values.
    """
    if (np.iscomplexobj(prior) or np.iscomplexobj(values)
            or np.iscomplexobj(max_kl) or np.ndim(max_kl) != 0):
        raise ValueError("Expected real arrays and a scalar real KL bound")
    try:
        p = np.array(prior, dtype=np.float64, copy=True)
        v = np.array(values, dtype=np.float64, copy=True)
        bound = float(max_kl)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Expected numeric probabilities, values and KL bound") from error
    if p.ndim != 1 or not len(p) or v.shape != p.shape:
        raise ValueError("Prior and values must be matching nonempty 1D arrays")
    if not np.isfinite(p).all() or np.any(p < 0) or not np.isfinite(v).all():
        raise ValueError("Prior must be finite/nonnegative and values finite")
    if abs(math.fsum(float(x) for x in p)-1.) > 1e-12:
        raise ValueError("Prior must sum to one")
    if not math.isfinite(bound) or bound < 0:
        raise ValueError("KL bound must be finite and nonnegative")
    if max_inverse_temperature is not None:
        max_inverse_temperature = float(max_inverse_temperature)
        if not math.isfinite(max_inverse_temperature) or max_inverse_temperature < 0:
            raise ValueError("Inverse-temperature cap must be finite and nonnegative")
    if evaluated is None:
        mask = np.ones(p.shape, dtype=bool)
    else:
        mask = np.asarray(evaluated)
        if mask.shape != p.shape or mask.dtype.kind != "b":
            raise ValueError("Evaluated must be a boolean mask matching the prior")
    support = mask & (p > 0)
    original = p[support]
    mass = float(original.sum())

    def result(candidate, kl, status, tau=None):
        return candidate, {"kl": float(kl), "max_kl": bound,
                           "tau": tau, "evaluated_mass": mass,
                           "evaluated_support": int(support.sum()), "status": status}

    if bound == 0 or max_inverse_temperature == 0 or not len(original) or np.all(v[support] == v[support][0]):
        return result(p, 0., "unchanged")

    def assemble(conditional):
        changed = mass*conditional
        # Only an evaluated positive-prior entry may absorb rounding error.
        largest = int(changed.argmax())
        changed[largest] += mass-float(changed.sum())
        candidate = p.copy()
        candidate[support] = changed
        return candidate, _kl(changed, original)

    utilities = v[support]
    if max_inverse_temperature is not None:
        with np.errstate(over="ignore", under="ignore"):
            centered = utilities - utilities.max()
            if not np.isfinite(centered).all():
                centered = (utilities/2 - utilities.max()/2) * max_inverse_temperature * 2
            else:
                centered *= max_inverse_temperature
            logits = np.log(original) + centered
            weights = np.exp(logits-logits.max())
        capped, capped_kl = assemble(weights/weights.sum())
        if capped_kl <= bound:
            tau = 1/max_inverse_temperature
            return result(capped, capped_kl, "temperature_cap", tau if math.isfinite(tau) else None)
    maximizers = utilities == utilities.max()
    conditional_limit = np.zeros_like(original)
    conditional_limit[maximizers] = original[maximizers]/original[maximizers].sum()
    limit, limit_kl = assemble(conditional_limit)
    if limit_kl <= bound:
        return result(limit, limit_kl, "maximizing_limit", 0.)

    # Center before exponentiation; halve first only when subtraction would
    # overflow (e.g. utilities -1e308 and +1e308). Scaling leaves the family of
    # exponential tilts unchanged and keeps ordinary bisection well-conditioned.
    with np.errstate(over="ignore"):
        centered = utilities-utilities.max()
    halved = not np.isfinite(centered).all()
    if halved:
        centered = utilities/2-utilities.max()/2
    scale = float(-centered.min())
    centered /= scale
    log_prior = np.log(original)-math.log(mass)

    def tilt(beta):
        with np.errstate(over="ignore", under="ignore"):
            logits = log_prior+beta*centered
            weights = np.exp(logits-logits.max())
        return assemble(weights/weights.sum())

    low, high = 0., 1.
    best, best_kl = p, 0.
    while True:
        candidate, kl = tilt(high)
        if kl > bound:
            break
        low, best, best_kl = high, candidate, kl
        if high >= np.finfo(np.float64).max/2:
            return result(best, best_kl, "numerical_limit")
        high *= 2
    for _ in range(100):
        middle = low+(high-low)/2
        if middle == low or middle == high:
            break
        candidate, kl = tilt(middle)
        if kl <= bound:
            low, best, best_kl = middle, candidate, kl
        else:
            high = middle
    if low == 0:
        return result(p, 0., "unchanged")
    tau = scale/low
    if halved:
        tau *= 2
    tau = float(tau) if math.isfinite(tau) and tau > 0 else None
    return result(best, best_kl, "bounded_tilt", tau)
