"""Exact toy model of storage-precision effects during fine-tuning.

Motivated by the abstract of "Less Precision, Less Forgetting"
(arXiv:2612.39602).  This lab does NOT reproduce the authors' system or
numbers.  It defines its own explicit model so the rounding mechanism can
be checked with exact rational arithmetic (``Fraction``, stdlib only):

* A stored weight lives on a grid with spacing ``delta`` (coarse grid =
  low-precision storage such as bf16, fine grid = fp32-like storage).
* Each step computes an update ``u`` in full precision, then the stored
  weight becomes ``round_to_grid(w + u)`` (round-to-nearest, ties to the
  even multiple).  The rounding residual is discarded -- there is no
  master copy -- unless a variant explicitly keeps one.
* Floating-point flavour: spacing grows with magnitude,
  ``delta(w) = 2**(floor(log2|w|) - p)`` for ``p`` mantissa bits, so the
  vanishing threshold is relative: an update moves the weight only when
  ``|u|`` reaches about ``|w| * 2**-(p+1)``.
* "Forgetting" and "learning" are proxied by total realised drift of two
  weight populations receiving small (old-skill) and large (new-skill)
  updates.  This is a mechanism proxy, not a skill metric.
"""

from fractions import Fraction
from math import floor, log2

F = Fraction


def round_to_grid(x, delta):
    """Round Fraction ``x`` to the nearest multiple of ``delta``.

    Ties go to the even multiple (round-half-to-even), matching IEEE
    round-to-nearest-even used by bf16/fp32 storage.
    """
    x = F(x)
    delta = F(delta)
    if delta <= 0:
        raise ValueError("delta must be positive")
    q = x / delta
    lo = q.numerator // q.denominator  # floor
    frac = q - lo
    if frac < F(1, 2):
        n = lo
    elif frac > F(1, 2):
        n = lo + 1
    else:  # exact tie
        n = lo if lo % 2 == 0 else lo + 1
    return n * delta


def spacing(w, mantissa_bits):
    """Floating-point grid spacing at magnitude ``w`` with ``p`` mantissa bits.

    ``delta = 2**(floor(log2|w|) - p)``; ``w == 0`` uses the smallest
    binade in this toy (delta = 2**-p).
    """
    w = F(w)
    if w == 0:
        return F(1, 2 ** mantissa_bits)
    e = floor(log2(abs(float(w))))
    # Correct float log2 at exact powers of two using exact comparisons.
    while F(2) ** (e + 1) <= abs(w):
        e += 1
    while F(2) ** e > abs(w):
        e -= 1
    exp = e - mantissa_bits
    return F(2) ** exp if exp >= 0 else F(1, 2 ** (-exp))


def run_steps(w0, updates, delta=None, mantissa_bits=None, master=False):
    """Apply a sequence of updates to one stored weight.

    Exactly one of ``delta`` (fixed grid) or ``mantissa_bits``
    (floating grid, spacing recomputed from the current stored weight)
    must be given.  With ``master=True`` a full-precision master copy
    accumulates updates and only the read-out is rounded (the classic
    mixed-precision master-weights setup); the returned final value is
    the rounded read-out, and ``moved_steps`` counts read-out changes.
    Returns ``(final_weight, moved_steps, intended_total)``.
    """
    if (delta is None) == (mantissa_bits is None):
        raise ValueError("give exactly one of delta / mantissa_bits")
    w = F(w0)
    intended = F(0)
    moved = 0
    master_w = F(w0)
    prev_readout = w
    for u in updates:
        u = F(u)
        intended += u
        if master:
            master_w += u
            d = F(delta) if delta is not None else spacing(master_w, mantissa_bits)
            readout = round_to_grid(master_w, d)
            if readout != prev_readout:
                moved += 1
            prev_readout = readout
            w = readout
        else:
            d = F(delta) if delta is not None else spacing(w, mantissa_bits)
            new_w = round_to_grid(w + u, d)
            if new_w != w:
                moved += 1
            w = new_w
    return w, moved, intended


def vanishing_share(weights, update, mantissa_bits):
    """Share of weights whose stored value does not move under ``update``.

    Exact census over the given population: a weight is frozen when
    ``round_to_grid(w + u, spacing(w)) == w``.
    """
    weights = [F(w) for w in weights]
    if not weights:
        raise ValueError("empty population")
    u = F(update)
    frozen = 0
    for w in weights:
        if round_to_grid(w + u, spacing(w, mantissa_bits)) == w:
            frozen += 1
    return F(frozen, len(weights))


def drift_population(weights, updates_per_weight, delta=None,
                     mantissa_bits=None, master=False):
    """Total realised drift summed over a population.

    ``updates_per_weight`` is either a single update sequence shared by
    every weight or a list of sequences aligned with ``weights``.
    Returns ``(realised_drift, intended_drift)`` as Fractions.
    """
    weights = [F(w) for w in weights]
    if updates_per_weight and isinstance(updates_per_weight[0], (list, tuple)):
        seqs = updates_per_weight
        if len(seqs) != len(weights):
            raise ValueError("sequence list must align with weights")
    else:
        seqs = [updates_per_weight] * len(weights)
    realised = F(0)
    intended = F(0)
    for w, seq in zip(weights, seqs):
        final, _moved, total = run_steps(
            w, seq, delta=delta, mantissa_bits=mantissa_bits, master=master)
        realised += final - w
        intended += total
    return realised, intended


def stochastic_round_expectation(x, delta):
    """Exact expectation/variance of stochastic rounding to the grid.

    Rounds up with probability equal to the fractional position, so the
    expectation is ``x`` exactly; returns ``(mean, variance)``.
    """
    x = F(x)
    delta = F(delta)
    q = x / delta
    lo = q.numerator // q.denominator
    frac = q - lo
    mean = (1 - frac) * lo * delta + frac * (lo + 1) * delta
    var = (1 - frac) * (lo * delta - mean) ** 2 + frac * ((lo + 1) * delta - mean) ** 2
    return mean, var


def momentum_effective_updates(grads, beta, delta_momentum):
    """SGD-with-momentum where the momentum buffer itself is stored coarse.

    ``m <- round_to_grid(beta*m + g, delta_momentum)`` each step and the
    weight update is ``-m``.  Returns the list of weight updates.
    ``delta_momentum = 0`` means exact (full-precision) buffer storage.
    """
    beta = F(beta)
    m = F(0)
    out = []
    for g in grads:
        m = beta * m + F(g)
        if delta_momentum:
            m = round_to_grid(m, F(delta_momentum))
        out.append(-m)
    return out
