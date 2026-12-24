"""Benchmark tables for precisionforget-lab (exact Fractions, stdlib only).

Run:  python3 -m benchmarks.bench
"""

from fractions import Fraction as F

from precisionforget.core import (
    drift_population,
    momentum_effective_updates,
    round_to_grid,
    run_steps,
    spacing,
    stochastic_round_expectation,
    vanishing_share,
)


def dec(x, digits=4):
    return f"{float(x):.{digits}f}"


def table_threshold():
    print("== 1. Vanishing threshold: delta=1, w0=0, 100 steps of constant u ==")
    print(f"{'u':>8} {'intended':>9} {'stored':>7} {'moved':>6} {'master':>7}")
    for u in [F(1, 10), F(1, 4), F(2, 5), F(1, 2), F(3, 5), F(1), F(3, 2)]:
        final, moved, intended = run_steps(0, [u] * 100, delta=1)
        master, _, _ = run_steps(0, [u] * 100, delta=1, master=True)
        print(f"{str(u):>8} {str(intended):>9} {str(final):>7} {moved:>6} {str(master):>7}")


def table_tie_parity():
    print("\n== 2. Tie-to-even parity trap: delta=1, u=1/2, 10 steps ==")
    for w0 in [0, 1, 2, 3]:
        final, moved, intended = run_steps(w0, [F(1, 2)] * 10, delta=1)
        print(f"w0={w0} intended +{intended}  final={final}  moved_steps={moved}")


def table_floating_census():
    print("\n== 3. Floating grid census: weights 2^k, k=-4..8 (13 weights) ==")
    weights = [F(2) ** k for k in range(-4, 9)]
    for p in [7, 23]:
        for u in [F(1, 1000), F(1, 100), F(1, 10)]:
            share = vanishing_share(weights, u, p)
            print(f"mantissa p={p:>2}  u={str(u):>7}  frozen share={share} ({dec(share)})")
    print("-- relative update u = c*|w|, bf16-like p=7 --")
    for c in [F(1, 1000), F(1, 256), F(1, 128), F(1, 100)]:
        frozen = sum(
            1 for w in weights
            if round_to_grid(w + c * w, spacing(w, 7)) == w)
        print(f"c={str(c):>7}  frozen={frozen}/13")


def table_old_new_lr():
    print("\n== 4. Old-skill drift vs new-skill drift, LR scale lambda ==")
    print("64 weights at 1.0, 200 steps; old update lambda/1000, "
          "new update lambda/50 (per weight)")
    weights = [F(1)] * 64
    print(f"{'lambda':>7} {'bf16 old':>9} {'bf16 new':>9} "
          f"{'fp32 old':>9} {'fp32 new':>9}")
    for lam in [F(1, 4), F(1, 2), F(1), F(2), F(4), F(8)]:
        cells = []
        for p in [7, 23]:
            old, _ = drift_population(weights, [lam * F(1, 1000)] * 200,
                                      mantissa_bits=p)
            new, _ = drift_population(weights, [lam * F(1, 50)] * 200,
                                      mantissa_bits=p)
            cells += [old / 64, new / 64]
        print(f"{str(lam):>7} " + " ".join(f"{dec(c):>9}" for c in cells))


def table_algorithm_reversal():
    print("\n== 5. Algorithm reversal: many small vs few large updates ==")
    print("A: 1000 steps x 11/1000 (intended 11);  B: 10 steps x 1 (intended 10)")
    for delta in [F(1, 8), F(1, 1024)]:
        a, _, _ = run_steps(0, [F(11, 1000)] * 1000, delta=delta)
        b, _, _ = run_steps(0, [F(1)] * 10, delta=delta)
        print(f"delta={str(delta):>7}  A final={a} ({dec(a)})  B final={b}")


def table_momentum_storage():
    print("\n== 6. Momentum buffer storage: beta=9/10, g=1/100, 50 steps ==")
    grads = [F(1, 100)] * 50
    for dm in [0, F(1, 100), F(1, 20), F(1, 10)]:
        ups = momentum_effective_updates(grads, F(9, 10), dm)
        label = "exact" if dm == 0 else str(dm)
        print(f"delta_m={label:>7}  last update={dec(ups[-1])}  "
              f"total drift={dec(sum(ups))}")


def table_gradient_storage():
    print("\n== 7. Gradient storage rounding: delta_g=1/10 ==")
    for g in [F(3, 100), F(6, 100), F(14, 100), F(16, 100)]:
        print(f"g={str(g):>7}  stored={round_to_grid(g, F(1, 10))}")


def table_stochastic():
    print("\n== 8. Stochastic rounding (exact mean/variance), delta=1 ==")
    for x in [F(1, 10), F(2, 5), F(1, 2)]:
        mean, var = stochastic_round_expectation(x, 1)
        print(f"x={str(x):>5}  mean={mean}  variance={var} ({dec(var)})")
    print("deterministic rounding of the same x from w0=0 freezes at 0 "
          "for every x <= 1/2, forever.")


def table_alternating():
    print("\n== 9. Alternating-sign updates: +u/-u pairs, 100 pairs ==")
    for u in [F(2, 5), F(3, 5)]:
        seq = [u, -u] * 100
        final, moved, intended = run_steps(0, seq, delta=1)
        print(f"u={u}  intended={intended}  final={final}  moved_steps={moved}")


if __name__ == "__main__":
    table_threshold()
    table_tie_parity()
    table_floating_census()
    table_old_new_lr()
    table_algorithm_reversal()
    table_momentum_storage()
    table_gradient_storage()
    table_stochastic()
    table_alternating()
