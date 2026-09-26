"""Exact checks of the finite examples quoted in the appendix.

Covers the proposal-initialization counterexample for multiple-try blocks, the
soft best-of-M rates on the binary example of Verdun et al. (2025), and the
weight-dependent stopping example. Uses only the standard library.
"""

import decimal
from fractions import Fraction as F
from math import comb

decimal.getcontext().prec = 80
D = decimal.Decimal


def normalize(values):
    total = sum(values)
    return [value / total for value in values]


def mh_kernel(q, rho):
    n = len(q)
    kernel = [[F(0)] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                kernel[i][j] = q[j] * min(F(1), rho[j] / rho[i])
        kernel[i][i] = 1 - sum(kernel[i][j] for j in range(n) if j != i)
    return kernel


def multiple_try_kernel(q, rho, p, z):
    """Two-proposal recycled-trial kernel A_2 from its closed form."""
    n = len(q)

    def psi(t):
        return 2 * z * sum(qj / (t + rj) for qj, rj in zip(q, rho))

    kernel = [[F(0)] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                kernel[i][j] = p[j] * psi(max(rho[i], rho[j]))
        kernel[i][i] = 1 - sum(kernel[i][j] for j in range(n) if j != i)
    return kernel


def step(law, kernel):
    return [sum(law[i] * kernel[i][j] for i in range(len(law))) for j in range(len(law))]


def check_block_counterexample():
    q = [F(37, 100), F(3, 40), F(111, 200)]
    rho = [F(1, 40), F(5, 8), F(3551, 4440)]
    mu = [F(0), F(1, 10), F(9, 10)]
    z = sum(a * b for a, b in zip(q, rho))
    p = [a * b / z for a, b in zip(q, rho)]
    assert z == F(1, 2) and p == [F(37, 2000), F(3, 32), F(3551, 4000)]
    after_block = step(mu, multiple_try_kernel(q, rho, p, z))
    kernel = mh_kernel(q, rho)
    after_mh = step(step(mu, kernel), kernel)
    t = max(a / b for a, b in zip(after_block, p))

    def hockey_stick(law):
        return sum(pb * max(F(0), a / pb - t) for a, pb in zip(law, p))

    assert t == F(4205567602224866, 4177356950609375)
    assert hockey_stick(after_block) == 0
    assert hockey_stick(after_mh) == F(262811864566122483, 29667589063227781250000)
    return f"multiple-try counterexample: t = {t}, D_t(mu K^2 || p) = {hockey_stick(after_mh)}"


def binary_kl(a, b):
    return a * (a / b).ln() + (1 - a) * ((1 - a) / (1 - b)).ln()


def check_soft_best_of_m():
    """Binary example of Verdun et al. with p = 1/2 and exp(1/lambda) = 2."""
    target = F(2, 3)
    lines = []
    for budget in (10, 100, 1000):
        s = sum(F(comb(budget, k), 2 ** budget) * F(2 * k, budget + k) for k in range(budget + 1))
        s_dec, t_dec = D(s.numerator) / D(s.denominator), D(2) / D(3)
        forward = binary_kl(t_dec, s_dec)
        reverse = binary_kl(s_dec, t_dec)
        total_variation = abs(s_dec - t_dec)
        scaled = budget * budget * forward
        assert abs(scaled - D(4) / D(81)) < D(4) / D(81) / budget * 5
        assert abs(budget * budget * reverse - D(4) / D(81)) < D(4) / D(81) / budget * 10
        assert abs(budget * total_variation - D(4) / D(27)) < D(4) / D(27) / budget * 5
        lines.append(f"M={budget}: M*KL(p||S_M)={float(budget * forward):.4g}, "
                     f"M^2*KL(p||S_M)={float(scaled):.6f}, M*TV={float(budget * total_variation):.6f}")
    return "soft best-of-M, 4/81 = 0.049383 and 4/27 = 0.148148:\n  " + "\n  ".join(lines)


def check_stopping_example():
    q, rho = [F(1, 2), F(1, 2)], [F(1, 2), F(1)]
    p = normalize([a * b for a, b in zip(q, rho)])
    low = q[0] + q[1] * q[0] * min(F(1), rho[0] / rho[1])
    assert p == [F(1, 3), F(2, 3)] and low == F(5, 8)
    assert abs(low - p[0]) > abs(q[0] - p[0])
    return "weight-dependent stopping returns (5/8, 3/8), farther from p = (1/3, 2/3) than q"


def main():
    for check in (check_block_counterexample, check_soft_best_of_m, check_stopping_example):
        print(f"Passed: {check()}")


if __name__ == "__main__":
    main()
