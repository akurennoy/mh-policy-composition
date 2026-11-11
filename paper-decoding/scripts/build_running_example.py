"""Generate the exact four-response example and its TikZ budget curves."""

import csv
import math
from decimal import Decimal, localcontext
from fractions import Fraction as F
from pathlib import Path


def binary_kl(mass):
    with localcontext() as context:
        context.prec = 60
        p = Decimal(mass.numerator) / Decimal(mass.denominator)
        return p * (2 * p).ln() + (1 - p) * (2 * (1 - p)).ln()


def plot_point(budget, divergence):
    # Data coordinates (M, -log10 KL). method-overview.tex owns the axis
    # transform, so curves, ticks and gridlines cannot drift apart.
    return f"({budget},{-math.log10(float(divergence)):.6f})"


def build(output_dir):
    output_dir = Path(output_dir)
    proposal, weight = F(3, 8), F(3, 5)
    rows = []
    for budget in range(1, 10):
        mh = (1 - F(1, 4) ** budget) / 2
        sir = sum(
            math.comb(budget, k) * proposal**k * (1 - proposal)**(budget - k)
            * k / (k + (budget - k) * weight)
            for k in range(1, budget + 1)
        )
        rows.append({
            "M": budget,
            "mh_agreement": str(mh),
            "sir_agreement": str(sir),
            "kl_mh": str(binary_kl(mh)),
            "kl_sir": str(binary_kl(sir)),
        })
    with (output_dir / "method-overview-values.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    commands = []
    for method in ("sir", "mh"):
        points = [plot_point(row["M"], row[f"kl_{method}"]) for row in rows]
        assert points[0] == plot_point(1, rows[0]["kl_mh"])
        commands.append(rf"\draw[{method}curve] " + " -- ".join(points) + ";")
        commands.extend(rf"\path[{method}mark] {point} circle[radius=\markradius];"
                        for point in points[1:])
    # At M = 1 both methods return the local decoder's draw; the figure marks it once.
    commands.append(rf"\coordinate (start) at {plot_point(1, rows[0]['kl_mh'])};")
    (output_dir / "method-overview-curves.tex").write_text("\n".join(commands) + "\n")
    return rows


if __name__ == "__main__":
    build(Path(__file__).resolve().parent.parent / "figures")
