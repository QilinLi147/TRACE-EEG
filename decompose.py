"""Decompose Table S14 from aggregate counts. No participant data are used."""

import argparse
import csv
from pathlib import Path


def indexed(path, *fields):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    records = {tuple(row[f] for f in fields): row for row in rows}
    if len(records) != len(rows):
        raise ValueError(f"Duplicate keys in {path.name}")
    return records


def counts(row, prefix=""):
    return tuple(int(row[prefix + x]) for x in ["R", "H", "A", "L"])


def decompose(folder):
    d = indexed(folder / "direction.csv", "scene", "method")
    s = indexed(folder / "scores.csv", "scene", "method", "rule")
    if len(d) != 15 or len(s) != 45:
        raise ValueError(
            "Expected five transfers, three attribution methods and all selection rules"
        )
    for (scene, method), row in d.items():
        n, correct = int(row["n"]), int(row["correct"])
        if any(int(row[x]) != n for x in ["both", "forecast_two", "decision_two"]):
            raise ValueError("Observed 2:1 allocation is required for this decomposition")
        mag, fixed, forecast = [s[scene, method, rule] for rule in ("mag", "fixed", "prob")]
        if any(int(z["n"]) != n or int(z["terms"]) != 3 * n for z in [mag, fixed, forecast]):
            raise ValueError("Denominator mismatch")
        if counts(forecast) != counts(row, "forecast_"):
            raise ValueError("Forecast counts disagree")
        rm, hm, am, lm = counts(mag)
        rf, hf, af, lf = counts(fixed)
        rd, hd, ad, ld = counts(row, "decision_")
        r, h, a, lost = counts(forecast)
        if not (am == af and ad == a == n + correct):
            raise ValueError("Early alignment counts mismatch")
        for R, H, A, L in [(rm, hm, am, lm), (rf, hf, af, lf), (rd, hd, ad, ld), (r, h, a, lost)]:
            if not (0 <= H == A - L <= R <= 3 * n and 0 <= L <= 3 * n - R):
                raise ValueError("Invalid counts")
        yield dict(
            scene=scene,
            method=method,
            n=n,
            correct=correct,
            total=3 * n,
            H_magnitude=hm,
            H_fixed=hf,
            H_direction=hd,
            H_forecast=h,
            H_gain=h - hm,
            early_alignment_change=a - am,
            aligned_loss_reduction=lm - lost,
            direction_minus_magnitude=hd - hm,
            forecast_minus_direction=h - hd,
            R_forecast=r,
            aligned_recur=h,
            aligned_selected=a,
            opposed_to_diagnosis_recur=r - h,
            opposed_to_diagnosis_selected=3 * n - a,
            H3_percent=round(100 * h / (3 * n), 4),
            conditional_ceiling_percent=round(100 * a / (3 * n), 4),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("selection_folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    results = list(decompose(args.selection_folder))
    with args.output.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
