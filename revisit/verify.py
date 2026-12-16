"""Compare regenerated aggregate statistics with the study's reference tables."""

import csv
from math import isclose, isnan
from pathlib import Path

from .cohort import ROOT, WORK

ID_FIELDS = {
    "ablation": ("时段", "任务", "删除"),
    "prediction/scores": ("site", "condition", "model", "task"),
    "prediction/joint_loss": ("site", "condition", "model"),
    "prediction/by_seed": ("site", "condition", "model", "seed"),
    "prediction/redistribution": ("site", "model"),
    "spline/scores": ("site", "base", "alternative", "task"),
    "spline/joint_loss": ("site", "base", "alternative"),
    "behavior/observed_and_predicted": ("站点", "模型", "指标"),
    "behavior/samples": ("站点", "范围"),
    "behavior/rates": ("站点", "范围", "指标", "档号"),
    "behavior/followup_rates": ("站点", "范围", "指标", "档号"),
    "behavior/contrasts": ("站点", "范围", "指标"),
    "behavior/followup_contrasts": ("站点", "范围", "指标"),
    "behavior/entry_and_order": ("站点", "范围", "指标"),
    "behavior/adjacent_bands": ("站点", "范围", "指标", "较快档"),
    "behavior/later_additions": ("站点",),
    "behavior/sensitivity": ("站点", "范围"),
}


def read_table(folder, table):
    records = {}
    with (Path(folder) / (table + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = tuple(row[c] for c in ID_FIELDS[table])
            if key in records:
                raise ValueError(f"{table}: duplicated key {key}")
            records[key] = row
    if not records:
        raise ValueError(f"Empty table {table}")
    return records


def same(left, right, tol):
    if left == right:
        return True
    try:
        a, b = float(left), float(right)
    except (ValueError, TypeError):
        return False
    return (isnan(a) and isnan(b)) or isclose(a, b, abs_tol=tol, rel_tol=0)


def verify(actual=WORK / "results", reference=ROOT / "results", tol=1e-7):
    total = 0
    errors = []
    for table in ID_FIELDS:
        ref = read_table(reference, table)
        got = read_table(actual, table)
        if ref.keys() != got.keys():
            raise ValueError(f"{table} keys differ: {ref.keys() ^ got.keys()}")
        bad = []
        for key, row in ref.items():
            if row.keys() != got[key].keys():
                raise ValueError(f"{table} columns differ: {row.keys() ^ got[key].keys()}")
            for col, v in row.items():
                if not same(v, got[key][col], tol):
                    bad.append((key, col, v, got[key][col]))
        if bad:
            errors.append(f"{table}: {len(bad)} mismatches, first {bad[0]}")
        total += len(ref)
    if errors:
        raise ValueError("\n".join(errors))
    print(f"Verified {total} rows in {len(ID_FIELDS)} tables (absolute tolerance {tol:g}).")


if __name__ == "__main__":
    verify()
