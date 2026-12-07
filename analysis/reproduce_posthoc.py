"""Reproduce the post hoc analyses reported in Sections 5.2 and 6.4 of the manuscript.

Reads only the public CSV tables under `supplementary_data/study2/`:
  1. Material B at 2000 s (beyond both training maxima, 113.8 s and 1138 s):
     per-seed median error ratios (rescaled Fx_B / unscaled Fx_A), paired seed wins
     (out of 5), and descriptive per-skeleton paired wins (out of 40 per N, 200 total).
  2. Material A rank-correlation sensitivity checks (S2_R3_UNITS.csv):
     modified Spearman rho (infinite mismatch assigned rank n = 75, other ties averaged),
     ordinary average-tie Spearman rho, within-RNO modified Spearman rho, and
     hybrid infinite-mismatch counts.

All outputs here are descriptive post hoc checks and do not alter any pre-registered
decision category.
"""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median
from scipy.stats import pearsonr, rankdata

REPO = Path(__file__).resolve().parents[1]
STUDY2_DIR = REPO / "supplementary_data" / "study2"


def load_csv(name):
    path = STUDY2_DIR / name
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def modified_spearman(ds, es, highest_for_inf=True):
    ranks_d = rankdata(ds, method="average")
    if highest_for_inf:
        n = len(ds)
        for i, val in enumerate(ds):
            if val == float("inf"):
                ranks_d[i] = float(n)
    ranks_e = rankdata(es, method="average")
    if len(set(ranks_d)) <= 1 or len(set(ranks_e)) <= 1:
        return None
    return float(pearsonr(ranks_d, ranks_e)[0])


def run_2000s_posthoc():
    rows = load_csv("S2_ERRORS.csv")
    by_unit = defaultdict(dict)
    for row in rows:
        if row["card"] == "B" and row["family"] in ("Fx_A", "Fx_B") and float(row["UT"]) == 2000.0:
            assert row["status"] == "OK", f"Unexpected non-OK status: {row}"
            key = (row["model"], int(row["N"]), row["family"], int(row["seed"]))
            by_unit[key][int(row["skeleton"])] = float(row["e"])

    print("=== Post hoc 1: Material B at 2000 s (rescaled Fx_B vs unscaled Fx_A) ===")
    print("Model |  N | Ratio (seed med.) | Paired seeds | Path-seed pairs (descriptive)")
    print("------+----+-------------------+--------------+------------------------------")
    for model in ("GRU", "RNO"):
        total_seed_wins = 0
        total_path_wins = 0
        for n in (4, 8, 16, 32, 64):
            seeds = range(30, 35)
            med_b, med_a = [], []
            path_wins = 0
            for s in seeds:
                eb = by_unit[(model, n, "Fx_B", s)]
                ea = by_unit[(model, n, "Fx_A", s)]
                assert len(eb) == len(ea) == 8
                med_b.append(median(eb.values()))
                med_a.append(median(ea.values()))
                path_wins += sum(eb[k] < ea[k] for k in range(8))
            ratio = median(med_b) / median(med_a)
            seed_wins = sum(b < a for b, a in zip(med_b, med_a))
            total_seed_wins += seed_wins
            total_path_wins += path_wins
            print(f"{model:5s} | {n:2d} | {ratio:17.5f} | {seed_wins:9d}/5  | {path_wins:2d}/40")
        print(f"{model:5s} | ALL| {'':17s} | {total_seed_wins:8d}/25  | {total_path_wins:3d}/200")


def run_spearman_posthoc():
    rows = load_csv("S2_R3_UNITS.csv")
    print("\n=== Post hoc 2: Study 2 Material A rank-correlation checks (S2_R3_UNITS.csv) ===")
    print("Skeleton | Inf/75 | Modified rho | Ordinary rho | RNO-only rho | Hybrid-only rho")
    print("---------+--------+--------------+--------------+--------------+----------------")
    hybrid_inf = 0
    hybrid_total = 0
    rno_pos = 0
    rno_zero = 0
    hybrid_undef = 0
    for skel in range(8):
        grp = [r for r in rows if int(r["skeleton"]) == skel]
        assert len(grp) == 75
        ds = [float(r["D"]) for r in grp]
        es = [float(r["e"]) for r in grp]
        inf_cnt = sum(d == float("inf") for d in ds)
        rho_mod = modified_spearman(ds, es, highest_for_inf=True)
        rho_ord = modified_spearman(ds, es, highest_for_inf=False)

        rno_grp = [r for r in grp if r["model"] == "RNO"]
        rho_rno = modified_spearman([float(r["D"]) for r in rno_grp],
                                    [float(r["e"]) for r in rno_grp], highest_for_inf=True)
        if rho_rno is not None:
            if abs(rho_rno) < 1e-12:
                rno_zero += 1
            elif rho_rno > 0:
                rno_pos += 1

        hyb_grp = [r for r in grp if r["model"] == "e2"]
        hybrid_total += len(hyb_grp)
        hybrid_inf += sum(float(r["D"]) == float("inf") for r in hyb_grp)
        rho_hyb = modified_spearman([float(r["D"]) for r in hyb_grp],
                                    [float(r["e"]) for r in hyb_grp], highest_for_inf=True)
        if rho_hyb is None:
            hybrid_undef += 1

        rno_str = "undefined" if rho_rno is None else f"{rho_rno:12.6f}"
        hyb_str = "undefined" if rho_hyb is None else f"{rho_hyb:15.6f}"
        print(f"{skel:8d} | {inf_cnt:3d}/75 | {rho_mod:12.6f} | {rho_ord:12.6f} | {rno_str:>12s} | {hyb_str:>15s}")

    print(f"\nSummary: RNO-only positive={rno_pos}/8, zero={rno_zero}/8; "
          f"Hybrid infinite={hybrid_inf}/{hybrid_total}, undefined skeletons={hybrid_undef}/8.")


def main():
    run_2000s_posthoc()
    run_spearman_posthoc()


if __name__ == "__main__":
    main()
