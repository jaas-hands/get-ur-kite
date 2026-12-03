"""Readout of diagnostics D1 and D2 (docs/task_policy_diagnostics_plan.md), as declared there.

    python scripts/readout_decoder_diagnostics.py --shadow ROOT/task_policy_shadow --records ROOT/diag_kite_family \\
        --hands barrett wuji allegro --out OUT.json

ROOT/task_policy_shadow/{policy,recorded}/<hand>/seed_2/chunk_*/{shadow.npz,results.npz} from scripts/run_decoder_shadow.py.
--records: <robot>_train.npz and <robot>_train_extra_s303.npz from gen_kite_family.py (D2; optional).
Prints a table and writes all numbers to OUT.json. No result is written into the repo.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

ROBOT = {"barrett": "barrett", "allegro": "allegro_right", "wuji": "wujihand_right"}
PRIMARY = ("bnew_tail_s1", "bw1_s3")
THIRDS = ((0, 40), (40, 80), (80, 120))
RNG = np.random.default_rng(0)


def load_source(root: Path, source: str, hand: str):
    """Concatenate chunks; episode ids made global; check calls per episode against the evaluator's step counts."""
    parts, ep_off, ok = [], 0, []
    for d in sorted(glob.glob(str(root / source / hand / "seed_2" / "chunk_*"))):
        d = Path(d)
        if not (d / "shadow.npz").is_file():
            continue
        z = dict(np.load(d / "shadow.npz", allow_pickle=True))
        r = np.load(d / "results.npz", allow_pickle=True) if (d / "results.npz").is_file() else None
        n_ep = int(z["episode"].max()) + 1 if len(z["episode"]) else 0
        succ = np.asarray(r["success"]).astype(bool).reshape(-1) if r is not None and "success" in r else np.zeros(n_ep, bool)
        if len(succ) != n_ep:
            raise SystemExit(f"{d}: {n_ep} logged episodes but {len(succ)} results; episode counting is off")
        if r is not None and "completed_steps" in r:
            steps = np.bincount(z["episode"], minlength=n_ep)
            if not np.array_equal(steps, np.asarray(r["completed_steps"]).reshape(-1)):
                print(f"warning {d}: calls per episode {steps.tolist()} != completed_steps "
                      f"{np.asarray(r['completed_steps']).tolist()}", file=sys.stderr)
        z["episode"] = z["episode"] + ep_off
        ep_off += n_ep
        ok.append(succ)
        parts.append(z)
    if not parts:
        return None
    out = {k: np.concatenate([p[k] for p in parts]) for k in ("episode", "step", "latent", "q_prev", "q_kite", "q_rows")}
    out.update(rows=[str(x) for x in parts[0]["rows"]], lower=parts[0]["joint_lower"], upper=parts[0]["joint_upper"],
               kite_success=np.concatenate(ok))
    return out


def closing_direction(policy):
    """s_j: sign of the median over KITE-successful episodes of (last - first) KITE command, finger joints."""
    deltas = []
    for e in np.flatnonzero(policy["kite_success"]):
        idx = np.flatnonzero(policy["episode"] == e)
        if len(idx) > 1:
            deltas.append(policy["q_kite"][idx[-1], 6:] - policy["q_kite"][idx[0], 6:])
    s = np.sign(np.median(np.asarray(deltas), 0))
    s[s == 0] = 1
    return s


def rot_deg(a, b):
    from scipy.spatial.transform import Rotation as R

    ra, rb = R.from_euler("XYZ", a), R.from_euler("XYZ", b)
    return np.degrees((ra.inv() * rb).magnitude())


def per_step(src, sign):
    rng = (src["upper"] - src["lower"])[6:].astype(np.float64)
    rng[rng <= 0] = 1.0
    d = (src["q_rows"][:, :, 6:] - src["q_kite"][:, None, 6:]) / rng  # (N, R, F)
    fdev = np.abs(d).mean(-1)
    fclose = (d * sign).mean(-1)
    wpos = 1000 * np.linalg.norm(src["q_rows"][:, :, :3] - src["q_kite"][:, None, :3], axis=-1)
    wrot = np.stack([rot_deg(src["q_rows"][:, r, 3:6], src["q_kite"][:, 3:6]) for r in range(src["q_rows"].shape[1])], 1)
    gap = (np.abs(src["q_prev"][:, 6:] - src["q_kite"][:, 6:]) / rng).mean(-1)
    return dict(fdev=fdev, fclose=fclose, wpos=wpos, wrot=wrot), gap


def ep_means(values, episode, mask=None):
    eps = np.unique(episode)
    out = []
    for e in eps:
        m = episode == e if mask is None else (episode == e) & mask
        if m.any():
            out.append(values[m].mean(0))
    return np.asarray(out)


def boot_diff(a, b, n=10000):
    """Difference of means a - b, 95 % bootstrap interval (episodes resampled within each source)."""
    ia = RNG.integers(0, len(a), (n, len(a)))
    ib = RNG.integers(0, len(b), (n, len(b)))
    diffs = a[ia].mean(1) - b[ib].mean(1)
    return float(a.mean() - b.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def psi_reference(records: Path, hand: str):
    import torch

    from getkite.kite_bridge import kite_root
    from getkite.leap.intent import IntentEncoder

    files = sorted(records.glob(f"{ROBOT[hand]}_train*.npz"))
    if not files:
        return None, []
    psi = IntentEncoder.load(kite_root() / "checkpoints/decoder/release.pt", device="cpu")
    zs = []
    for f in files:
        r = np.load(f)
        pos, nrm, val = (torch.as_tensor(r[k]) for k in ("c_pos", "c_normal", "c_valid"))
        for i in range(0, len(pos), 2048):
            zs.append(psi(pos[i:i + 2048], nrm[i:i + 2048], valid=val[i:i + 2048].bool()).numpy())
    return np.concatenate(zs).astype(np.float32), [f.name for f in files]


def nn_dist(x, ref):
    import torch

    ref_t = torch.as_tensor(ref)
    out = []
    for i in range(0, len(x), 4096):
        out.append(torch.cdist(torch.as_tensor(x[i:i + 4096]), ref_t).min(1).values.numpy())
    return np.concatenate(out)


def main() -> int:
    from scipy.stats import mannwhitneyu, spearmanr

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shadow", type=Path, required=True)
    ap.add_argument("--records", type=Path)
    ap.add_argument("--hands", nargs="+", default=["barrett", "wuji", "allegro"])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    report = {}
    for hand in a.hands:
        P, Rc = load_source(a.shadow, "policy", hand), load_source(a.shadow, "recorded", hand)
        if P is None or Rc is None:
            print(f"{hand}: missing source, skipped")
            continue
        sign = closing_direction(P)
        mp, gp = per_step(P, sign)
        mr, gr = per_step(Rc, sign)
        H = report[hand] = {"episodes": {"policy": int(P["episode"].max() + 1), "recorded": int(Rc["episode"].max() + 1)},
                            "kite_success": {"policy": int(P["kite_success"].sum()), "recorded": int(Rc["kite_success"].sum())},
                            "closing_sign": sign.tolist(), "rows": {}}
        print(f"\n== {hand}: episodes policy {H['episodes']['policy']} recorded {H['episodes']['recorded']}; "
              f"KITE success in these runs policy {H['kite_success']['policy']} recorded {H['kite_success']['recorded']}")
        print(f"  {'row':13} {'finger dev pol':>14} {'rec':>6} {'diff [95% CI]':>24} {'closure pol':>12} {'rec':>7}"
              f" {'wrist mm pol':>12} {'rec':>6} {'wrist deg pol':>13} {'rec':>6}")
        for r, name in enumerate(P["rows"]):
            row = {}
            for key in ("fdev", "fclose", "wpos", "wrot"):
                ep_p, ep_r = ep_means(mp[key][:, r], P["episode"]), ep_means(mr[key][:, r], Rc["episode"])
                d, lo, hi = boot_diff(ep_p, ep_r)
                row[key] = {"policy": float(ep_p.mean()), "recorded": float(ep_r.mean()), "diff": d, "ci": [lo, hi]}
                if key in ("fdev", "fclose"):
                    row[key]["thirds"] = []
                    for s0, s1 in THIRDS:
                        tp = ep_means(mp[key][:, r], P["episode"], (P["step"] >= s0) & (P["step"] < s1))
                        tr = ep_means(mr[key][:, r], Rc["episode"], (Rc["step"] >= s0) & (Rc["step"] < s1))
                        row[key]["thirds"].append({"steps": [s0 + 1, s1], "policy": float(tp.mean()) if len(tp) else None,
                                                   "recorded": float(tr.mean()) if len(tr) else None})
            H["rows"][name] = row
            f, c, w, o = row["fdev"], row["fclose"], row["wpos"], row["wrot"]
            star = "*" if name in PRIMARY else " "
            print(f" {star}{name:13} {f['policy']:14.3f} {f['recorded']:6.3f} {f['diff']:+8.3f} [{f['ci'][0]:+.3f},{f['ci'][1]:+.3f}]"
                  f" {c['policy']:+12.3f} {c['recorded']:+7.3f} {w['policy']:12.1f} {w['recorded']:6.1f}"
                  f" {o['policy']:13.1f} {o['recorded']:6.1f}")
        H["start_goal_gap"] = {"policy": float(ep_means(gp, P["episode"]).mean()),
                               "recorded": float(ep_means(gr, Rc["episode"]).mean())}
        print(f"  start-to-goal gap (fingers, fraction of range): policy {H['start_goal_gap']['policy']:.3f} "
              f"recorded {H['start_goal_gap']['recorded']:.3f}")
        if a.records:
            ref, files = psi_reference(a.records, hand)
            if ref is not None:
                dp, dr = nn_dist(P["latent"], ref), nn_dist(Rc["latent"], ref)
                med_p = np.array([np.median(dp[P["episode"] == e]) for e in np.unique(P["episode"])])
                med_r = np.array([np.median(dr[Rc["episode"] == e]) for e in np.unique(Rc["episode"])])
                mw = mannwhitneyu(med_p, med_r, alternative="two-sided")
                q = lambda v: [float(x) for x in np.percentile(v, (25, 50, 75))]  # noqa: E731
                H["d2"] = {"reference_files": files, "reference_n": int(len(ref)), "policy_q": q(dp), "recorded_q": q(dr),
                           "mannwhitney_p": float(mw.pvalue), "spearman": {}}
                print(f"  D2 nearest training intent ({len(ref)} refs): policy median {np.median(dp):.3f} "
                      f"[{q(dp)[0]:.3f}, {q(dp)[2]:.3f}]  recorded {np.median(dr):.3f} [{q(dr)[0]:.3f}, {q(dr)[2]:.3f}]"
                      f"  Mann-Whitney p={mw.pvalue:.2g}")
                dist = np.concatenate([dp, dr])
                for r, name in enumerate(P["rows"]):
                    rho = spearmanr(dist, np.concatenate([mp["fdev"][:, r], mr["fdev"][:, r]])).statistic
                    H["d2"]["spearman"][name] = float(rho)
                print("  Spearman(distance, finger dev): " + "  ".join(f"{k} {v:+.2f}" for k, v in H["d2"]["spearman"].items()))
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nwritten {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
