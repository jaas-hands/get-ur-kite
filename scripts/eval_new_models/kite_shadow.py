"""docs/shadow_offline_plan.md stage 3: KITE's decoder head on Shadow, trained and scored on our Shadow records.

KITE's `shadowhand_right` is DRO-Grasp's Shadow model; our records use the Menagerie Shadow adapter. Stage 3a showed the two
are the same kinematics (every link within 0.08 mm, palm frames coincide). The mapping:
  * KITE configuration = [x, y, z, roll, pitch, yaw (virtual chain, R = Rx Ry Rz), WRJ2, WRJ1, finger joints in KITE's order];
  * our coordinates = palm pose + 18 joints (FF/MF/RF/LF J1 coupled to J2, no wrist joints);
  * ours -> KITE: WRJ = 0, J1 := J2, virtual pose = palm pose @ inv(T0) with T0 the palm in the virtual frame at q = 0;
  * KITE -> ours: palm pose from KITE's own FK at the predicted configuration (so a predicted WRJ moves the palm), joints read
    at our coordinates (J2 for the coupled J1 / J2; KITE's J1 prediction is dropped).
Scoring uses the team evaluator (transfer_benchmark.score) on the same records and starts as new_family_eval.py, so the rows
are comparable with the GET rows of stage 1/2. Run from the worktree root (PYTHONPATH=src, KITE_ROOT, GETKITE_EXTERNAL):

    python scripts/eval_new_models/kite_shadow.py gen   --n 200000 --seed 20261203          # training records (3b-2)
    python scripts/eval_new_models/kite_shadow.py train CKPT --out RUN [--epochs 20 --trunk]  # 3b-2 = B4-Shadow
    python scripts/eval_new_models/kite_shadow.py eval  CKPT [--head RUN/best_head.pt] --name kite_b4_shadow --out OUT.json
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/decoder/benchmark")); sys.path.insert(0, str(REPO / "scripts/decoder/diagnostics"))
NAME = "shadowhand_right"
TRAIN_SEED, VAL_FRAC = 20261203, 0.05


def _shadow():
    from transfer_benchmark import SHADOW, SHADOW_AD  # noqa: E402
    return SHADOW, SHADOW_AD


# ------------------------------------------------------------------------------------------------ records
def cmd_gen(a):
    """Records from the stage-0 generator (make_shadow_records.py, unchanged) with another N / seed / file."""
    spec = importlib.util.spec_from_file_location("msr", REPO / "scripts/decoder/shadow/make_shadow_records.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    out = m.AD / f"shadow_train_s{a.seed}_n{a.n}.npz"
    if out.exists():
        print("exists", out, hashlib.sha256(out.read_bytes()).hexdigest()); return
    chk, bak = m.AD / "shadow_records_check.json", m.AD / "shadow_records_check.keep.json"
    tpl = hashlib.sha256(m.TPL.read_bytes()).hexdigest()
    if chk.exists():
        shutil.copy(chk, bak)
    m.N, m.SEED, m.OUT = a.n, a.seed, out
    m.main()
    shutil.move(chk, out.with_name(out.stem + "_check.json"))
    if bak.exists():
        shutil.move(bak, chk)
    assert hashlib.sha256(m.TPL.read_bytes()).hexdigest() == tpl, "template changed"
    print("wrote", out, hashlib.sha256(out.read_bytes()).hexdigest())


# ------------------------------------------------------------------------------------------------ adapter
class ShadowKite:
    def __init__(self, checkpoint, device="cuda", assets_dir=None):
        from getkite.kite_head import KiteHead
        self.kh = KiteHead.load(checkpoint, name=NAME, device=device, assets_dir=assets_dir)
        self.dev = self.kh.device
        chain = self.kh.robot.pk_chain
        self.names = list(chain.get_joint_parameter_names())
        assert self.names[:6] == ["virtual_joint_" + s for s in ("x", "y", "z", "roll", "pitch", "yaw")], self.names[:6]
        self.dof = len(self.names)
        with torch.no_grad():
            f = chain.forward_kinematics(torch.zeros(1, self.dof, device=self.dev))
        self.T0 = f["palm"].get_matrix()[0].double()

    def bind(self, coords):
        """Our 18 coordinate names (rh_FFJ4 ...) -> index maps into KITE's configuration."""
        self.coords = list(coords)
        self.k_from_c = []  # for each KITE finger joint: our coordinate index, or -1 (wrist: 0)
        for n in self.names[6:]:
            if n.startswith("WR"):
                self.k_from_c.append(-1); continue
            src = "rh_" + (n[:-1] + "2" if n.endswith("J1") and not n.startswith("TH") else n)
            self.k_from_c.append(self.coords.index(src))
        self.c_from_k = [6 + self.names[6:].index(c[3:]) for c in self.coords]  # rh_FFJ2 -> KITE's FFJ2
        assert len(self.c_from_k) == len(self.coords)

    def to_kite(self, R, t, qc):
        from getkite.kite_head import matrix_to_euler_xyz
        B = R.shape[0]
        P = torch.eye(4, dtype=torch.float64, device=self.dev).repeat(B, 1, 1)
        P[:, :3, :3], P[:, :3, 3] = R.double(), t.double()
        V = P @ torch.linalg.inv(self.T0)
        fing = torch.zeros(B, self.dof - 6, dtype=torch.float64, device=self.dev)
        for k, c in enumerate(self.k_from_c):
            if c >= 0:
                fing[:, k] = qc[:, c].double()
        return torch.cat([V[:, :3, 3], matrix_to_euler_xyz(V[:, :3, :3]), fing], 1)

    def from_kite(self, q, width):
        f = self.kh.robot.pk_chain.forward_kinematics(q.float())
        M = f["palm"].get_matrix().double()
        qc = torch.zeros(q.shape[0], width, dtype=torch.float64, device=self.dev)
        for c, k in enumerate(self.c_from_k):
            qc[:, c] = q[:, k].double()
        return M[:, :3, :3], M[:, :3, 3], qc

    def kite_batch(self, rec, sg, idx, normal_noise=0.0):
        from getkite.leap.intent import rotate_normals
        q0 = self.to_kite(sg.R1[idx], sg.t1[idx], sg.qc1[idx]).float()
        q1 = self.to_kite(sg.Rg[idx], sg.tg[idx], sg.qcg[idx]).float()
        q1[:, 3:6] = q0[:, 3:6] + torch.remainder(q1[:, 3:6] - q0[:, 3:6] + math.pi, 2 * math.pi) - math.pi
        pts, nrm = self.kh.hand_tokens(q0)
        valid = rec.c_valid[idx].bool()
        n = rec.c_normal[idx].float()
        if normal_noise > 0:
            n = rotate_normals(n, normal_noise)
        cloud = torch.cat([rec.c_pos[idx].float(), n], -1) * valid[..., None]
        B = len(idx)
        mask = torch.ones(B, self.dof, dtype=torch.bool, device=self.dev)  # every joint supervised (as LEAP's B0-ds / B4)
        return {"contact_cloud": cloud, "contact_valid_mask": valid, "hand_points_world": pts.float(),
                "hand_normals_world": nrm.float(), "q1_padded": q0, "action": q1, "action_valid_mask": mask,
                "contact_joint_mask": mask, "robot_index": torch.zeros(B, dtype=torch.long, device=self.dev),
                "local_dof": torch.full((B,), self.dof, device=self.dev)}

    @torch.no_grad()
    def predict(self, rec, sg, width, bs=256):
        outs = {"qc": [], "R": [], "t": []}
        for b in range(0, len(rec), bs):
            i = torch.arange(b, min(b + bs, len(rec)), device=self.dev)
            z = self.kh.latent(rec.c_pos[i], rec.c_normal[i], rec.c_valid[i])
            q = self.kh.predict_kite(z, self.to_kite(sg.R1[i], sg.t1[i], sg.qc1[i]).float())
            R, t, qc = self.from_kite(q, width)
            outs["R"].append(R); outs["t"].append(t); outs["qc"].append(qc)
        return {k: torch.cat(v) for k, v in outs.items()}


def _setup(device):
    from crossbody_heldout_eval import ANG_DEG, POS_MM  # noqa: F401
    from getkite.decoder.train_scratch import build_bank, load_config, start_noise
    SHADOW, _ = _shadow()
    B = json.loads((REPO / "configs/decoder/benchmark/transfer_v1_leapval105.json").read_text())
    cfg = load_config(str(REPO / B["base_config"]), []); cfg["surface_sampling"] = B["surface_sampling"]
    torch.manual_seed(0); noise = start_noise(cfg)
    bank = build_bank({**cfg, "robots": [SHADOW]}, device)
    return cfg, noise, bank


def _records(bank, npz, device):
    from getkite.decoder.train_scratch import load_pool
    return load_pool([{"kind": "kite", "robot": "shadow_hand_right", "npz": str(npz)}], bank).to(device)


def _score(bank, rec, sg, o):
    from crossbody_heldout_eval import ANG_DEG, POS_MM
    from transfer_benchmark import score
    m = score(bank, rec, rec.r, sg, o["qc"].float(), o["R"].float(), o["t"].float(),
              {"success_pos_mm": POS_MM, "success_normal_deg": ANG_DEG})
    return {k: v.float().cpu().numpy() for k, v in m.items()}


def _sg(bank, rec, seed, noise, mult, device):
    from crossbody_heldout_eval import sg_to
    from getkite.decoder.multifamily import fixed_start
    nz = {k: v * mult for k, v in noise.items()}
    return sg_to(fixed_start(bank, rec, seed, **nz), device)


# ------------------------------------------------------------------------------------------------ train (3b-2)
def cmd_train(a):
    from getkite.decoder.multifamily import draw_start
    dev = torch.device(a.device)
    cfg, noise, bank = _setup(dev)
    _, AD = _shadow()
    sk = ShadowKite(a.checkpoint, dev, assets_dir=getattr(a, "assets_dir", None)); sk.bind(bank.descs[0].coords)
    allrec = _records(bank, AD / f"shadow_train_s{TRAIN_SEED}_n{a.n}.npz", dev)
    perm = torch.randperm(len(allrec), generator=torch.Generator().manual_seed(0)).to(dev)
    nv = int(len(allrec) * VAL_FRAC)
    val, train = allrec.index(perm[:nv]), allrec.index(perm[nv:])
    vsg = _sg(bank, val, 777, noise, 1.0, dev)
    head = sk.kh.head
    _ft_spec = importlib.util.spec_from_file_location("ft", REPO / "scripts/finetune_kite_head.py")
    ft = importlib.util.module_from_spec(_ft_spec); _ft_spec.loader.exec_module(ft)
    frozen = set(ft.SHARED) if not a.trunk else {"contact_only_encoder"}
    for name, p in head.named_parameters():
        p.requires_grad_(name.split(".")[0] not in frozen)
    params = [p for p in head.parameters() if p.requires_grad]
    print(f"[B4-Shadow] {len(train)} train / {len(val)} val; trainable {sum(p.numel() for p in params):,} of "
          f"{sum(p.numel() for p in head.parameters()):,}; trunk {'trained' if a.trunk else 'frozen'}", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-6)
    spe = len(train) // a.batch_size; total = spe * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    g = torch.Generator().manual_seed(1)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    width = bank.coord_valid.shape[1]

    def evaluate():
        head.eval(); m = _score(bank, val, vsg, sk.predict(val, vsg, width)); head.train()
        return {k: float(np.mean(m[k])) for k in ("corr_mm", "corr_success", "wrist_mm")}

    def save(p):
        torch.save({"head": {k: v.detach().cpu() for k, v in head.state_dict().items()}, "hist": hist, "args": vars(a)}, p)

    rpath = out / "resume.pt"
    if rpath.exists():
        r = torch.load(rpath, map_location="cpu", weights_only=False)
        head.load_state_dict(r["head"]); opt.load_state_dict(r["opt"]); sched.load_state_dict(r["sched"]); g.set_state(r["gen"])
        hist, best, start = r["hist"], r["best"], r["epoch"] + 1
        print(f"[B4-Shadow] resumed after epoch {r['epoch']}", flush=True)
    else:
        hist = [{"epoch": 0, **evaluate()}]; best = hist[0]["corr_mm"]; start = 1; save(out / "best_head.pt")
        print(f"[B4-Shadow] epoch 0 (start head): val {best:.2f} mm", flush=True)
    head.train(); t0 = time.time()
    for ep in range(start, a.epochs + 1):
        sg = draw_start(bank, train, g, **noise)  # a fresh KITE-noise start for every example, every epoch
        order = torch.randperm(len(train), generator=g).to(dev); run = 0.0
        for s in range(spe):
            kb = sk.kite_batch(train, sg, order[s * a.batch_size:(s + 1) * a.batch_size], a.normal_noise)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                loss, _ = head.compute_loss(kb)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); run += float(loss.detach())
        m = evaluate()
        hist.append({"epoch": ep, "train_loss": run / spe, "minutes": round((time.time() - t0) / 60, 1), **m})
        print(f"[B4-Shadow] epoch {ep:3d} loss {run / spe:.4f} val {m['corr_mm']:.2f} mm {100 * m['corr_success']:.1f}% "
              f"({hist[-1]['minutes']} min)", flush=True)
        save(out / "last_head.pt")
        if m["corr_mm"] < best:
            best = m["corr_mm"]; save(out / "best_head.pt")
        (out / "history.json").write_text(json.dumps(hist, indent=1))
        torch.save({"epoch": ep, "head": head.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "gen": g.get_state(), "hist": hist, "best": best}, rpath)


# ------------------------------------------------------------------------------------------------ B3 (3c)
CHECKPOINTS_S = (0, 15, 30, 60, 120, 300, 600, 1200, 2400)  # = scripts/finetune_kite_head.py


def cmd_b3(a):
    """3c = B3-Shadow, LEAP's B3 recipe (scripts/finetune_kite_head.py): per-hand parameters only, lr 1e-5, batch 128, one
    fixed KITE-noise start per record, the first N records of the B4 training part, evaluated at CHECKPOINTS_S seconds of
    training (up to --minutes), checkpoint chosen on 500 records of the B4 held-out part; the chosen head is saved."""
    import copy
    dev = torch.device(a.device)
    cfg, noise, bank = _setup(dev)
    _, AD = _shadow()
    sk = ShadowKite(a.checkpoint, dev, assets_dir=getattr(a, "assets_dir", None)); sk.bind(bank.descs[0].coords)
    allrec = _records(bank, AD / f"shadow_train_s{TRAIN_SEED}_n{a.n}.npz", dev)
    perm = torch.randperm(len(allrec), generator=torch.Generator().manual_seed(0)).to(dev)  # same split as cmd_train
    nv = int(len(allrec) * VAL_FRAC)
    val, train = allrec.index(perm[:a.val]), allrec.index(perm[nv:nv + a.train])
    vsg = _sg(bank, val, 777, noise, 1.0, dev)
    tsg = _sg(bank, train, 778, noise, 1.0, dev)
    head = sk.kh.head
    spec = importlib.util.spec_from_file_location("ft", REPO / "scripts/finetune_kite_head.py")
    ft = importlib.util.module_from_spec(spec); spec.loader.exec_module(ft)
    for name, p in head.named_parameters():
        p.requires_grad_(name.split(".")[0] not in set(ft.SHARED))
    params = [p for p in head.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-6)
    parts = [sk.kite_batch(train, tsg, torch.arange(b, min(b + 1024, a.train), device=dev)) for b in range(0, a.train, 1024)]
    full = {k: (torch.cat([p[k] for p in parts]) if torch.is_tensor(parts[0][k]) else parts[0][k]) for k in parts[0]}
    g = torch.Generator().manual_seed(0)
    width = bank.coord_valid.shape[1]

    def evaluate():
        head.eval(); m = _score(bank, val, vsg, sk.predict(val, vsg, width)); head.train()
        return {k: float(np.mean(m[k])) for k in ("corr_mm", "corr_success", "wrist_mm")}

    curve = [{"seconds": 0.0, "steps": 0, **evaluate()}]
    best = (curve[0]["corr_mm"], copy.deepcopy(head.state_dict()), 0)
    print(f"[B3-Shadow] train={a.train}: start {curve[0]['corr_mm']:.2f} mm on {a.val} val records", flush=True)
    head.train(); t_train, steps, nxt = 0.0, 0, 1
    while t_train < a.minutes * 60 and nxt < len(CHECKPOINTS_S):
        t0 = time.time()
        sel = torch.randint(0, a.train, (a.batch_size,), generator=g).to(dev)
        b = {k: (v[sel] if torch.is_tensor(v) and v.shape[0] == a.train else v) for k, v in full.items()}
        loss, _ = head.compute_loss(b)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_train += time.time() - t0; steps += 1
        if t_train >= CHECKPOINTS_S[nxt]:
            curve.append({"seconds": round(t_train, 1), "steps": steps, "loss": float(loss.detach()), **evaluate()})
            c = curve[-1]
            print(f"  {c['seconds']:7.1f} s {steps:6d} steps val {c['corr_mm']:.2f} mm {100 * c['corr_success']:.1f}%", flush=True)
            if c["corr_mm"] < best[0]:
                best = (c["corr_mm"], copy.deepcopy(head.state_dict()), len(curve) - 1)
            nxt += 1
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.save({"head": {k: v.detach().cpu() for k, v in best[1].items()}, "selected": curve[best[2]], "args": vars(a)},
               out / f"b3_{a.train}_head.pt")
    (out / f"b3_{a.train}.json").write_text(json.dumps({"args": vars(a), "curve": curve, "selected": curve[best[2]]}, indent=1))
    print(f"[B3-Shadow] train={a.train}: selected at {curve[best[2]]['seconds']} s, val {best[0]:.2f} mm", flush=True)


# ------------------------------------------------------------------------------------------------ check
@torch.no_grad()
def cmd_check(a):
    """Adapter checks that need no trained head: (1) ours -> KITE -> ours round trip at the starts (pose and joints) and the
    no-movement score through it (must equal the team evaluator's 13.9735 on the stage-1 records); (2) KITE's own surface
    template at the mapped goal pose vs the records' contact points (nearest KITE point per contact)."""
    dev = torch.device(a.device)
    cfg, noise, bank = _setup(dev)
    sk = ShadowKite(a.checkpoint, dev, assets_dir=getattr(a, "assets_dir", None)); sk.bind(bank.descs[0].coords)
    width = bank.coord_valid.shape[1]
    rec = _records(bank, a.pool, dev)
    sg = _sg(bank, rec, cfg["val_start_seed"], noise, 1.0, dev)
    R, t, qc = sk.from_kite(sk.to_kite(sg.R1, sg.t1, sg.qc1), width)
    nv = bank.descs[0].coords.__len__()
    out = {"roundtrip_t_mm": float((t - sg.t1).norm(dim=-1).max() * 1000),
           "roundtrip_R": float((R - sg.R1).abs().max()), "roundtrip_q": float((qc[:, :nv] - sg.qc1[:, :nv]).abs().max())}
    nm = _score(bank, rec, sg, {"R": R, "t": t, "qc": qc})
    out["no_movement_via_adapter_mm"] = round(float(np.mean(nm["corr_mm"])), 4)
    qg = sk.to_kite(rec.R2, rec.t2, rec.qc2).float()
    pts = torch.cat([sk.kh.robot.get_surface_points_normals_batch(q=qg[b:b + 64])[0] for b in range(0, len(qg), 64)])
    d = torch.cdist(rec.c_pos.float(), pts.float()).min(-1).values * 1000
    d = d[rec.c_valid.bool()]
    out.update({"contact_to_kite_surface_mm": {"median": float(d.median()), "q90": float(d.quantile(.9)), "max": float(d.max())},
                "kite_points_used": int(pts.shape[1])})
    print(json.dumps(out, indent=1), flush=True)


# ------------------------------------------------------------------------------------------------ eval
def cmd_eval(a):
    dev = torch.device(a.device)
    cfg, noise, bank = _setup(dev)
    _, AD = _shadow()
    sk = ShadowKite(a.checkpoint, dev, assets_dir=getattr(a, "assets_dir", None)); sk.bind(bank.descs[0].coords)
    if a.head:
        sk.kh.head.load_state_dict(torch.load(a.head, map_location="cpu", weights_only=False)["head"])
    sk.kh.head.eval()
    width = bank.coord_valid.shape[1]
    rec = _records(bank, a.pool, dev)
    R = {"name": a.name, "checkpoint": a.checkpoint, "head": a.head, "pool": a.pool,
         "pool_sha256": hashlib.sha256(Path(a.pool).read_bytes()).hexdigest(), "results": {}}
    for m in a.mults:
        sg = _sg(bank, rec, cfg["val_start_seed"], noise, m, dev)
        s = _score(bank, rec, sg, sk.predict(rec, sg, width))
        R["results"][f"x{m:g}"] = {k: round(float(np.mean(v)), 4) for k, v in s.items() if k in ("corr_mm", "corr_success", "compat_success", "wrist_mm", "wrist_deg")}
        if a.per_example:
            np.save(Path(a.out).with_suffix(f".x{m:g}.corr_mm.npy"), s["corr_mm"])
        print(a.name, f"x{m:g}", R["results"][f"x{m:g}"], flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(R, indent=1))


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("gen"); g.add_argument("--n", type=int, default=200000); g.add_argument("--seed", type=int, default=TRAIN_SEED)
    t = sp.add_parser("train"); t.add_argument("checkpoint"); t.add_argument("--out", required=True)
    t.add_argument("--n", type=int, default=200000); t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--batch-size", type=int, default=128); t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--warmup", type=int, default=500); t.add_argument("--normal-noise", type=float, default=0.1)
    t.add_argument("--trunk", action="store_true"); t.add_argument("--device", default="cuda")
    b3 = sp.add_parser("b3"); b3.add_argument("checkpoint"); b3.add_argument("--out", required=True)
    b3.add_argument("--train", type=int, required=True); b3.add_argument("--val", type=int, default=500)
    b3.add_argument("--n", type=int, default=200000); b3.add_argument("--minutes", type=float, default=40.0)
    b3.add_argument("--lr", type=float, default=1e-5); b3.add_argument("--batch-size", type=int, default=128)
    b3.add_argument("--device", default="cuda")
    c = sp.add_parser("check"); c.add_argument("checkpoint"); c.add_argument("--pool", default=None); c.add_argument("--device", default="cuda")
    e = sp.add_parser("eval"); e.add_argument("checkpoint"); e.add_argument("--head"); e.add_argument("--name", required=True)
    e.add_argument("--pool", default=None); e.add_argument("--out", required=True)
    e.add_argument("--mults", nargs="+", type=float, default=[1.0, 3.0]); e.add_argument("--per-example", action="store_true")
    e.add_argument("--device", default="cuda")
    e.add_argument("--assets-dir", default=None, help="KITE asset folder holding dro_urdf_robot/shadowhand (default: KITE_ROOT's)")
    a = ap.parse_args()
    if a.cmd in ("eval", "check") and a.pool is None:
        a.pool = str(_shadow()[1] / "shadow_eval.npz")
    {"gen": cmd_gen, "train": cmd_train, "eval": cmd_eval, "check": cmd_check, "b3": cmd_b3}[a.cmd](a)


if __name__ == "__main__":
    main()
