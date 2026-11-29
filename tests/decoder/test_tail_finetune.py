"""Tail-start fine-tune: train_joint.draw_start_tail and the per-example loss weight (2026-11-29). CPU only, generated bodies."""
import math

import torch

from getkite.decoder.multifamily import draw_start
from getkite.decoder.train_joint import J1_DEFAULTS, draw_start_tail
from getkite.decoder.train_scratch import residual_loss

from test_wide_start import NOISE, _bank, _rec  # noqa: F401  (same fixtures)


def test_defaults_off():
    assert J1_DEFAULTS["start_tail_frac"] is None and J1_DEFAULTS["init_ckpt"] is None and not J1_DEFAULTS["select_final"]


def test_frac0_reproduces_draw_start(tmp_path):
    bank = _bank(tmp_path)
    rec = _rec(bank, 400)
    a = draw_start(bank, rec, torch.Generator().manual_seed(7), **NOISE)
    b, m = draw_start_tail(bank, rec, torch.Generator().manual_seed(7), NOISE, 0.0, 8.0)
    assert torch.all(m == 1)
    for k in a.__dataclass_fields__:
        assert torch.allclose(getattr(a, k), getattr(b, k), atol=1e-7), k


def test_tail_fraction_and_scale(tmp_path):
    bank = _bank(tmp_path)
    rec = _rec(bank)
    sg, m = draw_start_tail(bank, rec, torch.Generator().manual_seed(1), NOISE, 0.2, 8.0)
    tail = m > 1
    assert 0.17 < float(tail.float().mean()) < 0.23
    assert float(m.max()) <= 8.0 and float(m[tail].min()) >= 1.0
    lm = torch.log(m[tail])  # log-uniform on [0, log 8]
    assert abs(float(lm.mean()) - math.log(8) / 2) < 0.08
    dt = (sg.t1 - rec.t2).norm(dim=-1)
    rel = dt[tail] / m[tail]  # per-example translation offset / its scale ~ the KITE-noise offset distribution
    assert abs(float(rel.mean() / dt[~tail].mean()) - 1) < 0.1
    assert torch.equal(sg.tg, rec.t2) and torch.equal(sg.Rg, rec.R2)


def test_loss_weight():
    B = 6
    out = {"res_root": torch.ones(B, 9), "res_coord": torch.zeros(B, 4)}
    tr_root, tr_j = torch.zeros(B, 9), torch.zeros(B, 4)
    cv, fam = torch.ones(B, 4, dtype=torch.bool), torch.zeros(B, dtype=torch.long)
    l0, _, _ = residual_loss(out, tr_root, tr_j, cv, fam, 1)
    l1, _, _ = residual_loss(out, tr_root, tr_j, cv, fam, 1, torch.ones(B))
    assert torch.allclose(l0, l1)
    # an m-times-larger residual with weight 1/m^2 gives the same loss as a unit residual
    out2 = {"res_root": torch.full((B, 9), 4.0), "res_coord": torch.zeros(B, 4)}
    l2, _, _ = residual_loss(out2, tr_root, tr_j, cv, fam, 1, torch.full((B,), 1 / 16))
    assert torch.allclose(l0, l2)


def test_inv_mult_option_accepted():
    import inspect
    from getkite.decoder import train_joint
    assert '"inv_mult"' in inspect.getsource(train_joint.main)  # the CF-3h fallback arm's weight is a known option


def test_self_starts_mask_and_iterations():
    """CF-3i DAgger-style starts: unselected examples keep the drawn start; selected ones take n in 1..max_iters model steps."""
    import types
    from getkite.decoder.multifamily import StartGoal
    from getkite.decoder.train_joint import J1_DEFAULTS, self_starts
    assert J1_DEFAULTS["start_self_frac"] is None
    B, J = 4000, 5

    def model(bank, r, qc, R, t, z):  # each call moves the wrist +1 in x and the joints +0.1
        return {"qc": qc + 0.1, "R": R, "t": t + torch.tensor([1.0, 0, 0])}
    bank = types.SimpleNamespace(coord_valid=torch.ones(1, J, dtype=torch.bool))
    rb = types.SimpleNamespace(active=torch.tensor([[True, True, False, True, True]]).expand(B, J), qc2=torch.zeros(B, J))
    sg = StartGoal(torch.zeros(B, J), torch.zeros(B, 3), torch.eye(3).expand(B, 3, 3), torch.zeros(B, J), torch.zeros(B, 3),
                   torch.eye(3).expand(B, 3, 3))
    sel, out = self_starts(model, bank, torch.zeros(B, dtype=torch.long), rb, sg, None, torch.Generator().manual_seed(0), 0.3, 2)
    assert 0.27 < float(sel.float().mean()) < 0.33
    assert torch.all(out.t1[~sel] == 0)
    k = out.t1[sel, 0]
    assert set(k.round().tolist()) == {1.0, 2.0} and 0.45 < float((k == 2).float().mean()) < 0.55
    assert torch.allclose(out.qc1[sel, 0], 0.1 * k)
    assert torch.equal(out.qcg[:, 2], out.qc1[:, 2]) and torch.all(out.qcg[:, 0] == 0)  # inactive follows, active = goal


def test_tail_teacher_below_default_off():
    from getkite.decoder.train_joint import J1_DEFAULTS
    assert J1_DEFAULTS["start_tail_teacher_below"] is None  # CF-3i (B) option; every existing config keeps label-only tails
