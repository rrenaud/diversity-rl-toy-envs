"""Vectorized bonuses == the original per-group loops. Run: python3 -m pytest tests (or python3 tests/test_bonuses.py)."""
import math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
import torch.nn.functional as F
from core import bonuses as B


def loo_eigen_ref(z, r, a):
    bonus = torch.zeros_like(r)
    for gi in range(r.shape[0]):
        ok = (r[gi] > 0).nonzero().flatten()
        if len(ok) == 0: continue
        Z = z[gi, ok].double()
        K = Z @ Z.T + a * torch.eye(len(ok), dtype=Z.dtype)
        full = torch.logdet(K)
        for jj, j in enumerate(ok.tolist()):
            keep = [q for q in range(len(ok)) if q != jj]
            sub = torch.logdet(K[keep][:, keep]) if keep else torch.tensor(0.0, dtype=Z.dtype)
            bonus[gi, j] = ((full - sub - math.log(a)) / (math.log(1 + a) - math.log(a))).clamp(0, 1)
    return bonus


def test_loo_eigen():
    torch.manual_seed(0)
    z = F.normalize(torch.randn(40, 8, 16), dim=-1)
    z[3, 1] = z[3, 2]  # exact duplicate -> ~0 bonus
    r = (torch.rand(40, 8) > 0.3).float(); r[3, 1:3] = 1
    for a in [1e-2, 1e-1]:
        assert torch.allclose(B.loo_eigen_bonus(z, r, a), loo_eigen_ref(z, r, a), atol=1e-6)
    b = B.loo_eigen_bonus(z, r, 1e-2)
    # with ridge a, an exact duplicate gets ~log(2)/log(1/a + 1), and less than any non-duplicate
    assert b[3, 1] < 0.2 and b[3, 1] < b[r > 0].sort().values[2]


def test_fake():
    torch.manual_seed(1)
    g = torch.randn(5, 8, 30); ok = torch.tensor([True, False, True, True, False])
    out = B.fake_reward_adv(g, ok)
    for gi in range(5):
        s = (g[gi] - g[gi].mean(0, keepdim=True)).norm(dim=-1)
        ref = (s - s.min()) / (s.max() - s.min()) if ok[gi] else torch.zeros(8)
        assert torch.allclose(out[gi], ref, atol=1e-6)


if __name__ == "__main__":
    test_loo_eigen(); test_fake(); print("ok")
