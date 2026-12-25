"""Feasibility smoke test: small causal transformer on random data, steps/sec on MPS vs CPU."""
import time, sys, torch, torch.nn as nn, mujoco, numpy as np


class Tiny(nn.Module):
    def __init__(s, d=256, L=6, h=4, vocab_in=40, out=4, T=256):
        super().__init__()
        s.inp = nn.Linear(vocab_in, d); s.pos = nn.Parameter(torch.zeros(T, d))
        layer = nn.TransformerEncoderLayer(d, h, 4 * d, 0.0, batch_first=True, norm_first=True)
        s.enc = nn.TransformerEncoder(layer, L); s.out = nn.Linear(d, out)

    def forward(s, x):
        T = x.shape[1]
        m = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)
        return s.out(s.enc(s.inp(x) + s.pos[:T], mask=m, is_causal=True))


def bench(dev, seconds=40, B=32, T=256):
    torch.manual_seed(0)
    m = Tiny().to(dev); opt = torch.optim.AdamW(m.parameters(), 3e-4)
    n = sum(p.numel() for p in m.parameters())
    x = torch.randn(B, T, 40, device=dev); y = torch.randn(B, T, 4, device=dev)
    sync = torch.mps.synchronize if dev == "mps" else (lambda: None)
    for _ in range(3):
        loss = ((m(x) - y) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    sync(); t0 = time.time(); k = 0
    while time.time() - t0 < seconds:
        x = torch.randn(B, T, 40, device=dev)
        loss = ((m(x) - y) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step(); k += 1
    sync(); dt = time.time() - t0
    return n, k / dt, loss.item()


print("torch", torch.__version__, "mujoco", mujoco.__version__, "mps available:", torch.backends.mps.is_available())
for dev in ["mps", "cpu"]:
    n, sps, loss = bench(dev)
    print(f"{dev}: params={n/1e6:.2f}M  {sps:.2f} steps/s  (batch 32 x seq 256 = {sps*32*256:,.0f} tokens/s) final loss {loss:.3f}")
