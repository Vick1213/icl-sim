"""Causal transformer over interleaved (observation, action) tokens. Action predicted from the observation token."""
import copy, math
import torch, torch.nn as nn, torch.nn.functional as F
from iclsim.mw import OBS_DIM, ACT_DIM


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, causal=True, key_mask=None):
        """causal=True is the policy path. For the bidirectional encoder: causal=False and key_mask (B,T) bool, True = real token."""
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        if causal:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=None if key_mask is None else key_mask[:, None, None, :])
        a = a.transpose(1, 2).reshape(B, T, D)
        x = x + self.proj(a)
        return x + self.mlp(self.ln2(x))


class Policy(nn.Module):
    def __init__(self, L=384, d=256, layers=6, heads=4):
        super().__init__()
        self.L = L
        self.obs_in, self.act_in = nn.Linear(OBS_DIM, d), nn.Linear(ACT_DIM, d)
        self.pos = nn.Embedding(2 * L, d)  # learned, over the 2L tokens of the window
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, ACT_DIM)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def forward(self, obs, act, return_act_hidden=False, z_tok=None, obs_add=None, act_mask=None):
        """obs (B,T,36) normalised, act (B,T,4), T <= L. Returns predicted actions (B,T,4); pred[:,t] sees obs[:t+1], act[:t].
        With return_act_hidden also returns the action-token outputs (B,T,d); h[:,t] sees obs[:t+1], act[:t+1].
        z_tok (B,d), optional: one extra token placed before the context (no position embedding; the other tokens keep
        positions 0..2T-1). Its output is dropped, so the returned shapes are unchanged. None = original behaviour.
        obs_add (B,d), optional: added to the embedding of every observation token (z_inject='all').
        act_mask (mask (B,) bool, emb (d,)), optional: sequences with mask True get `emb` instead of the embedding of
        every action token (act_drop). Targets/loss are the caller's business."""
        B, T, _ = obs.shape
        eo, ea = self.obs_in(obs), self.act_in(act)
        if obs_add is not None:
            eo = eo + obs_add[:, None]
        if act_mask is not None:
            ea = torch.where(act_mask[0][:, None, None], act_mask[1].expand_as(ea), ea)
        x = torch.stack([eo, ea], 2).reshape(B, 2 * T, -1)
        x = x + self.pos(torch.arange(2 * T, device=obs.device))
        if z_tok is not None:
            x = torch.cat([z_tok[:, None], x], 1)
        for blk in self.blocks:
            x = blk(x)
        h = self.ln(x)
        if z_tok is not None:
            h = h[:, 1:]
        out = self.head(h[:, 0::2])
        return (out, h[:, 1::2]) if return_act_hidden else out


class DemoEncoder(nn.Module):
    """Bidirectional transformer over one demonstration episode's interleaved (obs, act) tokens, mean-pooled over valid
    tokens, then a linear layer to z_dim numbers (the task vector). Padding never influences valid tokens."""
    def __init__(self, z_dim, max_len=512, d=256, layers=2, heads=4, pool="mean"):
        super().__init__()
        assert pool in ("mean", "attn", "last")
        self.z_dim, self.pool, self.heads, self.last_steps = z_dim, pool, heads, 8
        self.obs_in, self.act_in = nn.Linear(OBS_DIM, d), nn.Linear(ACT_DIM, d)
        self.pos = nn.Embedding(2 * max_len, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, z_dim)
        self.apply(Policy._init)
        if pool == "attn":  # one learned query attends over the output tokens (created after init: other pools unchanged)
            self.query = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            self.kv = nn.Linear(d, 2 * d)
            Policy._init(self.kv)

    def forward(self, obs, act, mask):
        """obs (B,T,36) normalised, act (B,T,4), mask (B,T) bool (True = real timestep). Returns (B,z_dim)."""
        B, T, _ = obs.shape
        x = torch.stack([self.obs_in(obs), self.act_in(act)], 2).reshape(B, 2 * T, -1)
        x = x + self.pos(torch.arange(2 * T, device=obs.device))
        km = mask.repeat_interleave(2, dim=1)
        for blk in self.blocks:
            x = blk(x, causal=False, key_mask=km)
        h = self.ln(x)
        if self.pool == "attn":
            B2, T2, D = h.shape
            k, v = self.kv(h).view(B2, T2, 2, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
            q = self.query.expand(B2, -1, -1).view(B2, 1, self.heads, D // self.heads).transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=km[:, None, None, :])
            return self.out(a.transpose(1, 2).reshape(B2, D))
        if self.pool == "last":  # only the final `last_steps` valid timesteps (both tokens of each)
            pos = torch.arange(T, device=mask.device)[None]
            km = (mask & (pos >= mask.sum(1, keepdim=True) - self.last_steps)).repeat_interleave(2, dim=1)
        w = km.to(h.dtype)[..., None]
        return self.out((h * w).sum(1) / w.sum(1))


class VectorModel(nn.Module):
    """Demonstration -> task vector (z_dim numbers) -> projected to one token -> causal policy. The policy never sees the demo."""
    def __init__(self, z_dim, L=384, max_demo_len=512, pool="mean", z_inject="prefix", act_drop=0.0):
        super().__init__()
        assert z_inject in ("prefix", "all")
        self.z_dim, self.z_inject, self.act_drop = z_dim, z_inject, act_drop
        self.encoder = DemoEncoder(z_dim, max_len=max_demo_len, pool=pool)
        self.z_proj = nn.Linear(z_dim, 256)
        self.policy = Policy(L=L)
        Policy._init(self.z_proj)
        # optional modules are created last and only when enabled, so default configs keep their random stream
        if z_inject == "all":  # z -> added to every live observation-token embedding (in addition to the prefix token)
            self.z_inj = nn.Linear(z_dim, 256)
            Policy._init(self.z_inj)
        if act_drop > 0:  # learned embedding that replaces all action-token inputs of a dropped sequence (training only)
            self.act_mask_emb = nn.Parameter(torch.randn(256) * 0.02)

    @classmethod
    def from_ckpt(cls, ck, load_policy=True):
        """Rebuild from a train.py checkpoint dict (old checkpoints without z_inject/act_drop = prefix / 0)."""
        vm = cls(ck["z_dim"], L=ck["L"], max_demo_len=ck["max_demo_len"], pool=ck.get("pool", "mean"),
                 z_inject=ck.get("z_inject", "prefix"), act_drop=ck.get("act_drop", 0.0))
        vm.encoder.load_state_dict(ck["encoder"])
        if load_policy:
            vm.policy.load_state_dict(ck["model"]); vm.z_proj.load_state_dict(ck["z_proj"])
            if vm.z_inject == "all":
                vm.z_inj.load_state_dict(ck["z_inj"])
            if vm.act_drop > 0:
                vm.act_mask_emb.data.copy_(ck["act_mask_emb"])
        return vm

    def extra_state(self):
        """Checkpoint entries for the optional modules."""
        d = dict(z_inject=self.z_inject, act_drop=self.act_drop)
        if self.z_inject == "all":
            d["z_inj"] = self.z_inj.state_dict()
        if self.act_drop > 0:
            d["act_mask_emb"] = self.act_mask_emb.detach().cpu()
        return d

    def encode(self, obs, act, mask):
        return self.encoder(obs, act, mask)

    def act(self, obs, act, z):
        return self.policy(obs, act, z_tok=self.z_proj(z), obs_add=self.z_inj(z) if self.z_inject == "all" else None)

    def act_train(self, obs, act, z, drop):
        """Training path with action dropout: drop (B,) bool, True = replace this sequence's action-token inputs by the mask embedding."""
        return self.policy(obs, act, z_tok=self.z_proj(z), obs_add=self.z_inj(z) if self.z_inject == "all" else None,
                           act_mask=(drop, self.act_mask_emb))


class Aux(nn.Module):
    """Optional auxiliary next-observation objective, read from the action token's output at time t (target: obs t+1).
    Kept outside Policy so the trunk, its state_dict and evaluation are unchanged.
      mode 'obs':  linear head -> normalised obs[t+1], L1.
      mode 'jepa': MLP predictor -> embedding of obs[t+1] from an EMA copy of policy.obs_in + parameter-free layer norm
                   (stop-gradient), smooth L1."""
    def __init__(self, mode, policy, ema_decay=0.996):
        super().__init__()
        assert mode in ("obs", "jepa")
        self.mode, self.decay = mode, ema_decay
        d = policy.head.in_features
        if mode == "obs":
            self.pred = nn.Linear(d, OBS_DIM)
        else:
            self.pred = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
            self.ema_obs_in = copy.deepcopy(policy.obs_in).requires_grad_(False)
        self.apply(Policy._init)
        if mode == "jepa":  # re-copy after init so the EMA starts equal to the online embedding
            self.ema_obs_in.load_state_dict(policy.obs_in.state_dict())

    @torch.no_grad()
    def update_ema(self, policy):
        for e, p in zip(self.ema_obs_in.parameters(), policy.obs_in.parameters()):
            e.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)

    def target(self, obs):
        """JEPA target embedding (B,T,d), no gradient."""
        with torch.no_grad():
            return F.layer_norm(self.ema_obs_in(obs), (self.ema_obs_in.out_features,))

    def loss(self, h, obs, mask):
        """h (B,T,d) action-token outputs, obs (B,T,36) normalised, mask (B,T) bool. Position T-1 has no target and is dropped.
        Returns (loss, target_std_per_dim or None)."""
        m = mask[:, :-1].to(h.dtype)
        out = self.pred(h[:, :-1])
        if self.mode == "obs":
            per, std = (out - obs[:, 1:]).abs().mean(-1), None
        else:
            tgt = self.target(obs[:, 1:])
            per, std = F.smooth_l1_loss(out, tgt, reduction="none").mean(-1), tgt.flatten(0, 1).std(0)
        return (per * m).sum() / m.sum(), std


def n_params(m):
    return sum(p.numel() for p in m.parameters())
