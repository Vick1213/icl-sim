"""Text instructions for the text->task-vector experiment: generator, tokenizer, small text encoder.

An instruction = env phrase + paraphrase template + goal in centimetres (one decimal). 6 templates: 4 for training
(TRAIN_TEMPLATES), 2 reserved (HELDOUT_TEMPLATES, never used to build training data)."""
import re
import numpy as np, torch
from torch import nn

# env -> (action phrase, preposition introducing the goal coordinates)
ENV_PHRASE = {
    "assembly-v3": ("assemble the nut onto the peg", "with target at"),
    "basketball-v3": ("put the ball in the hoop", "located at"),
    "button-press-topdown-v3": ("press the button from above", "with target at"),
    "button-press-topdown-wall-v3": ("press the button from above behind the wall", "with target at"),
    "button-press-v3": ("press the button", "with target at"),
    "button-press-wall-v3": ("press the button behind the wall", "with target at"),
    "coffee-button-v3": ("press the coffee machine button", "with target at"),
    "coffee-pull-v3": ("pull the coffee mug to", "at"),
    "coffee-push-v3": ("push the coffee mug to", "at"),
    "dial-turn-v3": ("turn the dial", "with target at"),
    "disassemble-v3": ("pull the nut off the peg", "with target at"),
    "door-close-v3": ("close the door", "with target at"),
    "door-open-v3": ("open the door", "with target at"),
    "drawer-close-v3": ("close the drawer", "with target at"),
    "drawer-open-v3": ("open the drawer", "with target at"),
    "faucet-close-v3": ("close the faucet", "with target at"),
    "faucet-open-v3": ("open the faucet", "with target at"),
    "hammer-v3": ("hammer the nail", "with target at"),
    "handle-press-side-v3": ("press the handle from the side", "with target at"),
    "handle-press-v3": ("press the handle down", "with target at"),
    "handle-pull-side-v3": ("pull the handle up from the side", "with target at"),
    "handle-pull-v3": ("pull the handle up", "with target at"),
    "lever-pull-v3": ("pull the lever", "with target at"),
    "peg-insert-side-v3": ("insert the peg into the hole", "located at"),
    "peg-unplug-side-v3": ("unplug the peg from the side", "with target at"),
    "pick-out-of-hole-v3": ("pick the puck out of the hole and lift it to", "at"),
    "pick-place-v3": ("pick up the puck and place it", "at"),
    "pick-place-wall-v3": ("pick up the puck and place it over the wall", "at"),
    "plate-slide-back-side-v3": ("slide the plate out of the cabinet from the side", "with target at"),
    "plate-slide-back-v3": ("slide the plate out of the cabinet", "with target at"),
    "plate-slide-side-v3": ("slide the plate into the cabinet from the side", "with target at"),
    "plate-slide-v3": ("slide the plate into the cabinet", "with target at"),
    "push-back-v3": ("push the puck back to", "at"),
    "push-v3": ("push the puck to", "at"),
    "push-wall-v3": ("push the puck around the wall to", "at"),
    "reach-v3": ("reach", "to"),
    "reach-wall-v3": ("reach over the wall", "to"),
    "shelf-place-v3": ("place the block on the shelf", "at"),
    "soccer-v3": ("kick the ball into the goal", "located at"),
    "stick-pull-v3": ("pull the object with the stick", "with target at"),
    "stick-push-v3": ("push the object with the stick", "to"),
    "sweep-into-v3": ("sweep the cube into the hole", "with target at"),
    "sweep-v3": ("sweep the cube", "to"),
    "window-close-v3": ("close the window", "with target at"),
    "window-open-v3": ("open the window", "with target at"),
}

# overall sentence shape; {a} action phrase, {p} preposition, {g} "x .. y .. z .."
TRAIN_TEMPLATES = [
    "{a} {p} {g}",
    "please {a} {p} {g}",
    "the task is to {a} {p} {g}",
    "target {g} : {a}",
]
HELDOUT_TEMPLATES = [
    "robot , {a} {p} {g} now",
    "i want you to {a} , {p} {g}",
]
TEMPLATES = {"train": TRAIN_TEMPLATES, "heldout": HELDOUT_TEMPLATES}


def fmt_goal(goal_xyz):
    v = [f"{float(g) * 100:.1f}" for g in goal_xyz]
    v = ["0.0" if s == "-0.0" else s for s in v]
    return f"x {v[0]} y {v[1]} z {v[2]}"


def instruction(env, goal_xyz, rng, split="train"):
    """Deterministic given (env, goal, rng state). split: 'train' -> one of the 4 training templates,
    'heldout' -> one of the 2 reserved paraphrase templates."""
    a, p = ENV_PHRASE[env]
    t = TEMPLATES[split][int(rng.integers(len(TEMPLATES[split])))]
    if "{p}" in t and a.endswith((" to", " at")) and p in ("to", "at"):  # avoid "... to at ..."
        p = ""
    s = t.format(a=a, p=p, g=fmt_goal(goal_xyz))
    return re.sub(r"\s+", " ", s).strip()


# ---------------------------------------------------------------- tokenizer
SPECIALS = ["<pad>", "<cls>", "<unk>"]
_TOK = re.compile(r"-?\d+\.\d+|[a-z]+|[:,]")


def tokenize(s):
    """Words stay whole; numbers become sign / digit / '.' characters."""
    out = []
    for m in _TOK.findall(s.lower()):
        if m[0].isdigit() or (m[0] == "-" and len(m) > 1):
            out += list(m)
        else:
            out.append(m)
    return out


def build_vocab():
    words = set()
    for a, p in ENV_PHRASE.values():
        words.update(tokenize(a)); words.update(tokenize(p))
    for t in TRAIN_TEMPLATES + HELDOUT_TEMPLATES:
        words.update(tokenize(t.replace("{a}", "").replace("{p}", "").replace("{g}", "x y z")))
    words.update("0123456789.-")
    return SPECIALS + sorted(words)


class Tokenizer:
    def __init__(self, vocab=None):
        self.vocab = vocab or build_vocab()
        self.idx = {w: i for i, w in enumerate(self.vocab)}
        self.pad, self.cls, self.unk = 0, 1, 2

    def encode(self, s):
        return [self.cls] + [self.idx.get(t, self.unk) for t in tokenize(s)]

    def decode(self, ids):
        return " ".join(self.vocab[i] for i in ids if i not in (self.pad, self.cls))

    def batch(self, strings, max_len=64):
        enc = [self.encode(s)[:max_len] for s in strings]
        T = max(len(e) for e in enc)
        ids = torch.zeros(len(enc), T, dtype=torch.long)
        for i, e in enumerate(enc):
            ids[i, :len(e)] = torch.tensor(e)
        return ids


# ---------------------------------------------------------------- model
class TextEncoder(nn.Module):
    def __init__(self, vocab_size, z_dim, d=128, layers=3, heads=4, max_len=64, ff=4):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d)
        self.pos = nn.Embedding(max_len, d)
        layer = nn.TransformerEncoderLayer(d, heads, ff * d, dropout=0.0, batch_first=True, norm_first=True, activation="gelu")
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, z_dim)

    def forward(self, ids):
        pad = ids == 0
        x = self.emb(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))[None]
        x = self.tf(x, src_key_padding_mask=pad)
        return self.out(self.norm(x[:, 0]))  # CLS pooling


def n_params(m):
    return sum(p.numel() for p in m.parameters())
