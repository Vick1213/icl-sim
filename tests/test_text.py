import numpy as np, torch
from iclsim import text as X, tasks as T


def test_tokenizer_roundtrips_unseen_coordinates():
    tok = X.Tokenizer()
    s = "push the puck to x -4.5 y 80.6 z 2.0"
    ids = tok.encode(s)
    assert tok.unk not in ids
    assert tok.decode(ids).replace(" ", "") == s.replace(" ", "")  # numbers are split to chars, nothing lost
    assert tok.decode(tok.encode("x -12.3 y 0.7 z 99.9")) == "x - 1 2 . 3 y 0 . 7 z 9 9 . 9"
    for env in T.DEC_TRAIN + T.PLAIN_TRAIN:
        for sp in ("train", "heldout"):
            assert tok.unk not in tok.encode(X.instruction(env, [-0.0731, 0.9123, 0.2417], np.random.default_rng(0), sp))


def test_instruction_deterministic_and_has_goal():
    g = [0.04495, 0.80613, 0.25]
    for env in T.DEC_TRAIN:
        a = [X.instruction(env, g, np.random.default_rng(3), "train") for _ in range(2)]
        assert a[0] == a[1]
        assert "x 4.5 y 80.6 z 25.0" in a[0]
    assert len(X.ENV_PHRASE) == 45 and set(X.ENV_PHRASE) >= set(T.DEC_TRAIN + T.PLAIN_TRAIN)


def test_heldout_templates_disjoint_from_training():
    assert len(X.TRAIN_TEMPLATES) == 4 and len(X.HELDOUT_TEMPLATES) == 2
    assert not set(X.TRAIN_TEMPLATES) & set(X.HELDOUT_TEMPLATES)
    seen = {X.instruction(e, [0.1, 0.5, 0.2], np.random.default_rng(s), "train") for e in X.ENV_PHRASE for s in range(12)}
    held = {X.instruction(e, [0.1, 0.5, 0.2], np.random.default_rng(s), "heldout") for e in X.ENV_PHRASE for s in range(12)}
    assert not seen & held


def test_text_encoder_shape():
    tok = X.Tokenizer()
    m = X.TextEncoder(len(tok.vocab), 5, d=32, layers=1, heads=2)
    ids = tok.batch([X.instruction("reach-v3", [0, 0.6, 0.2], np.random.default_rng(i)) for i in range(3)])
    assert m(ids).shape == (3, 5)
