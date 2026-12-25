"""The three training regimes. All draw from one pool of training episodes and emit windows of L timesteps.

batch(B) -> (idx (B,L) int64 global step indices into pool.obs/pool.act, mask (B,L) bool loss mask).
No task ids / boundary tokens ever leave this module: a sequence is just concatenated steps.
"""
import numpy as np

L_DEFAULT = 384
BURST_MEAN = 4.0


class Sampler:
    def __init__(self, pool, regime, L=L_DEFAULT, seed=0, n_streams=32, eps_per_stream=2000):
        assert regime in ("packed", "bursty", "shuffled", "vector")
        self.pool, self.regime, self.L = pool, regime, L
        self.rng = np.random.default_rng(seed)
        E = len(pool)
        self.task_eps = [np.flatnonzero(pool.task == t) for t in range(len(pool.task_names))]
        self.ep_of_step = np.repeat(np.arange(E), pool.length)
        self.n_cycled = 0  # packed sequences that had to repeat episodes because the task is shorter than L
        self.n_vec_cycled = 0   # vector sequences whose other-episodes were shorter than L in total, so they repeated
        self.n_vec_demo_in_seq = 0  # vector sequences that had to contain the demo episode (task has a single episode)
        self.streams = []
        if regime in ("bursty", "shuffled"):
            for _ in range(n_streams):
                eps = self._bursty_eps(eps_per_stream) if regime == "bursty" else self.rng.integers(0, E, eps_per_stream)
                idx = np.concatenate([np.arange(pool.start[e], pool.start[e + 1]) for e in eps]).astype(np.int32)
                self.streams.append(dict(eps=np.asarray(eps), idx=idx))

    def _task_draw(self):  # task probability proportional to its number of episodes (= uniform pool episode)
        return int(self.pool.task[self.rng.integers(len(self.pool))])

    def _burst(self, t, n):
        """n episodes of task t, different object starts, no repeats until the task's episodes are exhausted."""
        out = []
        while len(out) < n:
            out += list(self.rng.permutation(self.task_eps[t]))
        return out[:n]

    def _bursty_eps(self, n_eps):
        eps, prev = [], -1
        while len(eps) < n_eps:
            t = self._task_draw()
            while t == prev and len(self.task_eps) > 1:
                t = self._task_draw()
            eps += self._burst(t, int(self.rng.geometric(1.0 / BURST_MEAN)))
            prev = t
        return eps[:n_eps]

    def _packed_one(self):
        pool, L = self.pool, self.L
        while True:
            t = self._task_draw()
            perm = list(self.rng.permutation(self.task_eps[t]))
            if pool.length[perm[0]] >= L:
                continue  # the loss-masked first episode would fill the whole sequence
            seq, n, k, cycled = [], 0, 0, False
            while n < L:
                if k == len(perm):
                    perm += list(self.rng.permutation(self.task_eps[t])); cycled = True
                e = perm[k]; k += 1
                seq.append(np.arange(pool.start[e], pool.start[e + 1])); n += pool.length[e]
            self.n_cycled += cycled
            idx = np.concatenate(seq)[:L]
            mask = np.arange(L) >= pool.length[perm[0]]
            return idx, mask

    def _vector_one(self):
        """One demo episode of a task + consecutive OTHER episodes of the same task filling L steps."""
        pool, L = self.pool, self.L
        t = self._task_draw()
        eps = self.task_eps[t]
        d = int(eps[self.rng.integers(len(eps))])
        others = [int(e) for e in eps if e != d]
        if not others:  # only possible for a single-episode task
            others = [d]; self.n_vec_demo_in_seq += 1
        seq, n, k, perm, cycled = [], 0, 0, list(self.rng.permutation(others)), False
        while n < L:
            if k == len(perm):
                perm += list(self.rng.permutation(others)); cycled = True
            e = perm[k]; k += 1
            seq.append(np.arange(pool.start[e], pool.start[e + 1])); n += pool.length[e]
        self.n_vec_cycled += cycled
        return d, np.concatenate(seq)[:L]

    def batch_vector(self, B):
        """-> idx (B,L) policy steps, demo_idx (B,Dmax) padded with 0, demo_mask (B,Dmax) bool."""
        out = [self._vector_one() for _ in range(B)]
        idx = np.stack([o[1] for o in out])
        D = max(self.pool.length[o[0]] for o in out)
        demo_idx, demo_mask = np.zeros((B, D), np.int64), np.zeros((B, D), bool)
        for b, (d, _) in enumerate(out):
            n = self.pool.length[d]
            demo_idx[b, :n] = np.arange(self.pool.start[d], self.pool.start[d + 1]); demo_mask[b, :n] = True
        return idx, demo_idx, demo_mask

    def batch(self, B):
        assert self.regime != "vector", "use batch_vector"
        L = self.L
        if self.regime == "packed":
            out = [self._packed_one() for _ in range(B)]
            return np.stack([o[0] for o in out]), np.stack([o[1] for o in out])
        idx = np.empty((B, L), np.int64)
        for b in range(B):
            s = self.streams[self.rng.integers(len(self.streams))]["idx"]
            off = self.rng.integers(0, len(s) - L + 1)
            idx[b] = s[off:off + L]
        return idx, np.ones((B, L), bool)
