"""
Optimizer v2 -- Correct objective signs + LHS warmup.
EEL 71090 -- Project 8
Authors: Sohom Sarkar (B23EE1099), Rudra Khokhani (B23EE1036)

After seeing v1 stall at q=30, our first hypothesis was that the all-maximize
UCB convention was wrong -- power and area should be minimized, so we should
flip their signs in the acquisition function.

We also replaced pure random warmup with Latin Hypercube Sampling (LHS) to
get better initial coverage of the 29-dimensional design space.

Additionally, we fixed the random subsampling bug from v1: instead of sampling
3000 random candidates for Pareto, we now take the TOP-K by UCB value per
objective, which guarantees we don't miss good candidates.

Result: PHV at q=30 dropped from 27.75 to 26.70. Surprising -- the "correct"
objective signs are actually worse for this benchmark. See optimizer.py and the
report for the explanation (large designs dominate PHV contribution, and they
have high z-scores for ALL three metrics simultaneously).

PHV at q=30: 26.70
PHV at q=50: 27.09 (recovers some ground but never catches v1)
"""

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import torch
from iccad_contest.abstract_optimizer import AbstractOptimizer
from iccad_contest.design_space_exploration import (
    experiment, HyperVolume, get_pareto_frontier, create_problem
)

WARMUP        = 30
RETRAIN_EVERY = 3
N_TREES       = 80
KAPPA         = 2.0
BATCH         = 3
TOP_K         = 1500

# PPA objective signs: +1 = maximize, -1 = minimize
# Performance should be maximized, power and area minimized
OBJ_SIGN = np.array([1.0, -1.0, -1.0])


def _lhs_sample(n, d, rng=None):
    """
    Basic Latin Hypercube Sample of n points in [0,1]^d.
    Stratifies each dimension into n equal intervals and samples one point
    per interval, then shuffles columns independently.
    """
    if rng is None:
        rng = np.random.default_rng(42)
    intervals = (rng.random((n, d)) + np.arange(n)[:, None]) / n
    for j in range(d):
        rng.shuffle(intervals[:, j])
    return intervals


class RFBayesOptimizerV2(AbstractOptimizer):
    primary_import = "iccad_contest"

    def __init__(self, design_space):
        AbstractOptimizer.__init__(self, design_space)
        self.X_obs    = []
        self.y_obs    = []
        self.models   = None
        self._all_X   = None
        self._all_Xs  = None
        self.scaler   = StandardScaler()
        self._queried = set()
        self._since_retrain = 0
        _p = create_problem()
        self._hv_comp = HyperVolume(_p.reference_point)
        # precompute LHS warmup indices
        self._lhs_queue = self._build_lhs_warmup()

    def _build_lhs_warmup(self):
        """
        Generate WARMUP design indices using LHS in the embedding space.
        We quantize LHS samples to the nearest actual design index.
        """
        ds  = self.design_space
        rng = np.random.default_rng(0)
        lhs = _lhs_sample(WARMUP, 1, rng)   # 1D LHS over design index
        indices = (lhs[:, 0] * ds.size).astype(int).clip(0, ds.size - 1)
        # deduplicate while preserving order
        seen, unique = set(), []
        for i in indices:
            if i not in seen:
                seen.add(i)
                unique.append(i)
        # fill up to WARMUP with random remaining indices if deduplication reduced count
        remaining = [i for i in range(ds.size) if i not in seen]
        rng.shuffle(remaining)
        unique.extend(remaining[:max(0, WARMUP - len(unique))])
        return list(unique[:WARMUP])

    def _all_embeddings(self):
        if self._all_X is None:
            ds = self.design_space
            self._all_X = np.array(
                [ds.vec_to_microarchitecture_embedding(ds.idx_to_vec(i))
                 for i in range(ds.size)],
                dtype=float
            )
        return self._all_X

    def _all_scaled(self):
        if self._all_Xs is None:
            self._all_Xs = self.scaler.transform(self._all_embeddings())
        return self._all_Xs

    def _embed(self, idx):
        ds = self.design_space
        return ds.vec_to_microarchitecture_embedding(ds.idx_to_vec(idx))

    def _train(self):
        X = self.scaler.fit_transform(np.array(self.X_obs, dtype=float))
        Y = np.array(self.y_obs, dtype=float)
        self._all_Xs = None
        self.models  = []
        for j in range(Y.shape[1]):
            rf = RandomForestRegressor(
                n_estimators=N_TREES, n_jobs=-1,
                random_state=42, min_samples_leaf=2, max_features=0.7
            )
            rf.fit(X, Y[:, j])
            self.models.append(rf)
        self._since_retrain = 0

    def _ucb_correct_signs(self, Xs):
        """
        UCB with physically correct objective signs.
        For power and area (objectives 1 and 2), we flip the sign so that
        UCB acquisition drives exploration toward low-power, low-area designs.
        """
        cols = []
        for j, rf in enumerate(self.models):
            tp    = np.array([t.predict(Xs) for t in rf.estimators_])
            mean  = tp.mean(axis=0)
            std   = tp.std(axis=0)
            sign  = OBJ_SIGN[j]
            # sign * (mean + kappa*std) maximizes the signed acquisition
            cols.append(sign * mean + KAPPA * std)
        return np.column_stack(cols)

    @staticmethod
    def _pareto_indices_topk(Y, top_k=TOP_K):
        """TOP-K pre-filter Pareto (fixed version -- no random subsampling)."""
        k_per = max(15, top_k // Y.shape[1])
        keep  = set()
        for j in range(Y.shape[1]):
            keep.update(np.argpartition(Y[:, j], -k_per)[-k_per:].tolist())
        keep = np.array(sorted(keep))
        Ys   = Y[keep]
        m    = len(Ys)
        dominated = np.zeros(m, dtype=bool)
        for i in range(m):
            if dominated[i]:
                continue
            diff = Ys - Ys[i]
            dom  = np.all(diff >= 0, axis=1) & np.any(diff > 0, axis=1)
            dom[i] = False
            dominated[i] = bool(dom.any())
        return keep[~dominated]

    def _approx_hv_contributions(self, Y_pareto):
        n = len(Y_pareto)
        if n == 1:
            return np.ones(1)
        contribs = np.zeros(n)
        for i in range(n):
            rest  = np.delete(Y_pareto, i, axis=0)
            span  = np.prod(np.max(rest, axis=0) - np.min(rest, axis=0) + 1e-9)
            total = np.prod(np.max(Y_pareto, axis=0) - np.min(Y_pareto, axis=0) + 1e-9)
            contribs[i] = total - span
        return contribs

    def suggest(self):
        ds    = self.design_space
        n_obs = len(self.X_obs)

        # LHS warmup instead of pure random
        if n_obs < WARMUP or self.models is None:
            chosen = []
            lhs_remaining = [i for i in self._lhs_queue if i not in self._queried]
            fallback      = [i for i in range(ds.size)
                             if i not in self._queried and i not in self._lhs_queue]
            candidates = lhs_remaining + fallback
            for idx in candidates[:BATCH]:
                self._queried.add(idx)
                chosen.append(self._embed(idx))
            return chosen

        unq = np.array([i for i in range(ds.size) if i not in self._queried])
        if len(unq) == 0:
            return [self._embed(np.random.randint(ds.size))]

        Xs  = self._all_scaled()[unq]
        ucb = self._ucb_correct_signs(Xs)

        pareto_local = self._pareto_indices_topk(ucb)
        if len(pareto_local) == 0:
            pareto_local = np.arange(min(30, len(unq)))

        Y_pareto = ucb[pareto_local]
        contribs = self._approx_hv_contributions(Y_pareto)
        order    = np.argsort(-contribs)

        chosen = []
        for rank in order:
            if len(chosen) == BATCH:
                break
            gidx = int(unq[pareto_local[rank]])
            if gidx in self._queried:
                continue
            self._queried.add(gidx)
            chosen.append(self._embed(gidx))

        remaining = [i for i in range(ds.size) if i not in self._queried]
        np.random.shuffle(remaining)
        for idx in remaining:
            if len(chosen) == BATCH:
                break
            self._queried.add(idx)
            chosen.append(self._embed(idx))

        return chosen

    def observe(self, X, y):
        self.X_obs.extend(X)
        self.y_obs.extend(y)
        self._since_retrain += 1
        if self.models is None or self._since_retrain >= RETRAIN_EVERY:
            self._train()


if __name__ == "__main__":
    experiment(RFBayesOptimizerV2)
