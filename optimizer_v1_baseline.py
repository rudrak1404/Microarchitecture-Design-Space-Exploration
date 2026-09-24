"""
Optimizer v1 -- Baseline implementation.
EEL 71090 -- Project 8
Authors: Sohom Sarkar (B23EE1099), Rudra Khokhani (B23EE1036)

This is our starting point. We built this directly from the contest baseline
description and got it working, then tried to improve it.

What this does:
- Warmup: 30 random evaluations (10 queries x batch=3)
- Surrogate: Random Forest, one per PPA objective, StandardScaler features
- Acquisition: UCB with all-maximize convention (kappa=2.0)
- Pareto computation: random subsample 3000 candidates, then exact Pareto
- Batch selection: approximate HV contribution via span product
- No plateau recovery

Problem: stalls completely after q=30. The surrogate converges on a narrow
peak and the span-product HV approximation keeps ranking the same candidates
highest even after they're already queried (or their neighborhood is saturated).

PHV at q=30: 27.75
PHV at q=50: 27.75 (no improvement at all after warmup)
Best contest score: 183.3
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
SUBSAMPLE     = 3000   # random subsampling before Pareto -- this was the bug


class RFBayesOptimizerV1(AbstractOptimizer):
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

    def _ucb(self, Xs):
        cols = []
        for rf in self.models:
            tp = np.array([t.predict(Xs) for t in rf.estimators_])
            cols.append(tp.mean(axis=0) + KAPPA * tp.std(axis=0))
        return np.column_stack(cols)

    @staticmethod
    def _pareto_mask(Y):
        """
        Pareto front on a random subsample of SUBSAMPLE candidates.
        BUG: this misses designs that aren't sampled, causing the optimizer
        to repeatedly evaluate suboptimal regions after the surrogate converges.
        """
        n = len(Y)
        if n > SUBSAMPLE:
            sub = np.random.choice(n, SUBSAMPLE, replace=False)
        else:
            sub = np.arange(n)
        Ys = Y[sub]
        m  = len(Ys)
        dominated = np.zeros(m, dtype=bool)
        for i in range(m):
            if dominated[i]:
                continue
            diff = Ys - Ys[i]
            dom  = np.all(diff >= 0, axis=1) & np.any(diff > 0, axis=1)
            dom[i] = False
            dominated[i] = bool(dom.any())
        return sub[~dominated]

    def _approx_hv_contributions(self, Y_pareto):
        """
        Approximate HV contribution via bounding box span product.
        Fast but gives wrong rankings when Pareto points are unevenly spread.
        """
        n = len(Y_pareto)
        if n == 1:
            return np.ones(1)
        contribs = np.zeros(n)
        for i in range(n):
            rest = np.delete(Y_pareto, i, axis=0)
            span = np.prod(np.max(rest, axis=0) - np.min(rest, axis=0) + 1e-9)
            total_span = np.prod(np.max(Y_pareto, axis=0) - np.min(Y_pareto, axis=0) + 1e-9)
            contribs[i] = total_span - span
        return contribs

    def suggest(self):
        ds    = self.design_space
        n_obs = len(self.X_obs)

        if n_obs < WARMUP or self.models is None:
            chosen    = []
            remaining = [i for i in range(ds.size) if i not in self._queried]
            picks     = np.random.choice(remaining, min(BATCH, len(remaining)), replace=False)
            for idx in picks:
                self._queried.add(int(idx))
                chosen.append(self._embed(int(idx)))
            return chosen

        unq = np.array([i for i in range(ds.size) if i not in self._queried])
        if len(unq) == 0:
            return [self._embed(np.random.randint(ds.size))]

        Xs  = self._all_scaled()[unq]
        ucb = self._ucb(Xs)

        pareto_local = self._pareto_mask(ucb)
        if len(pareto_local) == 0:
            pareto_local = np.arange(min(BATCH, len(unq)))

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
    experiment(RFBayesOptimizerV1)
