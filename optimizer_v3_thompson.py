"""
Optimizer v3 -- Thompson Sampling with correct objective signs.
EEL 71090 -- Project 8
Authors: Sohom Sarkar (B23EE1099), Rudra Khokhani (B23EE1036)

Thompson Sampling (TS) is an alternative to UCB that handles the
exploration-exploitation tradeoff by sampling from the posterior directly.
For a Random Forest, the posterior sample is approximated by randomly picking
one tree and using its prediction as the "sample" for that query.

The idea: at each query, for each candidate design, draw one tree at random
from each of the three RF surrogates and use those predictions as the
"sampled" PPA values.  Then find the Pareto front of the sampled values
and pick from it.

TS is generally better calibrated than UCB in low-dimensional problems, but
here the issue is still the objective signs: with correct signs, TS also
steers toward small efficient designs that don't contribute much to PHV.

We also added exact WFG hypervolume contribution in this version (replacing
the span product approximation from v1/v2).

Result: roughly same as v2, also worse than v1.
PHV at q=30: 26.65
PHV at q=50: 26.65 (partial plateau)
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
BATCH         = 3
TOP_K         = 1500

OBJ_SIGN = np.array([1.0, -1.0, -1.0])


class RFThompsonOptimizer(AbstractOptimizer):
    """
    Thompson Sampling version: instead of computing UCB = mean + kappa*std,
    we sample a single tree prediction for each design and use that as our
    acquisition value.  The intuition is that each tree represents a plausible
    model of reality, and by selecting the design that looks best under a
    randomly sampled model, we naturally balance exploration and exploitation.

    In practice, for this benchmark the performance is similar to UCB with
    correct signs -- and both are worse than all-maximize UCB.
    """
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

    def _thompson_sample(self, Xs):
        """
        Thompson Sampling acquisition: for each objective, pick a random tree
        and use its prediction as the acquisition value.

        This is equivalent to sampling one realization from the RF posterior
        distribution over functions.
        """
        cols = []
        for j, rf in enumerate(self.models):
            # sample one tree at random for this query
            tree = rf.estimators_[np.random.randint(len(rf.estimators_))]
            preds = tree.predict(Xs)
            # apply objective sign so that all acquisition values should be maximized
            cols.append(OBJ_SIGN[j] * preds)
        return np.column_stack(cols)

    def _thompson_batch(self, Xs, batch_size):
        """
        Generate a batch via multiple independent Thompson samples.
        Each sample in the batch uses a fresh random tree draw, which provides
        natural diversity without explicit batch diversity penalties.
        """
        all_selected = set()
        for _ in range(batch_size * 4):   # oversample to ensure we get enough unique
            if len(all_selected) >= batch_size:
                break
            acq = self._thompson_sample(Xs)
            # find the best unselected design under this sample
            for rank in np.argsort(-acq.sum(axis=1)):
                if rank not in all_selected:
                    all_selected.add(int(rank))
                    break
        return list(all_selected)[:batch_size]

    @staticmethod
    def _pareto_indices_topk(Y, top_k=TOP_K):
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

    def _hv_contributions(self, Y_pareto):
        """Exact WFG leave-one-out HV contribution."""
        n = len(Y_pareto)
        if n == 1:
            return np.ones(1)
        if n > 60:
            k = 20
            keep = set()
            for j in range(Y_pareto.shape[1]):
                keep.update(np.argpartition(Y_pareto[:, j], -k)[-k:].tolist())
            Y_pareto = Y_pareto[np.array(sorted(keep))[:60]]
            n = len(Y_pareto)
        total    = self._hv_comp.compute(Y_pareto.tolist())
        contribs = np.zeros(n)
        for i in range(n):
            rest = np.delete(Y_pareto, i, axis=0)
            contribs[i] = total - (self._hv_comp.compute(rest.tolist()) if len(rest) else 0.0)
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

        Xs = self._all_scaled()[unq]

        # use Thompson Sampling to get a batch of diverse candidates
        ts_local = self._thompson_batch(Xs, BATCH * 5)
        if not ts_local:
            ts_local = list(range(min(BATCH * 5, len(unq))))

        # then pick from the TS candidates by exact HV contribution
        # (compute a mean UCB for ranking purposes)
        cols = []
        for j, rf in enumerate(self.models):
            tp = np.array([t.predict(Xs[ts_local]) for t in rf.estimators_])
            cols.append(OBJ_SIGN[j] * tp.mean(axis=0))
        Y_ts = np.column_stack(cols)

        pareto_local = self._pareto_indices_topk(Y_ts, top_k=min(TOP_K, len(ts_local)))
        if len(pareto_local) == 0:
            pareto_local = np.arange(min(BATCH, len(ts_local)))

        Y_pareto = Y_ts[pareto_local]
        contribs = self._hv_contributions(Y_pareto)
        order    = np.argsort(-contribs)

        chosen = []
        for rank in order:
            if len(chosen) == BATCH:
                break
            gidx = int(unq[ts_local[pareto_local[rank]]])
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
    experiment(RFThompsonOptimizer)
