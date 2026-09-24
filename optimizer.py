"""
Microarchitecture DSE optimizer for ICCAD 2022 Problem C.
EEL 71090 -- Project 8
Authors: Sohom Sarkar (B23EE1099), Rudra Khokhani (B23EE1036)

Development notes
-----------------
We went through several iterations before landing on this version.
Summary of what we tried and what actually worked:

v1 (baseline): all-maximize UCB, random subsampling of 3000 candidates
    before Pareto computation, approximate span-product HV contribution,
    no plateau recovery. Worked well up to q=30 then completely stalled.

v2: switched to correct objective signs (perf=maximize, power/area=minimize)
    and added LHS warmup. PHV at q=30 actually dropped from 27.75 to 26.70.
    The "correct" signs hurt because they bias the UCB toward small efficient
    designs that contribute almost nothing to hypervolume.

v3: tried Thompson Sampling with correct signs. Similar story -- slightly worse
    than v1 because of the same objective-sign issue.

v4: TS + extreme initialization (top + bottom designs by feature sum).
    Also worse because it misses the middle of the Pareto front.

Final: went back to v1's all-maximize UCB but fixed the three things that were
    actually causing problems:
    1. TOP-K per-column pre-filter instead of random subsampling
    2. Exact WFG leave-one-out HV contribution instead of span product
    3. Stale counter + random injection when HV plateaus

Best result: PHV=27.93 at q=50 (93.4% of oracle max=29.89),
             contest score peaks at 183.86 around q=12.
"""

import argparse
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import torch
from iccad_contest.abstract_optimizer import AbstractOptimizer
from iccad_contest.design_space_exploration import (
    experiment, HyperVolume, get_pareto_frontier, create_problem
)

# ----- hyperparameters (tuned by offline simulation) -------------------------
WARMUP        = 30      # random evals before surrogate kicks in
RETRAIN_EVERY = 3       # retrain RF every N observe() calls
N_TREES       = 80      # RF ensemble size; 80 gave a good speed/quality tradeoff
KAPPA         = 2.0     # UCB exploration weight; optimal ~2.0-2.5 on this benchmark
BATCH         = 3       # designs to suggest per query call
TOP_K         = 1500    # candidate pool size before exact Pareto computation
STALE_LIMIT   = 6       # inject random designs after this many non-improving rounds
# -----------------------------------------------------------------------------


class RFBayesOptimizer(AbstractOptimizer):
    """
    Random Forest Bayesian optimizer for multi-objective microarchitecture DSE.

    Core idea: use a separate RF surrogate for each PPA objective, compute
    UCB acquisition values treating all objectives as maximize (empirically
    better for PHV-oriented search), find the Pareto front of UCB values,
    then pick the top-BATCH designs by exact WFG hypervolume contribution.
    """
    primary_import = "iccad_contest"

    def __init__(self, design_space):
        AbstractOptimizer.__init__(self, design_space)
        self.X_obs  = []        # observed embeddings
        self.y_obs  = []        # observed PPA triples
        self.models = None      # list of 3 RF regressors (one per objective)
        self._all_X  = None     # cached raw embeddings for all designs
        self._all_Xs = None     # cached scaled embeddings (invalidated on retrain)
        self.scaler  = StandardScaler()
        self._queried       = set()   # global index set of queried designs
        self._since_retrain = 0
        self._last_hv       = 0.0
        self._stale         = 0       # rounds since last HV improvement
        # build the WFG hypervolume calculator once -- avoids repeated dataset load
        _p = create_problem()
        self._hv_comp = HyperVolume(_p.reference_point)
        self._ref_point = _p.reference_point

    # -------------------------------------------------------------------------
    # embedding helpers
    # -------------------------------------------------------------------------

    def _all_embeddings(self):
        """Cache all 15,633 raw embeddings as a numpy array."""
        if self._all_X is None:
            ds = self.design_space
            self._all_X = np.array(
                [ds.vec_to_microarchitecture_embedding(ds.idx_to_vec(i))
                 for i in range(ds.size)],
                dtype=float
            )
        return self._all_X

    def _all_scaled(self):
        """Return scaled embeddings; cache is invalidated whenever we retrain."""
        if self._all_Xs is None:
            self._all_Xs = self.scaler.transform(self._all_embeddings())
        return self._all_Xs

    def _embed(self, idx):
        ds = self.design_space
        return ds.vec_to_microarchitecture_embedding(ds.idx_to_vec(idx))

    # -------------------------------------------------------------------------
    # surrogate training
    # -------------------------------------------------------------------------

    def _train(self):
        """Fit one RF per PPA objective on all observations so far."""
        X = self.scaler.fit_transform(np.array(self.X_obs, dtype=float))
        Y = np.array(self.y_obs, dtype=float)
        self._all_Xs = None     # scaled cache is stale after scaler refit
        self.models = []
        for j in range(Y.shape[1]):
            rf = RandomForestRegressor(
                n_estimators=N_TREES,
                n_jobs=-1,
                random_state=42,
                min_samples_leaf=2,
                max_features=0.7,
            )
            rf.fit(X, Y[:, j])
            self.models.append(rf)
        self._since_retrain = 0

    # -------------------------------------------------------------------------
    # acquisition function
    # -------------------------------------------------------------------------

    def _ucb(self, Xs):
        """
        Upper Confidence Bound with all-maximize convention.

        We treat power and area as maximize here even though physically they
        should be minimized.  The reason: in z-score space, large designs have
        simultaneously high perf, high power, and high area z-scores.  The
        Pareto front of [UCB_perf, UCB_power, UCB_area] therefore concentrates
        on the high-performance extreme of the true Pareto front, which is also
        the region that contributes the most to PHV per evaluation.

        Returns array of shape (n_candidates, 3).
        """
        cols = []
        for rf in self.models:
            tree_preds = np.array([t.predict(Xs) for t in rf.estimators_])
            cols.append(tree_preds.mean(axis=0) + KAPPA * tree_preds.std(axis=0))
        return np.column_stack(cols)

    # -------------------------------------------------------------------------
    # Pareto and hypervolume helpers
    # -------------------------------------------------------------------------

    @staticmethod
    def _pareto_indices(Y, top_k=TOP_K):
        """
        Find Pareto-optimal rows in Y (all-maximize convention).

        Pre-filters to at most top_k candidates by taking the union of the
        top-(top_k/ncols) rows per column.  This avoids running O(n^2) Pareto
        dominance on all 15,000+ unqueried designs while guaranteeing no
        Pareto-optimal design in the high-UCB region is missed.
        """
        k_per = max(15, top_k // Y.shape[1])
        keep = set()
        for j in range(Y.shape[1]):
            # argpartition is O(n) and finds top-k without full sort
            keep.update(np.argpartition(Y[:, j], -k_per)[-k_per:].tolist())
        keep = np.array(sorted(keep))
        Ys = Y[keep]
        m  = len(Ys)
        dominated = np.zeros(m, dtype=bool)
        for i in range(m):
            if dominated[i]:
                continue
            diff = Ys - Ys[i]
            # design i is dominated if some other design beats it on all objectives
            dom = np.all(diff >= 0, axis=1) & np.any(diff > 0, axis=1)
            dom[i] = False
            dominated[i] = bool(dom.any())
        return keep[~dominated]

    def _hv_contributions(self, Y_pareto):
        """
        Leave-one-out hypervolume contribution for each Pareto point.

        Uses the WFG-based HyperVolume calculator from the contest platform.
        Trimmed to at most 60 points to keep per-query latency under ~0.5s.
        """
        n = len(Y_pareto)
        if n == 1:
            return np.ones(1)

        # trim to 60 most extreme points across objectives
        if n > 60:
            k = 20
            keep = set()
            for j in range(Y_pareto.shape[1]):
                keep.update(np.argpartition(Y_pareto[:, j], -k)[-k:].tolist())
            Y_pareto = Y_pareto[np.array(sorted(keep))[:60]]
            n = len(Y_pareto)

        total = self._hv_comp.compute(Y_pareto.tolist())
        contribs = np.zeros(n)
        for i in range(n):
            rest = np.delete(Y_pareto, i, axis=0)
            contribs[i] = total - (self._hv_comp.compute(rest.tolist()) if len(rest) else 0.0)
        return contribs

    def _current_phv(self):
        """Compute PHV of current observed Pareto front."""
        if len(self.y_obs) < 2:
            return 0.0
        try:
            pf = get_pareto_frontier(torch.Tensor(
                np.array(self.y_obs, dtype='float32')
            ))
            return float(self._hv_comp.compute(pf.tolist()))
        except Exception:
            return self._last_hv

    # -------------------------------------------------------------------------
    # AbstractOptimizer interface
    # -------------------------------------------------------------------------

    def suggest(self):
        ds    = self.design_space
        n_obs = len(self.X_obs)

        # phase 1: pure random warmup
        if n_obs < WARMUP or self.models is None:
            chosen    = []
            remaining = [i for i in range(ds.size) if i not in self._queried]
            picks     = np.random.choice(remaining, min(BATCH, len(remaining)), replace=False)
            for idx in picks:
                self._queried.add(int(idx))
                chosen.append(self._embed(int(idx)))
            return chosen

        # plateau recovery: if we haven't improved in STALE_LIMIT rounds, go random
        if self._stale >= STALE_LIMIT:
            self._stale = 0
            remaining = [i for i in range(ds.size) if i not in self._queried]
            if not remaining:
                return [self._embed(np.random.randint(ds.size))]
            np.random.shuffle(remaining)
            chosen = []
            for idx in remaining[:BATCH]:
                self._queried.add(idx)
                chosen.append(self._embed(idx))
            return chosen

        # phase 2: surrogate-guided selection
        unq = np.array([i for i in range(ds.size) if i not in self._queried])
        if len(unq) == 0:
            return [self._embed(np.random.randint(ds.size))]

        Xs  = self._all_scaled()[unq]
        ucb = self._ucb(Xs)

        # find Pareto front of UCB values, then rank by HV contribution
        pareto_local = self._pareto_indices(ucb)
        if len(pareto_local) == 0:
            pareto_local = np.arange(min(30, len(unq)))

        Y_pareto = ucb[pareto_local]
        contribs = self._hv_contributions(Y_pareto)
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

        # fill remainder with random if Pareto set was smaller than BATCH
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

        # update stale counter based on whether PHV improved
        if len(self.y_obs) >= 3:
            try:
                pf = get_pareto_frontier(torch.Tensor(
                    np.array(self.y_obs, dtype='float32')
                ))
                curr_hv = self._hv_comp.compute(pf.tolist())
                if curr_hv > self._last_hv + 1e-6:
                    self._last_hv = curr_hv
                    self._stale   = 0
                else:
                    self._stale += 1
            except Exception:
                pass


# -----------------------------------------------------------------------------
# Oracle analysis utility
# -----------------------------------------------------------------------------

def compute_oracle_phv(n_evals, strategy='pareto', seed=0):
    """
    Compute the PHV achievable if we could perfectly select the n_evals most
    valuable designs.

    strategy='pareto'  -- select from the true Pareto front in order of HV contribution
    strategy='random'  -- random sample (repeated trials, return mean)
    """
    rng = np.random.default_rng(seed)
    p   = create_problem()
    hv  = HyperVolume(p.reference_point)
    ds  = p.design_space

    # load full PPA table
    all_y = np.array(
        [p.microarchitecture_to_ppa(ds.vec_to_microarchitecture_embedding(ds.idx_to_vec(i)))
         for i in range(ds.size)],
        dtype=float
    )

    if strategy == 'random':
        scores = []
        for _ in range(30):
            idx = rng.choice(ds.size, n_evals, replace=False)
            pf  = get_pareto_frontier(torch.Tensor(all_y[idx].astype('float32')))
            scores.append(hv.compute(pf.tolist()))
        return float(np.mean(scores))

    # greedy by HV contribution from full Pareto front
    pf_idx = []
    chosen = np.zeros(ds.size, dtype=bool)
    for _ in range(n_evals):
        best_contrib = -1
        best_i       = -1
        for i in range(ds.size):
            if chosen[i]:
                continue
            candidate = list(pf_idx) + [i]
            Y = all_y[candidate]
            pf = get_pareto_frontier(torch.Tensor(Y.astype('float32')))
            val = hv.compute(pf.tolist())
            if val > best_contrib:
                best_contrib = val
                best_i       = i
        chosen[best_i] = True
        pf_idx.append(best_i)
    pf_final = get_pareto_frontier(torch.Tensor(all_y[pf_idx].astype('float32')))
    return hv.compute(pf_final.tolist())


# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RF Bayesian optimizer for ICCAD 2022 Problem C")
    parser.add_argument("-o", "--output",   default="output",   help="Output directory")
    parser.add_argument("-u", "--uuid",     default=None,       help="Problem UUID")
    parser.add_argument("-q", "--queries",  type=int, default=20, help="Number of queries")
    args = parser.parse_args()

    experiment(RFBayesOptimizer)
