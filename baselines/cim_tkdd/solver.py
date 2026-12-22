"""Independent implementation of TKDD 2020 equations 9, 15, 17 and Algorithm 2.

No BIM/method imports. Polynomial pair search evaluates every real stationary
point and both endpoints, including fully activated (p=1) nodes.
"""
import heapq
import math
import numpy as np
from numpy.polynomial import Polynomial


class Hypergraph:
    def __init__(self, n, sets):
        self.n, self.sets, self.m = n, sets, len(sets)
        if not self.m:
            raise ValueError('RR sample must be nonempty')
        self.nodes = np.concatenate(sets)
        self.offsets = np.r_[0, np.cumsum([len(s) for s in sets])]
        self.rows = np.repeat(np.arange(self.m), [len(s) for s in sets])
        order = np.argsort(self.nodes, kind='stable')
        counts = np.bincount(self.nodes, minlength=n)
        self.incidence = np.split(self.rows[order], np.cumsum(counts)[:-1])

    def values(self, probabilities):
        q = 1-np.asarray(probabilities)[self.nodes]
        logs = np.log(np.maximum(q, np.finfo(float).tiny))
        sums = np.bincount(self.rows, weights=logs, minlength=self.m)
        zeros = np.bincount(self.rows, weights=(q == 0), minlength=self.m)
        return 1-np.where(zeros == 0, np.exp(sums), 0)

    def score(self, probabilities):
        return float(self.values(probabilities).mean()*self.n)


class State:
    def __init__(self, h, response, c):
        self.h, self.response = h, response
        self.c = np.asarray(c, dtype=float).copy()
        self.q = 1-response.probability(self.c)
        self.logq = np.log(np.where(self.q > 0, self.q, 1))
        self.logs = np.bincount(h.rows, weights=self.logq[h.nodes], minlength=h.m)
        self.zeros = np.bincount(h.rows, weights=(self.q[h.nodes] == 0), minlength=h.m)
        self.weight_cache = None

    def exclusion(self, rows, nodes):
        logs, zeros = self.logs[rows].copy(), self.zeros[rows].copy()
        for u in nodes:
            logs -= self.logq[u]
            zeros -= self.q[u] == 0
        return np.where(zeros == 0, np.exp(np.minimum(logs, 0)), 0)

    def weights(self):
        if self.weight_cache is not None:
            return self.weight_cache.copy()
        h = self.h
        logs = self.logs[h.rows]-self.logq[h.nodes]
        zeros = self.zeros[h.rows]-(self.q[h.nodes] == 0)
        w = np.where(zeros == 0, np.exp(np.minimum(logs, 0)), 0)
        self.weight_cache = np.bincount(h.nodes, weights=w, minlength=h.n)
        return self.weight_cache.copy()

    def update(self, node, value):
        q = float(1-self.response.probability(value, node))
        logq = math.log(q) if q > 0 else 0
        rows = self.h.incidence[node]
        if self.weight_cache is not None and len(rows):
            lengths = self.h.offsets[rows+1]-self.h.offsets[rows]
            indexes = (np.repeat(self.h.offsets[rows], lengths)+np.arange(lengths.sum())
                       -np.repeat(np.cumsum(lengths)-lengths, lengths))
            rr, nodes = self.h.rows[indexes], self.h.nodes[indexes]
            old = np.where(self.zeros[rr]-(self.q[nodes] == 0) == 0,
                           np.exp(np.minimum(self.logs[rr]-self.logq[nodes], 0)), 0)
        self.logs[rows] += logq-self.logq[node]
        self.zeros[rows] += int(q == 0)-int(self.q[node] == 0)
        self.q[node], self.logq[node], self.c[node] = q, logq, value
        if self.weight_cache is not None and len(rows):
            new = np.where(self.zeros[rr]-(self.q[nodes] == 0) == 0,
                           np.exp(np.minimum(self.logs[rr]-self.logq[nodes], 0)), 0)
            self.weight_cache += np.bincount(nodes, weights=new-old, minlength=self.h.n)

    def pair(self, i, j):
        ri, rj = self.h.incidence[i], self.h.incidence[j]
        both = np.intersect1d(ri, rj, assume_unique=True)
        only_i = np.setdiff1d(ri, both, assume_unique=True)
        only_j = np.setdiff1d(rj, both, assume_unique=True)
        shared = float(self.exclusion(both, (i, j)).sum())
        a = float(self.exclusion(only_i, (i,)).sum())+shared
        b = float(self.exclusion(only_j, (j,)).sum())+shared
        # Variable part: a*p_i + b*p_j - shared*p_i*p_j.
        total = float(self.c[i]+self.c[j])
        caps = getattr(self.response, 'caps', np.ones(self.h.n))
        lo, hi = max(0., total-caps[j]), min(caps[i], total)
        if hi-lo < 1e-14:
            return float(self.c[i]), 0.
        if hasattr(self.response, 'best_pair'):
            return self.response.best_pair(i, j, a, b, shared, total, lo, hi, self.c[i])
        if self.response.table is None:
            p = self.response.polynomial(i)
            q = self.response.polynomial(j)(Polynomial([total, -1]))
            objective = a*p+b*q-shared*p*q
            roots = objective.deriv().roots()
            candidates = [lo, hi, self.c[i]]
            candidates += [float(x.real) for x in roots
                           if abs(x.imag) < 1e-8 and lo < x.real < hi]
            values = objective(np.asarray(candidates))
            old = float(objective(self.c[i]))
        else:
            candidates = np.arange(round(lo*100), round(hi*100)+1)/100
            p = self.response.probability(candidates, i)
            q = self.response.probability(total-candidates, j)
            values = a*p+b*q-shared*p*q
            p0, q0 = 1-self.q[i], 1-self.q[j]
            old = a*p0+b*q0-shared*p0*q0
        best = int(np.argmax(values))
        return float(candidates[best]), float(values[best]-old)


def uniform_greedy(h, response, budget, discount):
    """CELF for fixed discount (section 7.2); optional pool remainder."""
    c = np.zeros(h.n)
    uncovered = np.ones(h.m)
    p = response.probability(np.full(h.n, discount))
    heap = [(-float(p[u]*len(h.incidence[u])), u, -1) for u in range(h.n)]
    heapq.heapify(heap)
    count = min(h.n, int(math.floor(budget/discount+1e-9)))
    for step in range(count):
        while heap:
            neg, u, stamp = heapq.heappop(heap)
            if stamp == step:
                break
            gain = float(p[u]*uncovered[h.incidence[u]].sum())
            heapq.heappush(heap, (-gain, u, step))
        c[u] = discount
        uncovered[h.incidence[u]] *= 1-p[u]
    remainder = budget-float(c.sum())
    if remainder > 1e-8:
        available = np.flatnonzero(c == 0)
        if not len(available):
            raise ValueError('uniform discount cannot spend budget')
        probs = response.probability(np.full(len(available), remainder), available)
        gains = [pr*uncovered[h.incidence[u]].sum() for u, pr in zip(available, probs)]
        c[available[int(np.argmax(gains))]] = remainder
    return c


def unified(h, response, budget, tau=20, progress_callback=None):
    best, best_score, trials = None, -1., []
    discounts = set()
    for i in range(1, tau+1):
        count = math.ceil(tau*budget/i)
        if count > h.n:
            continue
        c = budget/count
        if response.table is not None:
            c = max(.01, math.floor(c*100+.5)/100)
        if math.ceil(budget/c-1e-9) <= h.n:
            discounts.add(c)
    if not discounts:
        raise ValueError('No original UC grid value is feasible for this graph and budget')
    for generation, discount in enumerate(sorted(discounts), start=1):
        if progress_callback is not None:
            progress_callback(generation)
        c = uniform_greedy(h, response, budget, discount)
        score = h.score(response.probability(c))
        trials.append({'discount': discount, 'spread': score})
        if score > best_score:
            best, best_score = c, score
    return best, trials


def coordinate_descent(h, response, initial, max_steps=10000, tolerance=1e-4,
                       support_limit='paper'):
    """Curve: Algorithm 2; pool: section 5.4 fixed-support round robin.

    Limits are explicit and returned, never silently described as convergence.
    """
    state = State(h, response, initial)
    budget = float(state.c.sum())
    caps = getattr(response, 'caps', np.ones(h.n))
    support_limit = (min(h.n, math.ceil(20*budget)) if support_limit == 'paper'
                     else h.n if support_limit is None else min(h.n, int(support_limit)))
    support = set(np.flatnonzero(state.c > 1e-12).tolist())
    trace, steps, reason = [], 0, 'max_steps'
    if response.table is not None:
        fixed = sorted(support)
        while steps < max_steps:
            changed = False
            for pos, i in enumerate(fixed):
                for j in fixed[pos+1:]:
                    if steps >= max_steps:
                        break
                    x, gain = state.pair(i, j)
                    steps += 1
                    if gain > tolerance:
                        total = state.c[i]+state.c[j]
                        state.update(i, x)
                        state.update(j, total-x)
                        trace.append(gain)
                        changed = True
                if steps >= max_steps:
                    break
            if not changed and steps < max_steps:
                reason = 'pool_pairwise_stationary_on_initial_support'
                break
    else:
        final_shrink = False
        while steps < max_steps:
            g = state.weights()*response.derivative(state.c)
            local_stall = False
            receivers = np.array(sorted(u for u in support if state.c[u] < caps[u]-1e-12), dtype=int)
            donors = np.array(sorted(u for u in support if state.c[u] > 1e-12), dtype=int)
            if not len(donors):
                reason = 'empty_support'
                break
            j = int(donors[np.argmin(g[donors])])
            if len(receivers) and g[receivers].max()-g[j] > tolerance:
                i = int(receivers[np.argmax(g[receivers])])
                x, gain = state.pair(i, j)
                steps += 1
                if gain <= 1e-12:
                    local_stall = True
                else:
                    total = state.c[i]+state.c[j]
                    state.update(i, x)
                    state.update(j, total-x)
                    trace.append(gain)
                    continue
            support = set(np.flatnonzero(state.c > 1e-12).tolist())
            if final_shrink:
                reason = 'support_limit_local_kkt'
                break
            threshold = min(g[u] for u in support)
            candidates = [u for u in range(h.n) if u not in support and g[u] > threshold+tolerance]
            if not candidates:
                reason = 'numerical_stall' if local_stall else 'kkt'
                break
            room = support_limit-len(support)
            if len(candidates) > room:
                candidates = sorted(candidates, key=lambda u: (-g[u], u))[:room]
                final_shrink = True
            support.update(candidates)
    assert np.all(state.c >= -1e-9) and np.all(state.c <= caps+1e-9)
    assert abs(state.c.sum()-budget) < 1e-7
    return state.c, {'steps': steps, 'reason': reason, 'accepted_moves': len(trace),
                     'minimum_accepted_gain': min(trace) if trace else 0.,
                     'support_limit': support_limit}
