"""Independent mixed power-cap adapter; no imports from the competing method.

Pair maximization for gamma in {0.5, 2}: polynomial substitutions enumerate
stationary points and endpoints, rather than assuming a unimodal objective.
"""
import math
import heapq
import numpy as np
from numpy.polynomial import Polynomial as Poly


class PowerResponse:
    table = None
    setting = 'power_mixed'

    def __init__(self, caps, gamma):
        self.caps, self.gamma = np.array(caps, dtype=float), np.array(gamma, dtype=float)
        if self.caps.ndim != 1 or self.caps.shape != self.gamma.shape:
            raise ValueError('caps and gamma must have identical vector shapes')
        if np.any(~np.isfinite(self.caps)) or np.any(self.caps <= 0):
            raise ValueError('caps must be finite positive values')
        if not np.all(np.isin(self.gamma, [.5, 2.])):
            raise ValueError('analytic pair adapter supports gamma 0.5 and 2 only')
        self.types = np.where(self.gamma == .5, 0, 2)

    def probability(self, c, nodes=None):
        caps = self.caps if nodes is None else self.caps[nodes]
        gamma = self.gamma if nodes is None else self.gamma[nodes]
        return np.power(np.clip(np.asarray(c)/caps, 0, 1), gamma)

    def derivative(self, c):
        # Finite surrogate ONLY for selecting coordinates at sqrt's singular 0.
        # All pair objectives and candidates use the exact unsmoothed response.
        ratio = np.maximum(np.asarray(c)/self.caps, 1e-12)
        return self.gamma/self.caps*np.power(ratio, self.gamma-1)

    def best_pair(self, i, j, a, b, shared, total, lo, hi, old):
        scale = max(a, b, shared, 1.)
        aa, bb, ss = a/scale, b/scale, shared/scale
        ci, cj, gi, gj = self.caps[i], self.caps[j], self.gamma[i], self.gamma[j]
        candidates = [lo, hi, old]
        if gi == 2 and gj == 2:
            p = Poly([0, 1/ci])**2
            q = Poly([total/cj, -1/cj])**2
            objective = aa*p+bb*q-ss*p*q
            roots = objective.deriv().roots()
            candidates += [float(r.real) for r in roots if abs(r.imag)<1e-7 and lo<r.real<hi]
        elif gi == .5 and gj == .5:
            # t=sqrt(x/(T-x)). Squaring the derivative equation yields quartic.
            # Extra roots introduced by squaring are harmless feasible candidates.
            u, v = aa*math.sqrt(cj), bb*math.sqrt(ci)
            t = Poly([0, 1])
            equation = (u-v*t)**2*(1+t*t)-ss*ss*total*(1-t*t)**2
            roots = equation.roots()
            if v > 0:
                roots = list(roots)+[u/v]  # stable repeated root when shared=0
            for root in roots:
                if abs(np.imag(root)) < 1e-6 and np.real(root) >= 0:
                    z = float(np.real(root))
                    x = total*z*z/(1+z*z)
                    if lo <= x <= hi:
                        candidates.append(x)
        else:
            # Substitute the square-root node's allocation by cap*t^2.
            sqrt_i = gi == .5
            root_cap, square_cap = (ci, cj) if sqrt_i else (cj, ci)
            root_weight, square_weight = (aa, bb) if sqrt_i else (bb, aa)
            t = Poly([0, 1])
            q = (total-root_cap*t*t)**2/square_cap**2
            objective = root_weight*t+square_weight*q-ss*t*q
            for root in objective.deriv().roots():
                if abs(root.imag)<1e-7 and root.real >= 0:
                    allocation = root_cap*root.real**2
                    x = allocation if sqrt_i else total-allocation
                    if lo <= x <= hi:
                        candidates.append(float(x))
        candidates = np.clip(candidates, lo, hi)
        p, q = self.probability(candidates, i), self.probability(total-candidates, j)
        values = aa*p+bb*q-ss*p*q
        p0, q0 = self.probability(old, i), self.probability(total-old, j)
        old_value = aa*p0+bb*q0-ss*p0*q0
        best = int(np.argmax(values))
        return float(candidates[best]), float((values[best]-old_value)*scale)


def uniform_power_greedy(h, response, budget, discount):
    """Uniform absolute budget among eligible nodes, CELF and a remainder."""
    eligible = np.flatnonzero(response.caps >= discount-1e-12)
    count = int(math.floor(budget/discount+1e-9))
    if count > len(eligible):
        return None
    c = np.zeros(h.n)
    uncovered = np.ones(h.m)
    p = response.probability(np.full(h.n, discount))
    heap = [(-float(p[u]*len(h.incidence[u])), int(u), -1) for u in eligible]
    heapq.heapify(heap)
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
    if remainder > 1e-9:
        available = np.flatnonzero((c == 0) & (response.caps >= remainder-1e-12))
        if not len(available):
            return None
        probs = response.probability(np.full(len(available), remainder), available)
        gains = [pr*uncovered[h.incidence[u]].sum() for u, pr in zip(available, probs)]
        c[available[int(np.argmax(gains))]] = remainder
    return c


def unified_power(h, response, budget, tau=20, progress_callback=None):
    """UC-only with the authorized heterogeneous-cap input adapter.

    Keep tau=20 as grid density per raw cost unit. The original unit interval
    uses i=1..tau; heterogeneous caps extend that same grid to the largest cap.
    Ineligible nodes cannot receive a discount beyond their cap. No derivative,
    CD, additional starts or post-optimization is added. This input adapter does
    not inherit the paper's unit-domain assumptions or approximation claims.
    The smallest grid value still imposes an implicit support restriction.
    """
    discounts = set()
    for i in range(1, math.ceil(tau*response.caps.max())+1):
        count = math.ceil(tau*budget/i)
        if count <= h.n:
            discounts.add(budget/count)
    best, best_score, trials = None, -1., []
    for generation, discount in enumerate(sorted(discounts), start=1):
        if progress_callback is not None:
            progress_callback(generation)
        c = uniform_power_greedy(h, response, budget, discount)
        if c is None:
            continue
        score = h.score(response.probability(c))
        trials.append({'discount': discount, 'spread': score})
        if score > best_score:
            best, best_score = c, score
    if best is None:
        raise ValueError('no feasible UC initialization')
    return best, trials
