"""Independent CD response adapters for the controlled BIM comparisons.

CIM polynomials and TCSS rational curves enumerate all real stationary points.
The sqrt/square case reuses its analytic adapter. Arbitrary positive powers use
an interval branch-and-bound search, without a unimodality assumption. All
objectives use the original response, including singular endpoints.
"""
import heapq
import math

import numpy as np
from numpy.polynomial import Polynomial

from .power_response import PowerResponse


class ContinuousResponse:
    table = None

    def __init__(self, response_type, parameters, pair_value_tolerance=1e-9):
        if response_type not in ('power_cap_random', 'cim_mixed', 'tcss_mixed'):
            raise ValueError('unsupported comparison response')
        self.response_type = response_type
        self.caps = np.asarray(parameters['cap'], dtype=float).copy()
        self.gamma = (np.asarray(parameters['gamma'], dtype=float).copy()
                      if response_type == 'power_cap_random' else None)
        self.types = (np.asarray(parameters['type'], dtype=np.int8).copy()
                      if self.gamma is None else np.where(self.gamma < 1, 0, 2))
        if self.caps.ndim != 1 or np.any(~np.isfinite(self.caps)) or np.any(self.caps <= 0):
            raise ValueError('finite positive capacities required')
        if self.gamma is not None:
            if self.gamma.shape != self.caps.shape or np.any(~np.isfinite(self.gamma)) or np.any(self.gamma <= 0):
                raise ValueError('finite positive exponents required')
        elif self.types.shape != self.caps.shape or np.any((self.types < 0) | (self.types > 2)):
            raise ValueError('invalid response types')
        self.pair_value_tolerance = float(pair_value_tolerance)
        self.pair_diagnostics = {'calls': 0, 'interval_evaluations': 0,
                                 'maximum_certified_gap': 0.0}
        self._sqrt_square = (PowerResponse(self.caps, self.gamma)
                             if self.gamma is not None and np.all(np.isin(self.gamma, [.5, 2.]))
                             else None)

    def probability(self, c, nodes=None):
        a = self.caps if nodes is None else self.caps[nodes]
        x = np.clip(np.asarray(c, dtype=float)/a, 0., 1.)
        if self.gamma is not None:
            k = self.gamma if nodes is None else self.gamma[nodes]
            return x**k
        t = self.types if nodes is None else self.types[nodes]
        if self.response_type == 'cim_mixed':
            return np.where(t == 0, 2*x-x*x, np.where(t == 1, x, x*x))
        return np.where(t == 0, 2*x/(1+x), np.where(t == 1, x, x/(2-x)))

    def derivative(self, c):
        x = np.clip(np.asarray(c, dtype=float)/self.caps, 0., 1.)
        if self.gamma is not None:
            # Selection surrogate at a singular zero only. Pair objectives are
            # unsmoothed. Left derivatives at capacity remain available to CD.
            return self.gamma/self.caps*np.maximum(x, 1e-9)**(self.gamma-1)
        if self.response_type == 'cim_mixed':
            return np.where(self.types == 0, 2-2*x, np.where(self.types == 1, 1., 2*x))/self.caps
        return np.where(self.types == 0, 2/(1+x)**2,
                        np.where(self.types == 1, 1., 2/(2-x)**2))/self.caps

    def _rational(self, node):
        a, t = self.caps[node], self.types[node]
        if self.response_type == 'cim_mixed':
            return (Polynomial(([0, 2/a, -1/a**2], [0, 1/a], [0, 0, 1/a**2])[t]),
                    Polynomial([1.]))
        if t == 0:
            return Polynomial([0., 2.]), Polynomial([a, 1.])
        if t == 1:
            return Polynomial([0., 1/a]), Polynomial([1.])
        return Polynomial([0., 1.]), Polynomial([2*a, -1.])

    def best_pair(self, i, j, a, b, shared, total, lo, hi, old):
        self.pair_diagnostics['calls'] += 1
        if self._sqrt_square is not None:
            return self._sqrt_square.best_pair(i, j, a, b, shared, total, lo, hi, old)
        if self.gamma is not None:
            return self._power_pair(i, j, a, b, shared, total, lo, hi, old)
        scale = max(a, b, shared, 1.)
        aa, bb, ss = a/scale, b/scale, shared/scale
        ni, di = self._rational(i)
        nj, dj = self._rational(j)
        substitution = Polynomial([total, -1.])
        nj, dj = nj(substitution), dj(substitution)
        numerator = aa*ni*dj + bb*nj*di - ss*ni*nj
        denominator = di*dj
        stationary = numerator.deriv()*denominator - numerator*denominator.deriv()
        candidates = [float(lo), float(hi), float(old)]
        for root in stationary.roots():
            if abs(root.imag) < 1e-7 and lo < root.real < hi:
                candidates.append(float(root.real))
        points = np.asarray(candidates)
        p, q = self.probability(points, i), self.probability(total-points, j)
        values = aa*p + bb*q - ss*p*q
        p0, q0 = self.probability(old, i), self.probability(total-old, j)
        best = int(np.argmax(values))
        return float(points[best]), float((values[best]-(aa*p0+bb*q0-ss*p0*q0))*scale)

    def _power_pair(self, i, j, a, b, shared, total, lo, hi, old):
        scale = max(a, b, shared, 1.)
        aa, bb, ss = a/scale, b/scale, shared/scale
        if min(aa-ss, bb-ss) < -1e-10:
            raise ValueError('invalid pair coverage coefficients')
        ai, aj, ki, kj = self.caps[i], self.caps[j], self.gamma[i], self.gamma[j]

        def p(x):
            return max(0., min(1., x/ai))**ki

        def q(x):
            return max(0., min(1., (total-x)/aj))**kj

        def derivative(x, cap, power):
            x = max(0., min(cap, x))
            if x == 0 and power < 1:
                return math.inf
            return power/cap*(x/cap)**(power-1) if x > 0 or power >= 1 else math.inf

        def value(x):
            pp, qq = p(x), q(x)
            return aa*pp+bb*qq-ss*pp*qq

        def positive_product(x, y):
            return 0. if y <= 0 else x*y

        points = [lo, hi, old]
        values = [value(x) for x in points]
        best_index = int(np.argmax(values))
        best_x, best_value = float(points[best_index]), values[best_index]
        old_value = value(old)
        # Both convex responses give a convex pair objective along x+y=T;
        # endpoints therefore suffice, including linear response as k=1.
        if ki >= 1 and kj >= 1:
            return best_x, float((best_value-old_value)*scale)

        evaluations = 0

        def upper_bound(left, right):
            nonlocal evaluations, best_x, best_value
            evaluations += 1
            mid = (left+right)/2
            vm = value(mid)
            if vm > best_value:
                best_x, best_value = mid, vm
            pl, pr, ql, qr = p(left), p(right), q(left), q(right)
            # Coverage is nondecreasing in each activation probability, so the
            # rectangle's (p(right),q(left)) corner bounds the entire interval.
            rectangle = aa*pr+bb*ql-ss*pr*ql
            dpi = [derivative(left, ai, ki), derivative(right, ai, ki)]
            dpj = [derivative(total-right, aj, kj), derivative(total-left, aj, kj)]
            dlow = (positive_product(min(dpi), max(0., aa-ss*ql))
                    - positive_product(max(dpj), max(0., bb-ss*pl)))
            dhigh = (positive_product(max(dpi), max(0., aa-ss*qr))
                     - positive_product(min(dpj), max(0., bb-ss*pr)))
            bound = rectangle
            if math.isfinite(dlow) and math.isfinite(dhigh):
                bound = min(bound, vm+max(max(dhigh, 0.)*(right-mid),
                                          max(-dlow, 0.)*(mid-left)))
            return max(bound, vm)+4e-15

        heap = []
        serial = 0
        grid = np.linspace(lo, hi, 17)
        for left, right in zip(grid[:-1], grid[1:]):
            bound = upper_bound(float(left), float(right))
            heapq.heappush(heap, (-bound, serial, float(left), float(right)))
            serial += 1
        tolerance = self.pair_value_tolerance
        while heap and -heap[0][0] > best_value+tolerance:
            bound, _, left, right = heapq.heappop(heap)
            mid = (left+right)/2
            if evaluations >= 100000 or mid == left or mid == right:
                raise RuntimeError('CD power-pair search did not certify requested objective tolerance')
            for l, r in ((left, mid), (mid, right)):
                bound = upper_bound(l, r)
                if bound > best_value+tolerance:
                    heapq.heappush(heap, (-bound, serial, l, r))
                    serial += 1
        # Discarded intervals were also pruned at this tolerance. An empty
        # active heap does not imply a zero numerical error certificate.
        gap = tolerance
        self.pair_diagnostics['interval_evaluations'] += evaluations
        self.pair_diagnostics['maximum_certified_gap'] = max(
            self.pair_diagnostics['maximum_certified_gap'], gap*scale)
        return float(best_x), float((best_value-old_value)*scale)
