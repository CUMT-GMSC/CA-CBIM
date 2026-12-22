"""Section 8.1 curves; type 0/1/2 = concave/linear/convex."""
import numpy as np
from numpy.polynomial import Polynomial


class Response:
    def __init__(self, types, setting='curve', rng=None):
        self.types = np.asarray(types, dtype=np.int8)
        self.setting = setting
        self.table = None
        if setting != 'curve':
            grid = np.arange(101) / 100.0
            t = self.types[:, None]
            table = np.where(t == 0, 2*grid-grid*grid,
                             np.where(t == 1, grid, grid*grid))
            if setting == 'heterogeneous':
                if rng is None:
                    raise ValueError('heterogeneous response requires explicit RNG')
                table += rng.uniform(-0.02, 0.02, table.shape)
                table = np.maximum.accumulate(np.clip(table, 0, 1), axis=1)
                table[:, 0], table[:, -1] = 0, 1
            self.table = table

    @classmethod
    def assign(cls, n, proportions, setting, rng):
        if len(proportions) != 3 or min(proportions) < 0 or not np.isclose(sum(proportions), 1):
            raise ValueError('three nonnegative proportions must sum to 1')
        counts = np.floor(n*np.asarray(proportions)).astype(int)
        for j in np.argsort(-(n*np.asarray(proportions)-counts))[:n-counts.sum()]:
            counts[j] += 1
        types = np.repeat(np.arange(3), counts)
        rng.shuffle(types)
        return cls(types, setting, rng)

    def probability(self, c, nodes=None):
        c = np.asarray(c)
        nodes = np.arange(len(self.types)) if nodes is None else np.asarray(nodes)
        if self.table is not None:
            ticks = np.rint(c*100).astype(int)
            if np.any(np.abs(c*100-ticks) > 1e-6):
                raise ValueError('pool discounts must be multiples of 0.01')
            return self.table[nodes, ticks]
        t = self.types[nodes]
        return np.where(t == 0, 2*c-c*c, np.where(t == 1, c, c*c))

    def derivative(self, c):
        if self.table is not None:
            raise ValueError('pool setting has no analytic derivatives')
        return np.where(self.types == 0, 2-2*c, np.where(self.types == 1, 1, 2*c))

    def polynomial(self, node):
        return Polynomial(([0, 2, -1], [0, 1], [0, 0, 1])[self.types[node]])
