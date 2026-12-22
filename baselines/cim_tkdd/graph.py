"""Independent SNAP reader and weighted-cascade IC sampler."""
import gzip
from pathlib import Path
import numpy as np


class Graph:
    def __init__(self, node_ids, edges):
        self.node_ids = np.asarray(node_ids, dtype=np.int64)
        self.n = len(node_ids)
        self.edges = sorted(edges)
        self.m = len(self.edges)
        incoming, outgoing = [[] for _ in node_ids], [[] for _ in node_ids]
        for u, v in self.edges:
            incoming[v].append(u)
            outgoing[u].append(v)
        self.incoming = [np.asarray(x, dtype=np.int32) for x in incoming]
        self.outgoing = outgoing
        self.indegree = np.array([len(x) for x in incoming])

    @classmethod
    def read(cls, path, undirected=False):
        path = Path(path)
        opener = gzip.open if path.suffix == '.gz' else open
        edges, ids = set(), set()
        with opener(path, 'rt', encoding='utf-8') as stream:
            for line in stream:
                if not line.strip() or line.lstrip().startswith('#'):
                    continue
                u, v = map(int, line.split()[:2])
                ids.update((u, v))
                if u == v:
                    continue
                edges.add((min(u, v), max(u, v)) if undirected else (u, v))
        ids = sorted(ids)
        mapping = {u: i for i, u in enumerate(ids)}
        if undirected:
            # Paper convention: two arcs per undirected edge, even a self-loop.
            # SNAP already lists both orientations; canonicalize BEFORE expansion.
            edges = [(a, b) for u, v in sorted(edges) for a, b in [(u, v), (v, u)]]
        return cls(ids, [(mapping[u], mapping[v]) for u, v in edges])

    def rr(self, rng):
        root = int(rng.integers(self.n))
        seen, queue = {root}, [root]
        for v in queue:
            parents = self.incoming[v]
            degree = len(parents)
            if not degree:
                continue
            # Geometric skipping is equivalent to independent Bernoulli(1/d).
            pos = int(rng.geometric(1.0 / degree)) - 1
            while pos < degree:
                u = int(parents[pos])
                if u not in seen:
                    seen.add(u)
                    queue.append(u)
                pos += int(rng.geometric(1.0 / degree))
        return np.asarray(sorted(seen), dtype=np.int32)

    def sample(self, count, rng):
        return [self.rr(rng) for _ in range(count)]

    def monte_carlo(self, probabilities, count, rng):
        values = []
        for _ in range(count):
            active = rng.random(self.n) < probabilities
            queue = np.flatnonzero(active).tolist()
            for u in queue:
                for v in self.outgoing[u]:
                    if not active[v] and rng.random() < 1.0 / self.indegree[v]:
                        active[v] = True
                        queue.append(v)
            values.append(len(queue))
        return np.asarray(values, dtype=float)
