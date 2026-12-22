"""SADPEA wrapper around the pinned author release, with shared graph inputs.

The author release supplies GTNS, random FIT, DPME, MDD initialization and DPASA.
Only two documented empty-feasible-pair guards and zero-denominator guards are
patched in author/algorithm2.py. No WIC-aware scoring or expanded search is used.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import networkx as nx
from scipy.sparse import csr_matrix
from node2vec import Node2Vec

ROOT = Path(__file__).resolve().parents[2]
AUTHOR = Path(__file__).with_name('author')/'algorithm2.py'
COMMIT = 'a619f4808836bab72a3d9d242c77971861d02065'

class Graph:
    """带 WIC 传播概率的有向图。"""

    def __init__(self, node_ids, edges, alpha=1.0):
        self.node_ids = np.asarray(node_ids, dtype=np.int64)
        self.n = len(self.node_ids)
        self.edges = list(edges)
        self.m = len(self.edges)
        self.alpha = float(alpha)
        outgoing = [[] for _ in range(self.n)]
        incoming = [[] for _ in range(self.n)]
        for u, v in self.edges:
            outgoing[u].append(v)
            incoming[v].append(u)
        self.outgoing = [np.asarray(x, dtype=np.int32) for x in outgoing]
        self.incoming = [np.asarray(x, dtype=np.int32) for x in incoming]
        self.outdegree = np.asarray([len(x) for x in outgoing], dtype=float)
        self.indegree = np.asarray([len(x) for x in incoming], dtype=np.int64)
        self.expected_outgoing = np.asarray(
            [
                sum(self.probability(int(destination)) for destination in neighbors)
                for neighbors in self.outgoing
            ],
            dtype=float,
        )

    @classmethod
    def read(cls, path, directed=True, alpha=1.0):
        edges = set()
        node_ids = set()
        with Path(path).open("r", encoding="utf-8-sig") as stream:
            for line in stream:
                text = line.strip()
                if not text or text.startswith("#") or text.startswith("%"):
                    continue
                fields = text.replace(",", " ").split()
                if len(fields) < 2:
                    continue
                try:
                    u, v = int(fields[0]), int(fields[1])
                except ValueError:
                    continue
                node_ids.update((u, v))
                if u == v:
                    continue
                edges.add((u, v))
                if not directed:
                    edges.add((v, u))
        ordered = sorted(node_ids)
        remap = {node: index for index, node in enumerate(ordered)}
        mapped = [(remap[u], remap[v]) for u, v in sorted(edges)]
        return cls(ordered, mapped, alpha=alpha)

    def probability(self, destination):
        degree = int(self.indegree[destination])
        return 0.0 if degree == 0 else min(1.0, self.alpha / degree)

    def adjacency(self, undirected=False):
        if not self.edges:
            return csr_matrix((self.n, self.n), dtype=float)
        rows = np.fromiter((u for u, _ in self.edges), dtype=np.int32)
        cols = np.fromiter((v for _, v in self.edges), dtype=np.int32)
        data = np.ones(len(self.edges), dtype=float)
        matrix = csr_matrix((data, (rows, cols)), shape=(self.n, self.n))
        if undirected:
            matrix = matrix + matrix.T
            matrix.data[:] = 1.0
            matrix.eliminate_zeros()
        return matrix

    def probability_adjacency(self):
        """返回以实际 WIC 激活概率为权重的有向邻接矩阵。"""
        if not self.edges:
            return csr_matrix((self.n, self.n), dtype=float)
        rows = np.fromiter((u for u, _ in self.edges), dtype=np.int32)
        cols = np.fromiter((v for _, v in self.edges), dtype=np.int32)
        data = np.fromiter(
            (self.probability(v) for _, v in self.edges), dtype=float
        )
        return csr_matrix((data, (rows, cols)), shape=(self.n, self.n))

    def networkx_graph(self):
        graph = nx.DiGraph()
        graph.add_nodes_from(range(self.n))
        for u, v in self.edges:
            graph.add_edge(u, v, weight=self.probability(v))
        return graph

    def sample_rr_sets(self, count, rng):
        result = []
        for _ in range(int(count)):
            root = int(rng.integers(self.n))
            seen = {root}
            queue = [root]
            for v in queue:
                parents = self.incoming[v]
                if not len(parents):
                    continue
                live = parents[rng.random(len(parents)) < self.probability(v)]
                for parent in live:
                    u = int(parent)
                    if u not in seen:
                        seen.add(u)
                        queue.append(u)
            result.append(np.fromiter(seen, dtype=np.int32))
        return result



def rr_coverage_ratio(rr_sets, seeds):
    selected = set(map(int, seeds))
    return sum(bool(selected.intersection(map(int, r))) for r in rr_sets)/len(rr_sets)


@dataclass
class SADPEAConfig:
    population_size: int = 30
    generations: int = 140
    diversity_probability: float = 0.6
    high_cost_mutation: float = 0.2
    low_cost_mutation: float = 0.1
    embedding_dimension: int = 16
    node2vec_walk_length: int = 20
    node2vec_num_walks: int = 5
    node2vec_p: float = 1.0
    node2vec_q: float = 1.0
    skipgram_window: int = 10
    skipgram_epochs: int = 5

    def __post_init__(self):
        fixed = {'population_size':30,'generations':140,'diversity_probability':.6,
                 'high_cost_mutation':.2,'low_cost_mutation':.1,'embedding_dimension':16}
        for name, value in fixed.items():
            if getattr(self, name) != value:
                raise ValueError(f'{name} is fixed by the selected author release')


@dataclass
class PreparedSADPEA:
    graph: Graph
    costs: np.ndarray
    config: SADPEAConfig
    author_graph: object
    model_directory: Path
    embedding_cache_hit: bool
    cold_embedding_seconds: float


def prepare_sadpea(graph, costs, config=None, seed=42, verbose=False):
    config = config or SADPEAConfig()
    costs = np.asarray(costs, dtype=float)
    if costs.shape != (graph.n,) or np.any(~np.isfinite(costs)) or np.any(costs <= 0):
        raise ValueError('One finite positive activation cost per node is required')
    mapping = {i:str(int(node)) for i,node in enumerate(graph.node_ids)}
    g = nx.relabel_nodes(graph.networkx_graph(), mapping, copy=True)
    nx.set_node_attributes(g, {mapping[i]:float(costs[i]) for i in range(graph.n)}, 'weight')
    environment = {name:importlib.metadata.version(name) for name in ['numpy','scipy','networkx','gensim','node2vec']}
    environment['python_hash_seed'] = os.environ.get('PYTHONHASHSEED', 'random')
    identity = hashlib.sha256(
        np.asarray(graph.node_ids,dtype=np.int64).tobytes()+
        np.asarray(graph.edges,dtype=np.int64).tobytes()+
        json.dumps({'seed':seed,'config':asdict(config),'environment':environment,
                    'edge_probability':'WIC','wrapper_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},sort_keys=True).encode()
    ).hexdigest()[:24]
    directory = ROOT/'outputs/cache/sadpea_embedding'/identity
    model_path = directory/'dataset/shared_model'
    metadata = directory/'embedding.json'
    hit = model_path.exists() and metadata.exists()
    if not hit:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        began = time.perf_counter()
        trainer = Node2Vec(g, dimensions=config.embedding_dimension,
            walk_length=config.node2vec_walk_length, num_walks=config.node2vec_num_walks,
            p=config.node2vec_p, q=config.node2vec_q, weight_key='weight',
            workers=1, seed=int(seed), quiet=True)
        model = trainer.fit(window=config.skipgram_window, min_count=1,
            epochs=config.skipgram_epochs, batch_words=256, workers=1, seed=int(seed))
        model.save(str(model_path))
        cold = time.perf_counter()-began
        metadata.write_text(json.dumps({'seconds':cold,'seed':seed,'config':asdict(config),
            'environment':environment,'model_input':'shared graph with original-ID string tokens',
            'training_parameters_reported_in_paper':False},indent=2),encoding='utf-8')
    cold = json.loads(metadata.read_text(encoding='utf-8'))['seconds']
    return PreparedSADPEA(graph,costs,config,g,directory,hit,float(cold))


def run_sadpea(prepared, budget, seed=42, progress_callback=None):
    spec = importlib.util.spec_from_file_location('sadpea_author_pinned', AUTHOR)
    author = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(author)
    random.seed(int(seed))
    np.random.seed(int(seed))
    author.BOUNDARY_GUARD_COUNTS.update(high=0, low=0)
    began = time.perf_counter()
    previous = Path.cwd()
    try:
        # Resource bridge only: the author's unchanged model loader looks for
        # ./dataset/<filename>_model. No search function is monkey-patched.
        os.chdir(prepared.model_directory)
        selected = author.two_stage_evolution_sa(prepared.author_graph, float(budget), 'shared')
    finally:
        os.chdir(previous)
    seconds = time.perf_counter()-began
    reverse = {str(int(node)):i for i,node in enumerate(prepared.graph.node_ids)}
    seeds = np.asarray(sorted(reverse[str(node)] for node in set(selected)),dtype=np.int32)
    used = float(prepared.costs[seeds].sum())
    if used > budget+1e-9:
        raise AssertionError('Author SADPEA returned an infeasible seed set')
    if progress_callback is not None:
        progress_callback(140)
    return seeds, {'profile':'fixed author release with two documented boundary repairs',
        'author_commit':COMMIT,'author_sha256':hashlib.sha256(AUTHOR.read_bytes()).hexdigest(),
        'python_hash_seed':os.environ.get('PYTHONHASHSEED', 'random'),
        'used_budget':used,'unused_budget':float(budget-used),
        'search_seconds':seconds,'embedding_cache_hit':prepared.embedding_cache_hit,
        'cold_embedding_seconds':prepared.cold_embedding_seconds,
        'cold_pipeline_equivalent_seconds':prepared.cold_embedding_seconds+seconds,
        'boundary_guard_counts':dict(author.BOUNDARY_GUARD_COUNTS),
        'GTNS':'author random two-hop similarity; no deterministic WIC rewrite',
        'FIT':'author truncated normal random approximation',
        'initialization':'author MDD/cost, not paper degree initialization',
        'extra_candidates':False,'new_concave_budget_allocation':False,
        'shared_input_adaptations':['WIC graph edges','saturation caps as discrete node costs',
            'new-graph embedding trained with explicitly recorded configuration'],
        'no_original_approximation_claim':True}
