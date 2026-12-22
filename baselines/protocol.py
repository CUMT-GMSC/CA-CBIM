import numpy as np

class InverseResponse:
    def __init__(self, response):
        self.base = response
        self.caps = response.caps

    def inverse_at(self, y, nodes):
        y = np.clip(np.asarray(y), 0.0, 1.0)
        r = self.base
        if r.gamma is not None:
            x = y**(1.0/r.gamma[nodes])
        elif r.response_type == 'cim_mixed':
            t = r.types[nodes]
            x = np.where(t == 0, y/(1.0+np.sqrt(1.0-y)),
                         np.where(t == 1, y, np.sqrt(y)))
        else:
            t = r.types[nodes]
            x = np.where(t == 0, y/(2-y), np.where(t == 1, y, 2*y/(1+y)))
        return self.caps[nodes]*x

    def inverse(self, y):
        return self.inverse_at(y, np.arange(len(self.caps)))

    def probability(self, c):
        return self.base.probability(c)


def run_comparison(method, graph, rr_sets, response, budget, seed=42, family=None):
    if method in ('UC', 'CD'):
        from baselines.cim_tkdd.solver import Hypergraph
        from baselines.cim_tkdd.power_response import unified_power
        h = Hypergraph(graph.n, rr_sets)
        initial, trials = unified_power(h, response, budget, tau=20)
        if method == 'UC':
            return initial, {'profile': 'UC-only; shared heterogeneous input adapter',
                'tau':20, 'grid_density_per_raw_cost_unit':20, 'discount_trials':trials,
                'extra_cap_candidates':False, 'postprocessing':None,
                'no_original_approximation_claim':True}
        from baselines.cim_tkdd.cd import solve_cd
        c, info = solve_cd(h, response, budget, initial, max_steps=10000, normalized_tolerance=1e-6)
        info.update(UC_trials=trials, initializer='UC', profile='author framework; original N=20B rule; shared input adapter')
        return c, info
    if method == 'Greedy':
        from baselines.greedy import paper_power_cap_greedy
        sets = [set(map(int, r)) for r in rr_sets]
        incidence = [set() for _ in range(graph.n)]
        for j, rr in enumerate(sets):
            for u in rr:
                incidence[u].add(j)
        class Data:
            rr_sets = sets
            node_rr = incidence
            rr_count = len(sets)
        c = paper_power_cap_greedy(Data(), budget, {'cap':response.caps})
        return c, {'profile':'original saturating selection structure; nonlinear shared-input adapter',
            'weight':'average endpoint slope 1/cap; not f_prime(0) for nonlinear response',
            'last_remainder':True, 'continuous_small_steps':False,
            'no_original_approximation_claim':True}
    if method == 'GD-CDB':
        from baselines.cdb_tcss.solver import RRHypergraph, gd_cdb_paper_rule
        return gd_cdb_paper_rule(RRHypergraph(graph.n,rr_sets), InverseResponse(response), budget,
                                iterations=100, direction_size=None, verbose=False)
    if method == 'SADPEA':
        from baselines.sadpea.sadpea import Graph, SADPEAConfig, prepare_sadpea, run_sadpea
        shared_graph = Graph(graph.node_ids, graph.edges)
        if not np.array_equal(shared_graph.node_ids, graph.node_ids):
            raise AssertionError('SADPEA node mapping differs from common input')
        prepared = prepare_sadpea(shared_graph,response.caps,SADPEAConfig(),seed)
        seeds, info = run_sadpea(prepared,budget,seed+int(budget)*1000)
        c = np.zeros(graph.n)
        c[seeds] = response.caps[seeds]
        return c, info
    raise ValueError('Unknown baseline: '+method)
