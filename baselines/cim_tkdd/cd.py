import numpy as np
from .power_response import unified_power
from .solver import coordinate_descent

def solve_cd(hypergraph, response, budget, initial=None, max_steps=10000,
             normalized_tolerance=1e-6):
    """UC-initialized two-coordinate shrink/expand with the paper N=20B rule.

    Actual shared response/caps are used in each pair subproblem. Fractional
    powers and heterogeneous caps are authorized input adaptations; no original
    differentiability or approximation claim is transferred to them.
    """
    if initial is None:
        initial, _ = unified_power(hypergraph, response, budget)
        initializer = 'UC'
    else:
        initial = np.asarray(initial, dtype=float).copy()
        initializer = 'provided'
    before = hypergraph.score(response.probability(initial))/hypergraph.n
    allocation, info = coordinate_descent(
        hypergraph, response, initial, max_steps=max_steps,
        tolerance=normalized_tolerance*hypergraph.m,
        support_limit=min(hypergraph.n, int(np.ceil(20*budget))))
    after = hypergraph.score(response.probability(allocation))/hypergraph.n
    if after < before-1e-11:
        raise AssertionError('CD decreased its training objective')
    info.update(initializer=initializer, initial_training_ratio=before,
                final_training_ratio=after, normalized_tolerance=normalized_tolerance,
                max_steps=max_steps, pair_search=dict(response.pair_diagnostics),
                original_support_rule='N=min(n,ceil(20*B))',
                converged=info['reason'] not in ('max_steps', 'numerical_stall'),
                singular_endpoint_ranking='finite response derivative at x=1e-9; shared-power input adapter',
                no_original_approximation_claim=True)
    return allocation, info
