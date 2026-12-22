"""GD-CDB native-model reference and explicitly authorized common-input adapter.

gd_cdb_native retains the paper's sampled feasible seed sets and Algorithm 2.
gd_cdb_paper_rule is the common-input comparator: probability-space updates,
shared RR add-node weights and a deterministic total allocated-cost boundary.
The latter is not claimed to inherit the paper's native-model guarantees.
"""

import numpy as np


class RRHypergraph:
    def __init__(self, n, rr_sets):
        self.n = int(n)
        self.sets = [np.asarray(rr, dtype=np.int32) for rr in rr_sets]
        self.m = len(self.sets)
        if not self.m:
            raise ValueError("RR sample must not be empty")
        lengths = np.asarray([len(rr) for rr in self.sets], dtype=np.int64)
        self.nodes = np.concatenate(self.sets)
        self.rows = np.repeat(np.arange(self.m, dtype=np.int32), lengths)

    def coverage_ratio(self, probabilities):
        p = np.clip(np.asarray(probabilities, dtype=float), 0.0, 1.0)
        q = 1.0 - p[self.nodes]
        log_q = np.log(np.maximum(q, np.finfo(float).tiny))
        log_products = np.bincount(self.rows, weights=log_q, minlength=self.m)
        zero_counts = np.bincount(
            self.rows, weights=(q <= 0.0), minlength=self.m
        )
        uncovered = np.where(zero_counts == 0, np.exp(log_products), 0.0)
        return float(np.mean(1.0 - uncovered))

    def probability_gradient(self, probabilities):
        """Exact derivative of sum_R[1-prod_{i in R}(1-y_i)] with respect to y."""
        p = np.clip(np.asarray(probabilities, dtype=float), 0.0, 1.0)
        q = 1.0 - p[self.nodes]
        # Zero factors are counted separately. Their log contribution must be
        # zero: after excluding the unique zero, all other factors survive.
        log_q = np.log(np.where(q > 0.0, q, 1.0))
        row_logs = np.bincount(self.rows, weights=log_q, minlength=self.m)
        row_zeros = np.bincount(
            self.rows, weights=(q <= 0.0), minlength=self.m
        ).astype(np.int32)

        exclusion = np.zeros_like(q)
        no_zero = row_zeros[self.rows] == 0
        exclusion[no_zero] = np.exp(row_logs[self.rows[no_zero]]) / q[no_zero]
        one_zero = row_zeros[self.rows] == 1
        unique_zero = one_zero & (q <= 0.0)
        exclusion[unique_zero] = np.exp(row_logs[self.rows[unique_zero]])
        return np.bincount(self.nodes, weights=exclusion, minlength=self.n)


def maximum_increment_set(weights, costs, budget, eligible=None):
    """Algorithm 3: descending weight, stop at the first unaffordable node.

    Each node is considered at most once, including zero-weight directions.
    """
    eligible = np.ones(len(weights), dtype=bool) if eligible is None else np.asarray(eligible, dtype=bool)
    chosen, spent = [], 0.0
    for node in np.argsort(-np.asarray(weights), kind="stable"):
        if not eligible[node]:
            continue
        if spent + costs[node] > budget + 1e-12:
            break
        chosen.append(int(node))
        spent += float(costs[node])
    return np.asarray(chosen, dtype=int)


def gd_cdb_paper_rule(hypergraph, response, budget, iterations=100,
                      direction_size=None, verbose=False, progress_callback=None,
                      max_steps=5000):
    """Authorized common-input adaptation of the paper's probability directions.

    Preserve y-space increments and the weight-only knapsack direction. For the
    shared deterministic budget, direction costs are the supplied saturation
    costs, and a one-dimensional feasible step prevents sum(p_inverse(y))>B.
    The same shared RR sample estimates the paper's expected add-node influence
    weights q_i*dF/dy_i. No cost-gradient chain factor, CD, multi-start, donor
    transfers, future-potential score, or leftover-budget filling is used.

    M=iterations sets delta_y=1/M, not the number of updates. Continue until the
    actual cost budget is reached, a direction/step is exhausted, or max_steps.
    Zero initialization and feasibility stepping are explicit model completions.
    """
    if direction_size is not None:
        raise ValueError("A fixed direction_size is not Algorithm 3; use its cost budget")
    caps = np.asarray(response.caps, dtype=float)
    if iterations <= 0 or max_steps <= 0 or not 0 <= budget <= caps.sum():
        raise ValueError("Invalid iterations, max_steps or budget")
    y = np.zeros(hypergraph.n, dtype=float)
    costs = response.inverse(y)
    delta = 1.0 / int(iterations)
    trace = [hypergraph.coverage_ratio(y)]
    moves, reason = 0, "max_steps_safety"
    for step in range(1, int(max_steps) + 1):
        if progress_callback is not None:
            progress_callback(step)
        weights = (1.0-y)*hypergraph.probability_gradient(y)
        eligible = y < 1.0-1e-12
        if not np.any(weights[eligible] > 0.0):
            reason = "no_positive_unsaturated_weight"
            break
        selected = maximum_increment_set(weights, caps, budget, eligible)
        if not len(selected):
            reason = "no_feasible_direction"
            break
        upper = min(delta, float(np.min(1.0-y[selected])))
        def trial_cost(amount):
            return float(costs.sum()-costs[selected].sum()+
                         response.inverse_at(np.clip(y[selected]+amount, 0.0, 1.0), selected).sum())
        if trial_cost(upper) > budget:
            lo, hi = 0.0, upper
            for _ in range(60):
                mid = (lo+hi)/2.0
                if trial_cost(mid) <= budget:
                    lo = mid
                else:
                    hi = mid
            upper = lo
        if upper <= 1e-14:
            reason = ("shared_cost_budget_boundary" if costs.sum() >= budget-1e-10
                      else "step_tolerance")
            break
        y[selected] = np.clip(y[selected]+upper, 0.0, 1.0)
        costs[selected] = response.inverse_at(y[selected], selected)
        moves += 1
        trace.append(hypergraph.coverage_ratio(y))
        if costs.sum() >= budget-1e-10:
            reason = "shared_cost_budget_boundary"
            break
    if np.any(costs < -1e-12) or np.any(costs > caps+1e-10) or costs.sum() > budget+1e-8:
        raise AssertionError("Probability-direction feasibility failed")
    return costs, {"iterations": moves, "configured_M": int(iterations),
        "delta_y": delta, "configured_max_steps": int(max_steps), "reason": reason,
        "coverage_ratio": trace[-1], "training_trace": trace,
        "used_budget": float(costs.sum()), "unused_budget": float(budget-costs.sum()),
        "initial_probability": "zero (explicit completion of the paper ambiguity)",
        "weights": "expected add-node influence: (1-y_i) * dF_RR/dy_i",
        "direction": "Algorithm 3 weight-only greedy; saturation costs; no fixed cardinality",
        "variable": "y=p(c); exact inverse to recover c",
        "common_input_adaptations": ["shared RR influence oracle", "deterministic total allocated cost",
            "given heterogeneous saturation costs in the direction oracle", "feasible y-step bisection"],
        "no_original_approximation_claim": True, "postprocessing": None}


def path_influence(graph, seeds, horizon=10):
    """Native Algorithm 2, Eqs.(19)-(24), without RR or Monte Carlo substitution."""
    n = graph.n
    active = np.zeros(n)
    active[list(seeds)] = 1.0
    total = active.copy()
    if not graph.edges:
        return float(total.sum())
    source = np.fromiter((u for u,v in graph.edges), dtype=int)
    destination = np.fromiter((v for u,v in graph.edges), dtype=int)
    indegree = np.bincount(destination, minlength=n)
    probability = np.minimum(1.0, getattr(graph, "alpha", 1.0)/indegree[destination])
    for _ in range(int(horizon)):
        factors = 1.0-probability*active[source]
        logs = np.bincount(destination, weights=np.log(np.where(factors>0, factors, 1.0)), minlength=n)
        zeros = np.bincount(destination, weights=(factors == 0), minlength=n)
        received = np.where(zeros == 0, -np.expm1(logs), 1.0)
        active = received*(1.0-total)
        total += active
        if not np.any(active):
            break
    return float(total.sum())


def gd_cdb_native(graph, response, budget, iterations=100, samples=64, horizon=10, seed=42):
    """Native-model reference for Algorithms 1-3, with disclosed boundary choices.

    Sampling uses rejection to retain only seed sets satisfying C(S)<=B.
    This function does not impose sum_i(c_i)<=B and is NOT the common-input
    comparator. Failure to sample is reported, never replaced by another solver.
    """
    rng = np.random.default_rng(seed)
    y = np.zeros(graph.n)
    costs = response.inverse(y)  # initialize costs before the first use
    delta = 1.0/int(iterations)
    cache = {}
    def influence(nodes):
        key = tuple(sorted(map(int, nodes)))
        if key not in cache:
            cache[key] = path_influence(graph, key, horizon)
        return cache[key]
    for _ in range(int(iterations)):  # exactly M steps, per the prose
        seed_sets, logs = [], []
        for _sample in range(int(samples)):
            for _attempt in range(10000):
                nodes = np.flatnonzero(rng.random(graph.n) < y)
                if costs[nodes].sum() <= budget+1e-12:
                    break
            else:
                raise RuntimeError("Native GD-CDB rejection sampler exhausted; no substitute result")
            selected = np.zeros(graph.n, dtype=bool); selected[nodes] = True
            probability = np.where(selected, y, 1.0-y)
            logs.append(float(np.log(probability).sum()))
            seed_sets.append(set(map(int,nodes)))
        weights = np.zeros(graph.n)
        relative = np.exp(np.asarray(logs)-max(logs))  # common scale does not change ordering
        for nodes, weight in zip(seed_sets, relative):
            old = influence(nodes)
            for node in range(graph.n):
                if node not in nodes:
                    weights[node] += weight*(influence(nodes|{node})-old)
        direction = maximum_increment_set(weights, costs, budget, y < 1.0-1e-14)
        y[direction] = np.minimum(1.0, y[direction]+delta)
        costs = response.inverse(y)
    return costs, {"profile":"native seed-set-budget model", "M":iterations,"r":samples,"T":horizon,
        "explicit_completions":["zero initial y","cost initialized before use","exactly M steps",
                                "clip y to [0,1]","each direction node selected once"],
        "global_allocated_cost":float(costs.sum()),"global_cost_constraint_applied":False}


def native_budgeted_evaluation(hypergraph, probabilities, costs, budget, draws=1000, seed=43):
    """Independent estimate of Eq.(2), with infeasible seed sets contributing 0.

    This is an unnormalized, budget-truncated objective, not influence conditional
    on acceptance and not the ordinary untruncated probability-coverage score.
    """
    from scipy.sparse import csr_matrix
    matrix = csr_matrix((np.ones(len(hypergraph.nodes)),
                        (hypergraph.rows, hypergraph.nodes)), shape=(hypergraph.m, hypergraph.n))
    rng = np.random.default_rng(seed)
    values = np.zeros(int(draws))
    feasible = 0
    for i in range(int(draws)):
        selected = rng.random(hypergraph.n) < probabilities
        if costs[selected].sum() <= budget+1e-12:
            feasible += 1
            values[i] = float(np.mean(matrix@selected > 0))
    return float(values.mean()), {'draws':int(draws),'feasible_draws':feasible,
        'objective':'unnormalized probability-weighted feasible seed-set coverage',
        'standard_error':float(values.std(ddof=1)/np.sqrt(draws))}
