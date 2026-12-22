"""Unified growth-rate-aware optimization of the exact RR coverage objective.

Three alternating proposal families: fixed-weight concave KKT equalization,
two-coordinate transfers, and multi-node convex concentration/splitting.
Every accepted allocation increases the same probability-coverage objective F.
KKT solves a separable proposal problem; golden search refines a local bracket.
Neither operation is a global optimizer of the full mixed-response objective.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

_COARSE_FRACS = np.array([1., .75, .5, .3, .15, .07, .03, .01, .003, .001, 2e-4, 3e-5])


def _parameters(n, kind, params):
    if kind not in ('power_cap_random', 'cim_mixed', 'tcss_mixed'):
        raise ValueError(f'Unsupported response kind: {kind}')
    out = {key: np.asarray(value).copy() for key, value in params.items()}
    caps = np.asarray(out['cap'], dtype=float)
    if caps.shape != (n,) or np.any(~np.isfinite(caps)) or np.any(caps <= 0):
        raise ValueError('cap must contain n finite positive capacities')
    out['cap'] = caps
    if 'budget_cap' in out:
        bounds = np.asarray(out['budget_cap'],dtype=float)
        if bounds.shape!=(n,) or np.any(~np.isfinite(bounds)) or np.any(bounds<=0):
            raise ValueError('budget_cap must contain n finite positive constraints')
        out['budget_cap'] = bounds
    key = 'gamma' if kind == 'power_cap_random' else 'type'
    values = out[key]
    if values.shape != (n,) or np.any(~np.isfinite(values)):
        raise ValueError(f'{key} must contain n finite values')
    if key == 'gamma' and np.any(values <= 0):
        raise ValueError('Power exponents must be positive')
    if key == 'type' and np.any(~np.isin(values, [0, 1, 2])):
        raise ValueError('Response types must be 0, 1 or 2')
    return out


def _bounds(params):
    """Allow legacy callers to constrain budget separately from response scale."""
    return params.get('budget_cap',params['cap'])


def response_prob(c, kind, params, nodes=None):
    caps = params['cap'] if nodes is None else params['cap'][nodes]
    x = np.clip(np.asarray(c, dtype=float) / caps, 0., 1.)
    if kind == 'power_cap_random':
        k = params['gamma'] if nodes is None else params['gamma'][nodes]
        return x ** k
    t = params['type'] if nodes is None else params['type'][nodes]
    if kind == 'cim_mixed':
        return np.where(t == 0, 2*x-x*x, np.where(t == 1, x, x*x))
    if kind == 'tcss_mixed':
        return np.where(t == 0, 2*x/(1+x), np.where(t == 1, x, x/(2-x)))
    raise ValueError(f'Unsupported response kind: {kind}')


def response_deriv(c, kind, params):
    """Feasible-side derivatives; the capacity's left derivative is retained.

    A 1e-12 normalized-budget floor is used for ranking singular zero endpoints;
    actual objective values and gains always use the unsmoothed response.
    """
    caps = params['cap']
    x = np.clip(np.asarray(c, dtype=float)/caps, 0., 1.)
    if kind == 'power_cap_random':
        k = params['gamma']
        return np.where(np.asarray(c)>caps,0.,k/caps * np.maximum(x, 1e-12)**(k-1))
    t = params['type']
    if kind == 'cim_mixed':
        return np.where(np.asarray(c)>caps,0.,np.where(t == 0, 2-2*x, np.where(t == 1, 1., 2*x))/caps)
    if kind == 'tcss_mixed':
        return np.where(np.asarray(c)>caps,0.,np.where(t == 0, 2/(1+x)**2, np.where(t == 1, 1., 2/(2-x)**2))/caps)
    raise ValueError(f'Unsupported response kind: {kind}')


def response_masks(kind, params):
    if kind == 'power_cap_random':
        return params['gamma'] < 1., params['gamma'] > 1.
    return params['type'] == 0, params['type'] == 2


class ExactRRState:
    """Sparse RR incidence, exact-zero bookkeeping and incremental weights."""

    def __init__(self, n, rr_sets, probs=None):
        self.n, self.theta = int(n), len(rr_sets)
        if self.n <= 0 or self.theta <= 0:
            raise ValueError('A positive node count and nonempty RR collection are required')
        # Keep the collection identity so a reused state cannot silently optimize
        # a different sample. Callers must treat RR incidence as immutable.
        self.rr_sets = rr_sets
        lengths = np.fromiter((len(r) for r in rr_sets), dtype=np.int64, count=self.theta)
        nodes = np.fromiter((u for r in rr_sets for u in r), dtype=np.int64, count=int(lengths.sum()))
        if np.any(nodes < 0) or np.any(nodes >= self.n):
            raise ValueError('RR node IDs must lie in [0,n)')
        indptr = np.empty(self.theta+1, dtype=np.int64)
        indptr[0] = 0
        np.cumsum(lengths, out=indptr[1:])
        self.MT = csr_matrix((np.ones(len(nodes)), nodes, indptr), shape=(self.theta, self.n))
        self.MT.sum_duplicates()
        self.MT.sort_indices()
        if np.any(self.MT.data != 1):
            raise ValueError('An RR set must not contain duplicate node IDs')
        self.M = self.MT.T.tocsr()
        self.M.sort_indices()
        self.incident_nodes = self.MT.indices
        self.incident_rows = np.repeat(np.arange(self.theta), np.diff(self.MT.indptr))
        self.history, self.stage_counts = [], {}
        self.accepted_updates = 0
        self.callback = None
        self.trace_callback = None
        if probs is not None:
            self.set_probs(probs)

    def _arrays(self, probs):
        p = np.asarray(probs, dtype=float)
        if p.shape != (self.n,) or np.any(~np.isfinite(p)) or np.any(p < 0) or np.any(p > 1):
            raise ValueError('Probabilities must be finite and lie in [0,1]')
        q = 1-p
        zero = q == 0  # Nearby probabilities are not silently rounded to 1.
        logq = np.zeros(self.n)
        np.log(q, out=logq, where=~zero)
        zeros = (np.asarray(self.MT @ zero.astype(float), dtype=np.int32)
                 if np.any(zero) else np.zeros(self.theta, dtype=np.int32))
        return p, q, zero, logq, np.asarray(self.MT @ logq), zeros

    @staticmethod
    def _value(logs, zeros):
        # expm1 also preserves small coverage probabilities near an empty budget.
        return float(np.mean(np.where(zeros == 0, -np.expm1(np.minimum(logs, 0.)), 1.)))

    def set_probs(self, probs):
        self.p, self.q, self.is_zero, self.logq, self.logs, self.zeros = self._arrays(np.array(probs, copy=True))
        self.prod = np.exp(np.minimum(self.logs, 0.))
        self.w0 = np.where(self.zeros == 0, self.prod, 0.)
        # Preserve expm1 accuracy for very small coverage probabilities. Using
        # 1-mean(w0) here would lose them to cancellation near zero budget.
        self.coverage = np.where(self.zeros == 0, -np.expm1(np.minimum(self.logs, 0.)), 1.)
        self._current_value = float(np.mean(self.coverage))
        self._weight_cache = None

    def value(self):
        return self._current_value

    def evaluate_probs(self, trial_p):
        arrays = self._arrays(trial_p)
        return self._value(arrays[4], arrays[5])

    def _weights(self, zeros, logs, is_zero, logq, prod=None, w0=None):
        # Normally one sparse multiplication and division replaces an exp for
        # every incidence. Retain the log-domain route for extreme products:
        # dividing a product that has already underflowed could lose a term.
        if np.any(logs < -700.):
            rows, nodes = self.incident_rows, self.incident_nodes
            terms = np.where(zeros[rows]-is_zero[nodes] == 0,
                             np.exp(np.minimum(logs[rows]-logq[nodes], 0.)), 0.)
            return np.maximum(np.bincount(nodes, weights=terms, minlength=self.n), 0.)
        if prod is None:
            prod = np.exp(np.minimum(logs, 0.))
        if w0 is None:
            w0 = np.where(zeros == 0, prod, 0.)
        weights = np.asarray(self.M @ w0)
        q = np.exp(logq)  # Exact zeros are handled separately below.
        np.divide(weights, q, out=weights, where=~is_zero)
        if np.any(is_zero):
            w1 = np.where(zeros == 1, prod, 0.)
            weights[is_zero] = self.M[is_zero] @ w1
        return np.maximum(weights, 0.)

    def weights(self):
        if self._weight_cache is None:
            self._weight_cache = self._weights(self.zeros, self.logs, self.is_zero, self.logq,
                                               self.prod, self.w0)
        return self._weight_cache

    def weights_at(self, trial_p):
        """Fresh proposal weights without mutating the current state or cache."""
        _, _, z, lq, logs, zeros = self._arrays(trial_p)
        return self._weights(zeros, logs, z, lq)

    def weights_after_node_change(self, node, new_probability):
        """Update proposal weights only through RR sets incident to one node.

        For p_node=1, these RR sets contribute zero marginal weight to every
        other node, including other saturated nodes. Splitting restores the
        released contributions. Intermediate probabilities are supported too.
        The changed node's own exclusion-product weight remains unchanged.
        Current probabilities and cached weights are never modified.
        """
        nodes, probabilities, affected = self._changes([node], [new_probability])
        node, probability = int(nodes[0]), float(probabilities[0])
        adjusted = self.weights().copy()
        if not len(affected) or probability == self.p[node]:
            return adjusted
        sub = self.MT[affected]
        local_rows = np.repeat(np.arange(len(affected)), np.diff(sub.indptr))
        incident_nodes = sub.indices
        q = 1-probability
        zero = q == 0
        logq = 0. if zero else float(np.log(q))
        logs = self.logs[affected] + (logq-self.logq[node])
        zeros = self.zeros[affected] + (int(zero)-int(self.is_zero[node]))
        old_terms = self._excluded_terms(affected[local_rows], incident_nodes)
        new_terms = np.where(zeros[local_rows]-self.is_zero[incident_nodes] == 0,
            np.exp(np.minimum(logs[local_rows]-self.logq[incident_nodes], 0.)), 0.)
        delta = new_terms-old_terms
        # Own marginal weight excludes its own probability, so it is invariant.
        delta[incident_nodes == node] = 0.
        adjusted += np.bincount(incident_nodes, weights=delta, minlength=self.n)
        np.maximum(adjusted, 0., out=adjusted)
        return adjusted

    def pair_overlap(self, donors, receivers):
        donors, receivers = np.asarray(donors, dtype=int), np.asarray(receivers, dtype=int)
        md, mr = self.M[donors], self.M[receivers]
        qd, qr = self.q[donors], self.q[receivers]
        dz, rz = self.is_zero[donors], self.is_zero[receivers]
        invd = np.divide(1., qd, out=np.zeros_like(qd), where=~dz)
        invr = np.divide(1., qr, out=np.zeros_like(qr), where=~rz)
        def product(a, b, zero_count):
            # Scale only stored entries and retain CSR format. No theta-wide
            # temporary or COO conversion is needed for each candidate pair.
            data = a.data*self.prod[a.indices]*(self.zeros[a.indices] == zero_count)
            scaled = csr_matrix((data, a.indices, a.indptr), shape=a.shape, copy=False)
            return (scaled @ b.T).toarray()
        out = product(md, mr, 0) * invd[:, None] * invr[None, :]
        if np.any(dz):
            idx = np.flatnonzero(dz)
            out[idx] += product(md[idx], mr, 1) * invr[None, :]
        if np.any(rz):
            idx = np.flatnonzero(rz)
            out[:, idx] += product(md, mr[idx], 1) * invd[:, None]
        if np.any(dz) and np.any(rz):
            ii, jj = np.flatnonzero(dz), np.flatnonzero(rz)
            out[np.ix_(ii, jj)] += product(md[ii], mr[jj], 2)
        out[donors[:, None] == receivers[None, :]] = 0.
        return np.maximum(out, 0.)

    def _changes(self, nodes, probabilities):
        nodes, probabilities = np.asarray(nodes, dtype=np.int64), np.asarray(probabilities, dtype=float)
        if nodes.ndim != 1 or probabilities.shape != nodes.shape or len(np.unique(nodes)) != len(nodes):
            raise ValueError('Changed node IDs must be unique and match the probabilities')
        if np.any(nodes < 0) or np.any(nodes >= self.n) or np.any(~np.isfinite(probabilities)) or np.any(probabilities < 0) or np.any(probabilities > 1):
            raise ValueError('Invalid probability update')
        slices = [self.M.indices[self.M.indptr[u]:self.M.indptr[u+1]] for u in nodes]
        affected = np.unique(np.concatenate(slices)) if slices else np.empty(0, dtype=np.int64)
        return nodes, probabilities, affected

    def _excluded_terms(self, rows, nodes):
        return np.where(self.zeros[rows]-self.is_zero[nodes] == 0,
                        np.exp(np.minimum(self.logs[rows]-self.logq[nodes], 0.)), 0.)

    def update(self, nodes, new_probs):
        nodes, new_probs, affected = self._changes(nodes, new_probs)
        old_weights = None
        if self._weight_cache is not None and len(affected):
            starts, lengths = self.MT.indptr[affected], np.diff(self.MT.indptr)[affected]
            cumulative = np.cumsum(lengths)-lengths
            offsets = np.repeat(starts, lengths)+np.arange(int(lengths.sum()))-np.repeat(cumulative, lengths)
            incident_nodes, incident_rows = self.MT.indices[offsets], np.repeat(affected, lengths)
            old_weights = self._excluded_terms(incident_rows, incident_nodes)
        for u, p in zip(nodes, new_probs):
            q = 1-float(p); zero = q == 0; lq = 0. if zero else float(np.log(q))
            rows = self.M.indices[self.M.indptr[u]:self.M.indptr[u+1]]
            self.logs[rows] += lq-self.logq[u]
            self.zeros[rows] += int(zero)-int(self.is_zero[u])
            self.p[u], self.q[u], self.is_zero[u], self.logq[u] = p, q, zero, lq
        self.prod[affected] = np.exp(np.minimum(self.logs[affected], 0.))
        self.w0[affected] = np.where(self.zeros[affected] == 0, self.prod[affected], 0.)
        self.coverage[affected] = np.where(self.zeros[affected] == 0,
            -np.expm1(np.minimum(self.logs[affected], 0.)), 1.)
        # Summation is cheap; recomputing it avoids accumulating scalar drift
        # over thousands of accepted updates while all exponentials stay local.
        self._current_value = float(np.mean(self.coverage))
        if old_weights is not None:
            delta = self._excluded_terms(incident_rows, incident_nodes)-old_weights
            self._weight_cache += np.bincount(incident_nodes, weights=delta, minlength=self.n)
            np.maximum(self._weight_cache, 0., out=self._weight_cache)

    def local_delta_F(self, changed_nodes, new_probs):
        nodes, probs, affected = self._changes(changed_nodes, new_probs)
        if not len(affected):
            return 0.
        logs, zeros = self.logs[affected].copy(), self.zeros[affected].copy()
        old = self.w0[affected]
        for u, p in zip(nodes, probs):
            q = 1-float(p); zero = q == 0; lq = 0. if zero else float(np.log(q))
            rows = self.M.indices[self.M.indptr[u]:self.M.indptr[u+1]]
            positions = np.searchsorted(affected, rows)
            logs[positions] += lq-self.logq[u]
            zeros[positions] += int(zero)-int(self.is_zero[u])
        new = np.where(zeros == 0, np.exp(np.minimum(logs, 0.)), 0.)
        return float(np.sum(old-new)/self.theta)


def _feasible(c, caps, budget):
    tolerance = 1e-9*max(1., abs(budget))
    if np.any(~np.isfinite(c)) or np.any(c < -tolerance) or np.any(c > caps+tolerance) or abs(float(c.sum())-budget) > tolerance:
        raise ValueError('The allocation violates the fixed budget or node capacities')


def _accept(c, state, trial, kind, params, stage, minimum_gain=1e-12, full=False,
            evaluated_value=None):
    """The only allocation-commit path; test F and feasibility before acceptance."""
    _feasible(trial, _bounds(params), float(c.sum()))
    changed = np.flatnonzero(trial != c)
    if not len(changed):
        return c, False
    before = state.value()
    if full:
        probability = response_prob(trial, kind, params)
        # A full proposal may already have been evaluated at this same state.
        # This private argument is only supplied by the two proposal routines.
        gain = (state.evaluate_probs(probability) if evaluated_value is None else evaluated_value)-before
    else:
        probability = response_prob(trial[changed], kind, params, changed)
        gain = state.local_delta_F(changed, probability)
    if not np.isfinite(gain) or gain <= minimum_gain:
        return c, False
    if full:
        state.set_probs(probability)
    else:
        state.update(changed, probability)
        if (state.accepted_updates+1) % 50 == 0:
            state.set_probs(response_prob(trial, kind, params))
    after = state.value()
    if after <= before:
        state.set_probs(response_prob(c, kind, params))
        return c, False
    state.accepted_updates += 1
    state.stage_counts[stage] = state.stage_counts.get(stage, 0)+1
    state.history.append({'iteration':state.accepted_updates, 'stage':stage, 'F':after, 'exact_gain':after-before})
    if state.callback is not None:
        state.callback(state.accepted_updates)
    if state.trace_callback is not None:
        state.trace_callback(trial.copy(), after, stage)
    return trial, True


def solve_concave_waterfill(W_idx, idx, total_budget, kind, params):
    """Solve max sum_i W_i p_i(c_i) at fixed weights and fixed concave budget.

    Inverse marginal functions are closed form. A scalar log-multiplier is
    found by bisection. The resulting vector is a proposal for the full F.
    """
    idx = np.asarray(idx, dtype=int); weights = np.asarray(W_idx, dtype=float)
    caps = _bounds(params)[idx]
    scales = params['cap'][idx]
    effective_caps = np.minimum(caps,scales)
    total_budget = float(total_budget)
    if weights.shape != caps.shape or np.any(~np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError('Concave weights must be finite and nonnegative')
    if total_budget < -1e-10 or total_budget > float(caps.sum())+1e-10:
        raise ValueError('Infeasible concave-pool budget')
    total_budget = min(max(total_budget, 0.), float(caps.sum()))
    concave, _ = response_masks(kind, params)
    if not np.all(concave[idx]):
        raise ValueError('The KKT pool must contain concave response nodes only')
    if not len(idx) or total_budget == 0:
        return np.zeros(len(idx))
    if total_budget == float(caps.sum()):
        return caps.copy()
    positive = weights > 0
    prop = np.zeros(len(idx))
    positive_capacity = float(effective_caps[positive].sum())
    target = min(total_budget, positive_capacity)
    if target >= positive_capacity:
        prop[positive] = effective_caps[positive]
    elif target > 0:
        active_scales, active_caps = scales[positive], effective_caps[positive]
        log_weight, log_cap = np.log(weights[positive]), np.log(active_scales)
        if kind == 'power_cap_random':
            k = params['gamma'][idx][positive]
            base = log_weight+np.log(k)-log_cap
            def allocation(log_lam):
                return np.minimum(active_caps,active_scales*np.exp(np.clip((base-log_lam)/(1-k), -745., 0.)))
        elif kind == 'cim_mixed':
            base = np.log(2.)+log_weight-log_cap
            def allocation(log_lam):
                return np.minimum(active_caps,active_scales*(-np.expm1(np.minimum(log_lam-base, 0.))))
        elif kind == 'tcss_mixed':
            base = np.log(2.)+log_weight-log_cap
            def allocation(log_lam):
                return np.minimum(active_caps,active_scales*np.expm1(np.clip((base-log_lam)/2, 0., np.log(2.))))
        else:
            raise ValueError(f'Unsupported response kind: {kind}')
        lo, hi = float(base.min()-64.), float(base.max()+1.)
        stride = 1.
        while float(allocation(hi).sum()) > target:
            hi += stride; stride *= 2
            if not np.isfinite(hi):raise FloatingPointError('Cannot bracket the KKT multiplier')
        for _ in range(80):
            mid = (lo+hi)/2
            if mid == lo or mid == hi:break
            if float(allocation(mid).sum()) > target:lo = mid
            else:hi = mid
        prop[positive] = allocation(hi)
    # Spend any numerical residual or budget beyond the positive-weight caps.
    remaining = total_budget-float(prop.sum())
    order = np.argsort(-weights, kind='stable')
    for j in order:
        if remaining <= 0:break
        amount = min(remaining, float(caps[j]-prop[j]))
        prop[j] += amount;remaining -= amount
    if abs(float(prop.sum())-total_budget) > 1e-8*max(1.,total_budget):
        raise FloatingPointError('KKT allocation did not conserve its budget')
    return prop


def concave_equalization_step(c, state, kind, params, concave_mask, inner_iters=4):
    idx = np.flatnonzero(concave_mask)
    total = float(c[idx].sum())
    if not len(idx) or total <= 0 or total >= float(_bounds(params)[idx].sum()):
        return c, False
    improved = False
    for _ in range(inner_iters):
        proposal = solve_concave_waterfill(state.weights()[idx], idx, total, kind, params)
        best, best_value = None, state.value()
        for step in (1., .5, .25, .125):
            trial = c.copy();trial[idx] += step*(proposal-c[idx])
            value = state.evaluate_probs(response_prob(trial, kind, params))
            if value > best_value+1e-12:best,best_value = trial,value
        if best is None:break
        c, accepted = _accept(c, state, best, kind, params, 'concave_equalization',
                              full=True, evaluated_value=best_value)
        if not accepted:break
        improved = True
    return c, improved


def _pair_gain_scalar(u, v, cu, cv, pu, pv, wu, wv, wuv, delta, kind, params, theta):
    nodes = np.array([u,v])
    new = response_prob(np.array([cu-delta,cv+delta]), kind, params, nodes)
    dp,dq = new[0]-pu,new[1]-pv
    return float((wu*dp+wv*dq-wuv*dp*dq)/theta)


def _golden_refine(u, v, cu, cv, pu, pv, wu, wv, wuv, lo, hi, kind, params, theta, iters=14):
    """Fixed-count local refinement; coarse candidates are retained separately."""
    phi = .6180339887498949
    def gain(delta):return _pair_gain_scalar(u,v,cu,cv,pu,pv,wu,wv,wuv,delta,kind,params,theta)
    x1,x2 = hi-phi*(hi-lo),lo+phi*(hi-lo)
    f1,f2 = gain(x1),gain(x2)
    for _ in range(iters):
        if f1 < f2:
            lo,x1,f1 = x1,x2,f2;x2 = lo+phi*(hi-lo);f2 = gain(x2)
        else:
            hi,x2,f2 = x2,x1,f1;x1 = hi-phi*(hi-lo);f1 = gain(x1)
    return (x1,f1) if f1 >= f2 else (x2,f2)


def exact_pairwise_transfer_phase(c, state, kind, params, convex_mask,
                                  max_iters=200, candidate_count=15,
                                  min_transfer=1e-6, rel_tol=1e-7,
                                  use_potential=True, receiver_candidate_count=None):
    caps = _bounds(params);has_convex,all_convex = bool(convex_mask.any()),bool(convex_mask.all())
    cap_prob = response_prob(caps,kind,params)
    accepted = 0
    for _ in range(max_iters):
        weights = state.weights();gradient = weights*response_deriv(c, kind, params)
        da,ra = np.flatnonzero(c >= min_transfer),np.flatnonzero(caps-c >= min_transfer)
        if not len(da) or not len(ra):break
        dg = da[np.argsort(gradient[da], kind='stable')[:candidate_count]]
        if has_convex:
            loss = weights[da]*state.p[da]/np.maximum(c[da],1e-12)
            davg = da[np.argsort(loss,kind='stable')[:candidate_count]]
            donors = davg if all_convex else np.unique(np.r_[dg,davg])
        else:donors = dg
        rcount = candidate_count if receiver_candidate_count is None else receiver_candidate_count
        receivers = ra[np.argsort(-gradient[ra],kind='stable')[:rcount]]
        if has_convex and use_potential:
            secant = weights[ra]*(cap_prob[ra]-state.p[ra])/np.maximum(caps[ra]-c[ra],1e-12)
            receivers = np.unique(np.r_[receivers,ra[np.argsort(-secant,kind='stable')[:candidate_count]]])
        shared = state.pair_overlap(donors,receivers)
        maximum = np.minimum(c[donors,None],(caps[receivers]-c[receivers])[None,:])
        steps = maximum[:,:,None]*_COARSE_FRACS
        dn,rn = donors[:,None,None],receivers[None,:,None]
        dp = response_prob(c[dn]-steps,kind,params,dn)-state.p[dn]
        dq = response_prob(c[rn]+steps,kind,params,rn)-state.p[rn]
        gains = (weights[dn]*dp+weights[rn]*dq-shared[:,:,None]*dp*dq)/state.theta
        gains[(dn==rn)|(steps<min_transfer)] = -np.inf
        best_index = np.argmax(gains,axis=2)
        best_values = np.take_along_axis(gains,best_index[:,:,None],axis=2)[:,:,0]
        best_gain,best_move = -np.inf,None
        for flat in np.argsort(-best_values.ravel(),kind='stable')[:5]:
            di,ri = divmod(int(flat),len(receivers));gain = float(best_values[di,ri])
            if not np.isfinite(gain):continue
            u,v = int(donors[di]),int(receivers[ri]);index = int(best_index[di,ri])
            if gain > best_gain:best_gain,best_move = gain,(u,v,float(steps[di,ri,index]))
            lo = max(min_transfer,float(steps[di,ri,index+1]) if index+1<len(_COARSE_FRACS) else 0.)
            hi = float(steps[di,ri,index-1]) if index>0 else float(maximum[di,ri])
            if hi-lo > 1e-9:
                delta,gain = _golden_refine(u,v,c[u],c[v],state.p[u],state.p[v],weights[u],weights[v],
                                          shared[di,ri],lo,hi,kind,params,state.theta)
                if delta >= min_transfer and gain > best_gain:best_gain,best_move = gain,(u,v,delta)
        threshold = max(1e-12,rel_tol*state.value())
        if best_move is None or best_gain <= threshold:break
        u,v,delta = best_move
        trial = c.copy();trial[u] -= delta;trial[v] += delta
        c,ok = _accept(c,state,trial,kind,params,'pair',minimum_gain=threshold)
        if not ok:break
        accepted += 1
    return c,accepted


def exact_convex_lookahead_phase(c, state, kind, params, concave_mask, convex_mask,
                                max_updates=10, candidate_count=10, min_transfer=1e-6):
    if not convex_mask.any():return c,0
    caps = _bounds(params);ci = np.flatnonzero(concave_mask);has_conc = bool(len(ci))
    cap_prob = response_prob(caps,kind,params)
    conc_capacity = float(caps[ci].sum());accepted = 0
    for operation in ['concentration','split']:
        for _ in range(max_updates):
            weights = state.weights();current = state.value();best_gain,best = 1e-12,None
            donors = np.flatnonzero(c >= min_transfer)
            receivers = np.flatnonzero(caps-c >= min_transfer)
            if not len(donors) or not len(receivers):break
            loss = weights[donors]*state.p[donors]/np.maximum(c[donors],1e-12)
            donor_order = donors[np.argsort(loss,kind='stable')]
            secant = weights[receivers]*(cap_prob[receivers]-state.p[receivers])/np.maximum(caps[receivers]-c[receivers],1e-12)
            receiver_order = receivers[np.argsort(-secant,kind='stable')]
            total_concave = float(c[ci].sum())
            if operation == 'concentration':
                candidates = receiver_order[convex_mask[receiver_order]][:candidate_count]
            else:candidates = donor_order[convex_mask[donor_order]][:candidate_count]
            for node in candidates:
                node = int(node)
                amount = float(caps[node]-c[node]) if operation=='concentration' else float(c[node])
                trial = c.copy();remaining = amount
                order = donor_order if operation=='concentration' else receiver_order
                changed = [node]
                for other in order:
                    other = int(other)
                    if other==node:continue
                    available = float(c[other]) if operation=='concentration' else float(caps[other]-c[other])
                    moved = min(available,remaining)
                    if moved < min_transfer:continue
                    trial[other] += -moved if operation=='concentration' else moved
                    remaining -= moved;changed.append(other)
                    if remaining<=1e-12:break
                # Only a complete balanced transfer is eligible; no residual is discarded.
                if remaining<=1e-12 and len(changed)>1:
                    trial[node] += amount if operation=='concentration' else -amount
                    changed = np.asarray(changed)
                    gain = state.local_delta_F(changed,response_prob(trial[changed],kind,params,changed))
                    if gain>best_gain:best_gain,best = gain,(trial,False)
                feasible_pool = has_conc and ((total_concave >= amount) if operation=='concentration'
                                              else (conc_capacity-total_concave >= amount))
                if feasible_pool:
                    trial = c.copy()
                    trial[node] = caps[node] if operation=='concentration' else 0.
                    # Discount newly covered RR sets (or restore them on split)
                    # before KKT waterfilling. Do not reuse the old pool weights.
                    trial_probability = response_prob(trial[node],kind,params,node)
                    adjusted = state.weights_after_node_change(node,trial_probability)
                    target = total_concave-amount if operation=='concentration' else total_concave+amount
                    trial[ci] = solve_concave_waterfill(adjusted[ci],ci,target,kind,params)
                    gain = state.evaluate_probs(response_prob(trial,kind,params))-current
                    if gain>best_gain:best_gain,best = gain,(trial,True)
            if best is None:break
            c,ok = _accept(c,state,best[0],kind,params,'convex_'+operation,full=best[1],
                           evaluated_value=current+best_gain if best[1] else None)
            if not ok:break
            accepted += 1
    return c,accepted


def solve_unified_growth(initial, n, rr_sets, kind, params,
                         outer_rounds=4, pair_iters=150, candidate_count=15,
                         lookahead_updates=8, *, min_transfer=1e-6,
                         relative_improve_tol=1e-7, use_potential=True,
                         receiver_candidate_count=None, enable_concave_equalization=True,
                         progress_callback=None, trace_callback=None, state=None):
    """Optimize one start, optionally reusing an immutable RR incidence state.

    Reuse shares only the sample matrices: probabilities, caches, histories and
    callbacks are reset for every start. The RR collection must be the same
    object used to construct state and must not be mutated during reuse.
    """
    params = _parameters(int(n),kind,params)
    c = np.asarray(initial,dtype=float).copy()
    if c.shape != (n,):raise ValueError('Initial allocation must contain n entries')
    limits = [outer_rounds,pair_iters,lookahead_updates,candidate_count]
    if any(not np.isfinite(v) or int(v)!=v or v<0 for v in limits) or candidate_count<=0:
        raise ValueError('Invalid search limits')
    if min_transfer<=0 or not np.isfinite(min_transfer) or not np.isfinite(relative_improve_tol) or relative_improve_tol<0:
        raise ValueError('Invalid numerical tolerances')
    if receiver_candidate_count is not None and (not np.isfinite(receiver_candidate_count) or int(receiver_candidate_count)!=receiver_candidate_count or receiver_candidate_count<=0):
        raise ValueError('The receiver candidate count must be positive')
    _feasible(c,_bounds(params),float(c.sum()))
    concave,convex = response_masks(kind,params)
    if state is None:
        state = ExactRRState(n,rr_sets)
    elif state.n != n or state.rr_sets is not rr_sets:
        raise ValueError('A reused state must refer to the same node count and RR collection')
    state.set_probs(response_prob(c,kind,params))
    state.history, state.stage_counts = [], {}
    state.accepted_updates = 0
    initial_F = state.value()
    state.history.append({'iteration':0,'stage':'initial','F':initial_F})
    state.callback,state.trace_callback = progress_callback,trace_callback
    completed_rounds = 0
    stationary_round = False
    for _ in range(int(outer_rounds)):
        before = state.value();updates_before = state.accepted_updates;completed_rounds += 1
        if enable_concave_equalization:
            c,_ = concave_equalization_step(c,state,kind,params,concave,inner_iters=4)
        c,_ = exact_pairwise_transfer_phase(c,state,kind,params,convex,max_iters=int(pair_iters),
            candidate_count=int(candidate_count),min_transfer=min_transfer,rel_tol=relative_improve_tol,
            use_potential=use_potential,receiver_candidate_count=receiver_candidate_count)
        c,_ = exact_convex_lookahead_phase(c,state,kind,params,concave,convex,
            max_updates=int(lookahead_updates),candidate_count=int(candidate_count),min_transfer=min_transfer)
        # Equalization must also have stopped moving. Zero pair/lookahead moves
        # alone do not imply that another equalization step would be redundant.
        stationary_round = state.accepted_updates == updates_before
        if stationary_round or state.value()-before<=1e-10:break
    if enable_concave_equalization and not stationary_round:
        c,_ = concave_equalization_step(c,state,kind,params,concave,inner_iters=2)
    _feasible(c,_bounds(params),float(np.asarray(initial).sum()))
    assert state.value()>=initial_F
    assert all(b['F']>a['F'] for a,b in zip(state.history,state.history[1:]))
    return c,dict(initial_F=initial_F,final_F=state.value(),history=state.history,
        stage_counts=state.stage_counts,accepted_updates=state.accepted_updates,
        ordinary_iterations=state.stage_counts.get('pair',0),completed_outer_rounds=completed_rounds,
        settings=dict(outer_rounds=int(outer_rounds),pair_iters=int(pair_iters),candidate_count=int(candidate_count),
            lookahead_updates=int(lookahead_updates),min_transfer=min_transfer,
            relative_improve_tol=relative_improve_tol,use_potential=bool(use_potential),
            receiver_candidate_count=receiver_candidate_count,
            enable_concave_equalization=bool(enable_concave_equalization)),
        objective='exact_rr_probability_coverage',concave_proposal='fixed-weight separable KKT with exact-F acceptance',
        line_search='coarse fractions and fixed-count local golden refinement',budget_threshold=None)
