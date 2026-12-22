import heapq, math
from typing import List, Sequence, Set
import numpy as np

def _budget_cap_array(n: int, node_budget_cap):
    if np.isscalar(node_budget_cap):
        caps = np.full(n, float(node_budget_cap), dtype=float)
    else:
        caps = np.asarray(node_budget_cap, dtype=float)
        if len(caps) != n:
            raise ValueError("node_budget_cap length must match n")
    if np.any(caps <= 0):
        raise ValueError("node_budget_cap must be positive")
    return caps

def build_node_rr_index(n: int, rr_sets: Sequence[Set[int]]):
    """Record which RR sets contain each node."""
    node_rr = [set() for _ in range(n)]
    for rr_id, rr_set in enumerate(rr_sets):
        for node in rr_set:
            if 0 <= node < n:
                node_rr[node].add(rr_id)
    return node_rr

def node_selection_greedy(rr_sets: Sequence[Set[int]], k: int, node_rr=None):
    """Lazy maximum coverage, preserving the original gain/total/insertion ties."""
    if int(k)!=k:
        raise ValueError('k must be an integer')
    if k<=0 or not rr_sets:
        return []
    ranks = {}
    node_coverage = {} if node_rr is None else node_rr
    for rr_id, rr_set in enumerate(rr_sets):
        for node in rr_set:
            if node not in ranks:ranks[node]=len(ranks)
            if node_rr is None:node_coverage.setdefault(node,set()).add(rr_id)
    heap = [(-len(node_coverage[u]),-len(node_coverage[u]),rank,u,-1) for u,rank in ranks.items()]
    heapq.heapify(heap)
    covered = np.zeros(len(rr_sets),dtype=bool);selected=[]
    for step in range(int(k)):
        while heap:
            gain,total,rank,u,stamp = heapq.heappop(heap)
            if stamp==step:
                selected.append(u)
                for rr_id in node_coverage[u]:covered[rr_id]=True
                break
            gain = sum(not covered[rr_id] for rr_id in node_coverage[u])
            heapq.heappush(heap,(-gain,total,rank,u,step))
        else:break
    return selected

def build_multistart_budgets(n: int, rr_sets: Sequence[Set[int]], node_rr,
                           budget: float, node_budget_cap=1.0,
                           multipliers=(1.0,2.0,4.0)):
    """One greedy order, three prefixes; same allocations as independent starts."""
    caps=_budget_cap_array(n,node_budget_cap)
    multipliers=tuple(float(x) for x in multipliers)
    if not multipliers or len(set(multipliers))!=len(multipliers) or any(not np.isfinite(x) or x<=0 for x in multipliers):
        raise ValueError('Multipliers must be distinct finite positive numbers')
    if np.any(~np.isfinite(caps)) or not np.isfinite(budget) or budget<0 or budget>float(caps.sum()):
        raise ValueError('Infeasible budget or capacities')
    if node_rr is not None and len(node_rr)!=n:raise ValueError('node_rr length must match n')
    maximum=min(n,int(math.ceil(max(multipliers)*budget)))
    full_order=node_selection_greedy(rr_sets,maximum,node_rr=node_rr)
    if len(full_order)<maximum:
        selected=set(full_order)
        counts=np.fromiter((len(s) for s in node_rr),dtype=np.int64,count=n) if node_rr is not None else np.zeros(n,dtype=np.int64)
        if node_rr is None:
            for rr_set in rr_sets:
                for u in rr_set:counts[u]+=1
        rest=sorted((u for u in range(n) if u not in selected),key=lambda u:(-counts[u],u))
        full_order.extend(rest[:maximum-len(full_order)])
    starts=[]
    for multiplier in multipliers:
        order=full_order[:min(n,int(math.ceil(multiplier*budget)))]
        c=np.zeros(n);remaining=float(budget);share=1./multiplier
        for u in order:
            if remaining<=1e-12:break
            amount=min(share,remaining,float(caps[u]-c[u]));c[u]+=amount;remaining-=amount
        if remaining>1e-12:
            for u in order:
                amount=min(float(caps[u]-c[u]),remaining);c[u]+=amount;remaining-=amount
                if remaining<=1e-12:break
        if remaining>1e-12:
            for u in range(n):
                amount=min(float(caps[u]-c[u]),remaining)
                if amount>0:c[u]+=amount;remaining-=amount
                if remaining<=1e-12:break
        if remaining>1e-9 or abs(float(c.sum())-budget)>1e-8:
            raise ValueError('Unable to conserve the initialization budget')
        starts.append((f'{multiplier:g}B',c,order))
    return starts
