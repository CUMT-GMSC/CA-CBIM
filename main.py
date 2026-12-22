"""CA-CBIM: one graph, common training samples, held-out evaluation."""
import argparse
import csv
import os
from pathlib import Path
import random
from time import perf_counter
from types import SimpleNamespace

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
from baselines.cim_tkdd.graph import Graph
from baselines.protocol import run_comparison
from experiments.engine import response_for, run_pga, run_unified, module_switch

ROOT = Path(__file__).resolve().parent
VARIANTS = {'CA-CBIM':'1B', 'multi':'Full', 'no-kkt':'w/o Concave-KKT',
            'no-pair':'w/o Pair-Refine', 'no-lookahead':'w/o Convex-Lookahead',
            'no-bundle':'w/o Bundle-Only', 'no-secant':'w/o Secant-All',
            'no-pair-secant':'w/o Secant-Pairwise'}
METHODS = list(VARIANTS) + ['PGA','UC','UC+CD','Greedy','GD-CDB','SADPEA']


def optimize(name, ctx, rr, response, kind, params, budget, args):
    if name in VARIANTS:
        variant = VARIANTS[name]
        options = dict(pair_iters=args.pairs, candidate_count=args.candidates)
        if name == 'no-kkt':
            options.update(enable_concave_equalization=False)
        if name == 'no-pair':
            options.update(pair_iters=0)
        if name == 'no-lookahead':
            options.update(use_potential=False, lookahead_updates=0)
        with module_switch(variant):
            return run_unified(ctx, rr, kind, params, budget, variant, options)[0]
    if name == 'PGA':
        return run_pga(ctx, rr, kind, params, budget)[0]
    return run_comparison('CD' if name == 'UC+CD' else name, ctx.graph,
                          rr.arrays, response, budget, args.seed, args.setting)[0]


def coverage(samples, p):
    return float(1 - np.mean([np.prod(1 - p[nodes]) for nodes in samples]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graph', type=Path, default=ROOT/'datasets/demo.txt')
    parser.add_argument('--setting', choices=['sqrt_square','wide','cim','tcss'], default='sqrt_square')
    parser.add_argument('--regime', choices=['mixed','concave','convex'], default='mixed')
    parser.add_argument('--cost', choices=['standard','degree','unit'], default='standard')
    parser.add_argument('--budgets', type=float, nargs='+', default=[10])
    parser.add_argument('--methods', choices=METHODS, nargs='+', default=['CA-CBIM'])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--train', type=int, default=2000)
    parser.add_argument('--eval', type=int, default=2000)
    parser.add_argument('--pairs', type=int, default=150)
    parser.add_argument('--candidates', type=int, default=15)
    parser.add_argument('--output', type=Path, default=ROOT/'outputs')
    args = parser.parse_args()
    if min(args.train,args.eval,args.candidates) < 1 or min(args.seed,args.pairs)<0:
        parser.error('Check sample sizes, seed and search limits.')
    if args.setting == 'wide' and args.regime != 'mixed':
        parser.error('wide is a mixed-response experiment.')
    graph = Graph.read(args.graph)
    if not graph.n:
        parser.error('Empty graph.')
    ctx = SimpleNamespace(graph=graph)
    response,kind,params = response_for(graph.n,args.setting,args.regime,args.seed)
    if args.cost != 'standard':
        from baselines.cim_tkdd.continuous_response import ContinuousResponse
        degree = np.log1p([len(row) for row in graph.outgoing])
        params['cap'] = np.ones(graph.n)
        if args.cost == 'degree' and degree.max()>0:
            params['cap'] += degree / degree.max()
        response = ContinuousResponse(kind,params)
    cap = params['cap']
    if not all(0 < b <= cap.sum() for b in args.budgets):
        parser.error('Budget must be positive and at most the sum of caps.')

    def sample(size, stream):
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, stream]))
        return graph.sample(size, rng)

    rr = SimpleNamespace(arrays=sample(args.train,1001), count=args.train)
    evaluation = sample(args.eval,2001)
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'scores.csv').open('w', newline='', encoding='utf8') as f:
        for i,(b,name) in enumerate((b,m) for b in args.budgets for m in args.methods):
            random.seed(args.seed)
            np.random.seed(args.seed)
            start = perf_counter()
            c = np.asarray(optimize(name,ctx,rr,response,kind,params,b,args))
            seconds = perf_counter()-start
            if (c.shape!=cap.shape or not np.isfinite(c).all() or c.min() < -1e-9
                    or (c-cap).max()>1e-9 or c.sum()>b+1e-9):
                raise ValueError(f'Infeasible allocation from {name}')
            p = response.probability(c)
            row = dict(graph=args.graph.name,setting=args.setting,regime=args.regime,
                       cost=args.cost,seed=args.seed,train=args.train,eval=args.eval,
                       pairs=args.pairs,candidates=args.candidates,budget=b,method=name,
                       train_F=coverage(rr.arrays,p),eval_F=coverage(evaluation,p),
                       sum_c=c.sum(),runtime_s=seconds)
            if i == 0:
                writer = csv.DictWriter(f,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            np.savez_compressed(args.output/f'{name}_B{b:g}.npz',node_ids=graph.node_ids,
                                c=c,p=p,**params)
            print(f"{name:16} B={b:g} train={row['train_F']:.9%} eval={row['eval_F']:.9%} spent={c.sum():.8f} time={seconds:.3f}s",flush=True)


if __name__ == '__main__':
    main()
