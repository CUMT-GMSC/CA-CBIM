import contextlib, inspect, math
import numpy as np
from method import unified_growth_solver as ug
from method.initialization import build_multistart_budgets, build_node_rr_index
from baselines.cim_tkdd.response import Response
from baselines.cim_tkdd.continuous_response import ContinuousResponse

def power_params(n,caps,gamma,seed=42,stratified=True,distribution="discrete"):
    rng=np.random.default_rng(seed)
    if distribution == "split_uniform":
        a = rng.choice(np.asarray(caps, dtype=float), n)
        concave = rng.random(n) < 0.5
        u = rng.random(n)
        k = np.where(concave, 0.25 + 0.75*u, 1.0 + 3.0*u)
        return {"cap": a, "gamma": k}
    if distribution != "discrete":
        raise ValueError("unknown power distribution")
    if stratified:
        pairs=np.asarray([(a,k) for a in caps for k in gamma],dtype=float)
        labels=np.arange(n,dtype=np.int64)%len(pairs)
        rng.shuffle(labels)
        a,k=pairs[labels].T.copy()
    else:
        a,k=rng.choice(caps,n),rng.choice(gamma,n)
    return {"cap":a,"gamma":k}

def response_for(n, family, shape, seed=42):
    if family in ['sqrt_square', 'wide']:
        params = power_params(n, [1., 2.], [.5, 2.], seed, False,
                              'split_uniform' if family == 'wide' else 'discrete')
        kind = 'power_cap_random'
        if shape != 'mixed':
            params['gamma'] = np.full(n, .5 if shape == 'concave' else 2.)
    else:
        types = Response.assign(n, [.85, .10, .05], 'curve', np.random.default_rng(seed)).types
        if shape != 'mixed':
            types[:] = 0 if shape == 'concave' else 2
        params = {'cap': np.ones(n), 'type': types}
        kind = 'cim_mixed' if family == 'cim' else 'tcss_mixed'
    return ContinuousResponse(kind, params), kind, params

@contextlib.contextmanager
def module_switch(variant):
    original=ug.exact_pairwise_transfer_phase
    original_lookahead=ug.exact_convex_lookahead_phase
    original_waterfill=ug.solve_concave_waterfill
    if variant=='w/o Convex-Lookahead':
        def slope_only(c,state,kind,params,convex_mask,**kwargs):
            # Both donor and receiver pools use current slopes. Passing the zero
            # mask disables average-loss donor ranking as well as secant receivers.
            kwargs['use_potential']=False
            return original(c,state,kind,params,np.zeros_like(convex_mask,dtype=bool),**kwargs)
        ug.exact_pairwise_transfer_phase=slope_only
    if variant=='w/o Concave-KKT':
        def no_kkt_pool(c,state,kind,params,concave_mask,convex_mask,**kwargs):
            # Keep the original concentration/splitting proposals that gather
            # budgets directly, but omit the additional KKT-waterfilled pool.
            return original_lookahead(c,state,kind,params,np.zeros_like(concave_mask,dtype=bool),convex_mask,**kwargs)
        def forbidden_waterfill(*args,**kwargs):
            raise AssertionError('KKT waterfill reached in w/o Concave-KKT')
        ug.exact_convex_lookahead_phase=no_kkt_pool
        ug.solve_concave_waterfill=forbidden_waterfill
    try:yield
    finally:
        ug.exact_pairwise_transfer_phase=original
        ug.exact_convex_lookahead_phase=original_lookahead
        ug.solve_concave_waterfill=original_waterfill

def initial_data(n,arrays,budget,caps,multipliers):
    rr=[set(map(int,r)) for r in arrays]
    index=build_node_rr_index(n,rr)
    starts=build_multistart_budgets(n,rr,index,budget,caps,multipliers=multipliers)
    return rr,starts

_no_secant_function=None
def no_secant_lookahead():
    global _no_secant_function
    if _no_secant_function is None:
        source=inspect.getsource(ug.exact_convex_lookahead_phase)
        before='secant = weights[receivers]*(cap_prob[receivers]-state.p[receivers])/np.maximum(caps[receivers]-c[receivers],1e-12)'
        after='secant = weights[receivers]*response_deriv(c,kind,params)[receivers]'
        assert source.count(before)==1
        changed=source.replace(before,after)
        scope={};exec(compile(changed,'<external_no_secant_lookahead>','exec'),ug.__dict__,scope)
        _no_secant_function=scope['exact_convex_lookahead_phase']
    return _no_secant_function

@contextlib.contextmanager
def switches(method):
    original=ug.exact_convex_lookahead_phase
    if method=='w/o Secant-All':ug.exact_convex_lookahead_phase=no_secant_lookahead()
    try:yield
    finally:ug.exact_convex_lookahead_phase=original

def run_unified(ctx,rr,kind,params,B,method,options):
    multipliers=(1.,) if method=='1B' else (1.,2.,4.)
    arrays,starts=initial_data(ctx.graph.n,rr.arrays,B,params['cap'],multipliers)
    state=ug.ExactRRState(ctx.graph.n,arrays)
    opts=dict(outer_rounds=4,pair_iters=150,candidate_count=15,lookahead_updates=8,
              min_transfer=1e-6,relative_improve_tol=1e-7,use_potential=True,
              receiver_candidate_count=None,enable_concave_equalization=True)
    if method=='w/o Bundle-Only':opts['lookahead_updates']=0
    if method in ['w/o Secant-Pairwise','w/o Secant-All']:opts['use_potential']=False
    opts.update(options)
    solutions=[];extra={}
    with switches(method):
        for label,initial,order in starts:
            c,info=ug.solve_unified_growth(initial,ctx.graph.n,arrays,kind,params,state=state,**opts)
            solutions.append((info['final_F'],label,c.copy(),info))
            extra['initial_'+label]=initial;extra['final_'+label]=c.copy()
    _,label,c,_=max(solutions,key=lambda a:a[0])
    return c,dict(selected_start=label,starts={x[1]:x[3] for x in solutions},settings=opts),extra

def project_capped_simplex(z,caps,B,tolerance=1e-12):
    z=np.asarray(z,dtype=float);caps=np.asarray(caps,dtype=float)
    assert np.isfinite(z).all() and 0<=B<=caps.sum()
    if B==0:return np.zeros_like(z)
    if B==caps.sum():return caps.copy()
    lo=float(np.min(z-caps));hi=float(np.max(z))
    for _ in range(100):
        mu=(lo+hi)/2.;c=np.clip(z-mu,0.,caps);total=float(c.sum())
        if abs(total-B)<=tolerance:break
        if total>B:lo=mu
        else:hi=mu
    residual=B-float(c.sum())
    if residual:
        candidates=np.flatnonzero(c<caps) if residual>0 else np.flatnonzero(c>0)
        for i in candidates:
            amount=min(residual,float(caps[i]-c[i])) if residual>0 else max(residual,-float(c[i]))
            c[i]+=amount;residual=B-float(c.sum())
            if abs(residual)<=tolerance:break
    assert c.min()>=0 and np.all(c<=caps) and abs(c.sum()-B)<=1e-8
    return c

def pga_derivative(c,kind,params):
    """Analytic gradient; floor only the singular sublinear-power branch."""
    if kind!='power_cap_random':return ug.response_deriv(c,kind,params)
    x=np.clip(np.asarray(c,dtype=float)/params['cap'],0.,1.)
    exponent=params['gamma']
    protected=np.where(exponent<1.,np.maximum(x,1e-12),x)
    return exponent/params['cap']*np.power(protected,exponent-1.)

def run_pga(ctx,rr,kind,params,B):
    arrays,starts=initial_data(ctx.graph.n,rr.arrays,B,params['cap'],(1.,))
    initial=starts[0][1];c=initial.copy();state=ug.ExactRRState(ctx.graph.n,arrays)
    state.set_probs(ug.response_prob(c,kind,params));initial_F=state.value();history=[]
    alpha=None;reason='max_iterations';evaluations=0
    for it in range(1,201):
        before=state.value();gradient=state.weights()*pga_derivative(c,kind,params)/rr.count
        maximum=float(np.max(np.abs(gradient)))
        if maximum==0:reason='zero_gradient';break
        if alpha is None:alpha=1./maximum
        step=alpha;accepted=False
        for backtrack in range(60):
            trial=project_capped_simplex(c+step*gradient,params['cap'],B)
            value=state.evaluate_probs(ug.response_prob(trial,kind,params));evaluations+=1
            if np.isfinite(value) and value>before:
                old=c;c=trial;state.set_probs(ug.response_prob(c,kind,params))
                if state.value()<=before:
                    c=old;state.set_probs(ug.response_prob(c,kind,params));reason='numerical_stall';break
                gain=state.value()-before
                history.append(dict(iteration=it,F=state.value(),gain=gain,alpha=step,backtracks=backtrack))
                accepted=True;alpha=min(step*2.,1e12);break
            step*=.5
        if not accepted:
            if reason!='numerical_stall':reason='backtracking_no_strict_increase'
            break
        if gain/max(abs(before),1e-12)<1e-7:reason='relative_gain';break
    assert state.value()>=initial_F
    return c,dict(initial_F=initial_F,final_F=state.value(),iterations=len(history),reason=reason,history=history,
        evaluations=evaluations,max_iterations=200,relative_gain_tolerance=1e-7,gradient='W*p_prime/theta',
        initial_step='1 / gradient infinity norm',step_update='double accepted step then halve on failure',
        projection='Euclidean capped-simplex scalar-multiplier bisection',
        singular_derivative_floor=1e-12,derivative_profile='analytic; floor only for gamma<1; convex zero derivative exactly zero',
        objective='unsmoothed exact RR probability coverage'),{'initial_1B':initial}

_sad_module=None
