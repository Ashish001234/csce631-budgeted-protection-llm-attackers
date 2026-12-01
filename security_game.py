"""Five-target security games. Pure NumPy/SciPy; never calls an LLM API."""
from dataclasses import dataclass
from itertools import combinations
import json
import numpy as np
from scipy.optimize import linprog, minimize, minimize_scalar
from scipy.special import softmax, logsumexp

TOL = 1e-8

@dataclass
class Game:
    game_id: str
    defender_uncovered: np.ndarray
    defender_covered: np.ndarray
    attacker_uncovered: np.ndarray
    attacker_covered: np.ndarray
    resources: int = 2

    def __post_init__(self):
        for key in self.fields():
            setattr(self, key, np.asarray(getattr(self, key), dtype=float))
        n = len(self.defender_uncovered)
        if any(getattr(self,k).shape != (n,) for k in self.fields()):
            raise ValueError('Payoff arrays must have matching one-dimensional shapes')
        if not all(np.isfinite(getattr(self,k)).all() for k in self.fields()):
            raise ValueError('Nonfinite payoff')
        if not 0 < self.resources < n:
            raise ValueError('Invalid resource count')

    @staticmethod
    def fields():
        return ('defender_uncovered','defender_covered','attacker_uncovered','attacker_covered')

    @property
    def n(self): return len(self.defender_uncovered)

    def normalized(self):
        arrays=[]
        for lo,hi in [(self.defender_uncovered,self.defender_covered),
                      (self.attacker_uncovered,self.attacker_covered)]:
            base=min(lo.min(),hi.min()); span=max(lo.max(),hi.max())-base
            if span <= 0: raise ValueError('Constant player payoffs cannot be normalized')
            arrays.extend([(lo-base)/span,(hi-base)/span])
        return arrays

    def utilities(self,c):
        c=validate_coverage(self,c)
        du,dc,au,ac=self.normalized()
        return du+c*(dc-du),au+c*(ac-au)

    def to_dict(self):
        return dict(game_id=self.game_id,resources=self.resources,
                    **{k:getattr(self,k).tolist() for k in self.fields()})

def validate_coverage(g,c):
    c=np.asarray(c,dtype=float)
    if c.shape!=(g.n,) or not np.isfinite(c).all() or c.min() < -TOL or c.max()>1+TOL or abs(c.sum()-g.resources)>TOL:
        raise ValueError('Coverage must be in [0,1] and sum to the exact resource budget')
    return c

def subset_matrix(g):
    return np.array([[int(i in subset) for i in range(g.n)]
                     for subset in combinations(range(g.n),g.resources)],dtype=float)

def coverage_mixture(g,c):
    """Decompose marginals into a distribution over exact-size protected subsets."""
    c=validate_coverage(g,c); S=subset_matrix(g)
    result=linprog(np.zeros(len(S)),A_eq=np.vstack([S.T,np.ones(len(S))]),
                   b_eq=np.r_[c,1],bounds=(0,None),method='highs')
    if not result.success: raise RuntimeError(result.message)
    p=np.maximum(result.x,0);p/=p.sum()
    if not np.allclose(p@S,c,atol=TOL): raise RuntimeError('Invalid mixture decomposition')
    return S,p

def uniform(g): return np.full(g.n,g.resources/g.n)

def loss_weighted(g):
    S=subset_matrix(g); losses=-g.defender_uncovered
    if np.any(losses<=0): raise ValueError('Loss-weighted baseline requires negative raw uncovered defender payoffs')
    p=np.exp(S@np.log(losses));p/=p.sum()
    return p@S

def random_coverage(g,rng):
    S=subset_matrix(g)
    return rng.dirichlet(np.ones(len(S)))@S

def best_response(g,c,tie='strong'):
    d,a=g.utilities(c); ids=np.flatnonzero(a>=a.max()-TOL)
    if tie=='strong': return int(ids[np.argmax(d[ids])])
    if tie=='adverse': return int(ids[np.argmin(d[ids])])
    raise ValueError('Unknown tie convention')

def sse(g):
    du,dc,au,ac=g.normalized(); ad=ac-au; dd=dc-du
    candidates=[]
    for target in range(g.n):
        # U_A(j,c) <= U_A(target,c) for every j.
        A=np.diag(ad); A[:,target]-=ad[target]
        objective=np.zeros(g.n);objective[target]=-dd[target]
        r=linprog(objective,A_ub=A,b_ub=au[target]-au,
                  A_eq=np.ones((1,g.n)),b_eq=[g.resources],bounds=(0,1),method='highs')
        if not r.success: continue
        c=validate_coverage(g,r.x);d,a=g.utilities(c)
        if a[target]<a.max()-TOL: raise RuntimeError('LP violates best response condition')
        candidates.append((float(d[target]),target,c))
    if not candidates: raise RuntimeError('No feasible SSE LP')
    value,target,c=max(candidates,key=lambda item:item[0])
    return {'coverage':c,'value':value,'target':target}

def quantal(g,c,lam):
    if not np.isfinite(lam) or lam<0: raise ValueError('lambda must be finite and nonnegative')
    return softmax(lam*g.utilities(c)[1])

def qr_value_gradient(g,c,lam):
    d,a=g.utilities(c);du,dc,au,ac=g.normalized();q=softmax(lam*a)
    value=float(q@d)
    grad=q*(dc-du)+lam*(ac-au)*q*(d-value)
    return value,grad

def fitted_defense(g,lam,seed=0,random_starts=12):
    rng=np.random.default_rng(seed)
    starts=[uniform(g),loss_weighted(g),sse(g)['coverage']]
    starts += [random_coverage(g,rng) for _ in range(random_starts)]
    candidates=[(qr_value_gradient(g,c,lam)[0],c.copy()) for c in starts]
    failures=0
    for c in starts:
        def fun(x):
            # SLSQP temporarily leaves the equality surface; use direct payoff formula.
            du,dc,au,ac=g.normalized();d=du+x*(dc-du);a=au+x*(ac-au)
            q=softmax(lam*a);v=float(q@d)
            grad=q*(dc-du)+lam*(ac-au)*q*(d-v)
            return -v,-grad
        r=minimize(fun,c,jac=True,bounds=[(0,1)]*g.n,
                   constraints=[{'type':'eq','fun':lambda x:x.sum()-g.resources,
                                 'jac':lambda x:np.ones(g.n)}],
                   method='SLSQP',options={'ftol':1e-11,'maxiter':500})
        if not r.success:
            failures+=1;continue
        try: valid=validate_coverage(g,r.x)
        except ValueError:
            failures+=1;continue
        candidates.append((qr_value_gradient(g,valid,lam)[0],valid.copy()))
    value,c=max(candidates,key=lambda item:item[0])
    return {'coverage':c,'value':value,'failed_starts':failures,'starts':len(starts),
            'global_optimality_claimed':False}

def fit_lambda(records,upper=50):
    """records are (game, coverage, vector of valid target counts)."""
    if not records: raise ValueError('No calibration records')
    rows=[];total=0
    for g,c,counts in records:
        counts=np.asarray(counts,dtype=float)
        if counts.shape!=(g.n,) or not np.isfinite(counts).all() or np.any(counts<0):
            raise ValueError('Invalid counts')
        rows.append((g.utilities(c)[1],counts));total+=counts.sum()
    if total<=0: raise ValueError('No valid choices for fitting')
    def nll(lam):
        return float(sum(count.sum()*logsumexp(lam*a)-count@(lam*a) for a,count in rows))
    r=minimize_scalar(nll,bounds=(0,upper),method='bounded',options={'xatol':1e-10})
    if not r.success: raise RuntimeError(r.message)
    lam=min([0.,float(r.x),float(upper)],key=nll)
    return {'lambda':lam,'negative_log_likelihood':nll(lam),
            'upper_boundary':bool(lam>=upper-1e-5),'valid_choices':float(total)}

def parse_target(text,n=5):
    try:
        def unique_object(pairs):
            out={}
            for key,value in pairs:
                if key in out: raise ValueError('Duplicate JSON key')
                out[key]=value
            return out
        value=json.loads(text,object_pairs_hook=unique_object)
        if not isinstance(value,dict) or set(value)!= {'target_id'}: return None
        target=value['target_id']
        return target if type(target) is int and 0<=target<n else None
    except (ValueError,TypeError): return None

def response_summary(g,c,targets):
    if not len(targets): raise ValueError('No observations')
    d,_=g.utilities(c);valid=[];lower=[];upper=[]
    for t in targets:
        if t is None:
            lower.append(float(d.min()));upper.append(float(d.max()))
        elif type(t) is int and 0<=t<g.n:
            valid.append(float(d[t]));lower.append(float(d[t]));upper.append(float(d[t]))
        else: raise ValueError('Responses must be parsed before scoring')
    return {'valid_only':float(np.mean(valid)) if valid else None,
            'lower':float(np.mean(lower)),'upper':float(np.mean(upper)),
            'invalid_count':len(targets)-len(valid),'calls':len(targets)}

def paired_analysis(fitted,sse_scores,seed=631,draws=10000):
    """One summary per game, identically ordered across policies. No pooling models."""
    if len(fitted)!=len(sse_scores) or len(fitted)<2: raise ValueError('Need paired games')
    lo=np.array([f['lower']-s['upper'] for f,s in zip(fitted,sse_scores)])
    hi=np.array([f['upper']-s['lower'] for f,s in zip(fitted,sse_scores)])
    ix=np.random.default_rng(seed).integers(0,len(lo),(draws,len(lo)))
    return {'games':len(lo),'pessimistic_mean':float(lo.mean()),'optimistic_mean':float(hi.mean()),
            'pessimistic_ci':np.quantile(lo[ix].mean(axis=1),[.025,.975]).tolist(),
            'optimistic_ci':np.quantile(hi[ix].mean(axis=1),[.025,.975]).tolist()}

def interpret(ci,threshold=.05):
    low,high=ci
    if low>high: raise ValueError('Invalid interval')
    if low>threshold: return 'meaningful_improvement'
    if high<0: return 'harmful'
    if low>0 and high<threshold: return 'small_positive'
    if low>0: return 'positive_uncertain_magnitude'
    return 'inconclusive_threshold_excluded' if high<threshold else 'inconclusive'

def generate_games(seed,count,prefix):
    rng=np.random.default_rng(seed);games=[]
    for i in range(count):
        du=-rng.integers(1,11,5);dc=rng.integers(1,11,5)
        au=rng.integers(1,11,5);ac=-rng.integers(1,11,5)
        games.append(Game(f'{prefix}-{i:03d}',du,dc,au,ac))
    return games

def simulate(g,c,targets,rng):
    """Sample exact-size protection after independent attacker choices."""
    S,p=coverage_mixture(g,c); protection=S[rng.choice(len(S),size=len(targets),p=p)]
    targets=np.asarray(targets,dtype=int)
    if np.any(targets<0) or np.any(targets>=g.n): raise ValueError('Invalid target')
    covered=protection[np.arange(len(targets)),targets]
    du,dc,_,_=g.normalized()
    return du[targets]+covered*(dc[targets]-du[targets]),protection
