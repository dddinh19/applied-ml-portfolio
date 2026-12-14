from __future__ import annotations
import math
from statistics import NormalDist
import numpy as np


def probability_matrix(values,name):
    p=np.asarray(values,dtype=float)
    if p.ndim!=2 or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1):
        raise ValueError(f'{name} must be finite nonnegative row-normalized probabilities')
    return p


def check_support(behavior,target,context_probability=None):
    behavior=probability_matrix(behavior,'behavior');target=probability_matrix(target,'target')
    if behavior.shape!=target.shape:raise ValueError('Behavior/target shapes differ')
    active=np.ones(len(behavior),dtype=bool) if context_probability is None else np.asarray(context_probability)>0
    unsupported=(target>0)&(behavior==0)&active[:,None]
    if unsupported.any():
        raise ValueError(f'Target policy is not identifiable: {int(unsupported.sum())} context/action pairs have zero logging support')


def environment(seed=42,contexts=12,actions=5):
    rng=np.random.default_rng(seed)
    if contexts<2 or actions<2:raise ValueError('Need at least two contexts and actions')
    reward=rng.uniform(.05,.28,(contexts,actions))
    reward[np.arange(contexts),np.arange(contexts)%actions]=rng.uniform(.65,.85,contexts)
    context_probability=rng.dirichlet(np.ones(contexts)*3)
    logits=reward*5
    target=np.exp(logits-logits.max(1,keepdims=True));target/=target.sum(1,keepdims=True)
    return reward,context_probability,target


def behavior_policy(contexts,actions,epsilon):
    if not 0<=epsilon<=1:raise ValueError('Exploration must be in [0,1]')
    behavior=np.full((contexts,actions),epsilon/actions)
    # A context-insensitive historically popular action creates exposure bias.
    behavior[:,0]+=1-epsilon
    return behavior


def policy_value(reward,context_probability,policy):
    return float(np.sum(context_probability[:,None]*policy*reward))


def sample_log(reward,context_probability,behavior,n,seed):
    if n<4:raise ValueError('Need at least four logged interactions')
    rng=np.random.default_rng(seed)
    x=rng.choice(len(reward),n,p=context_probability)
    action=np.array([rng.choice(reward.shape[1],p=behavior[c]) for c in x])
    r=rng.binomial(1,reward[x,action]).astype(float)
    return {'context':x,'action':action,'reward':r,'propensity':behavior[x,action]}


def crossfit_rewards(log,contexts,actions,seed=42,misspecified=False):
    """Two folds; each row is predicted using outcomes from the other fold only."""
    rng=np.random.default_rng(seed);n=len(log['reward']);order=rng.permutation(n)
    folds=np.zeros(n,dtype=int);folds[order[n//2:]]=1
    predictions=np.zeros((n,actions))
    for fold in (0,1):
        train=folds!=fold;test=folds==fold
        if misspecified:
            # Intentionally omit context to study direct-model misspecification.
            count=np.bincount(log['action'][train],minlength=actions)
            total=np.bincount(log['action'][train],weights=log['reward'][train],minlength=actions)
            predictions[test]=(total+1)/(count+2)
        else:
            count=np.zeros((contexts,actions));total=np.zeros_like(count)
            np.add.at(count,(log['context'][train],log['action'][train]),1)
            np.add.at(total,(log['context'][train],log['action'][train]),log['reward'][train])
            predictions[test]=((total+1)/(count+2))[log['context'][test]]
    return predictions


def estimate(log,target,reward_predictions,behavior=None,clip=None):
    target=probability_matrix(target,'target')
    x=np.asarray(log['context'],dtype=int);a=np.asarray(log['action'],dtype=int)
    reward=np.asarray(log['reward'],dtype=float);p=np.asarray(log['propensity'],dtype=float)
    n=len(reward);q=np.asarray(reward_predictions,dtype=float)
    if n<2 or any(len(v)!=n for v in (x,a,p)):raise ValueError('Log arrays must have equal length >= 2')
    if (x<0).any() or (x>=len(target)).any() or (a<0).any() or (a>=target.shape[1]).any():raise ValueError('Context/action outside policy domain')
    if not np.isfinite(reward).all() or ((reward<0)|(reward>1)).any():raise ValueError('Rewards must be finite and in [0,1]')
    if not np.isfinite(p).all() or ((p<=0)|(p>1)).any():raise ValueError('Logged propensities must be in (0,1]')
    if q.shape!=(n,target.shape[1]) or not np.isfinite(q).all():raise ValueError('Reward predictions must be finite, one row per observation and one column per action')
    if behavior is not None:
        check_support(behavior,target)
        if not np.allclose(p,np.asarray(behavior)[x,a]):raise ValueError('Logged propensity differs from supplied logging policy')
    weights=target[x,a]/p
    if clip is not None:
        if not np.isfinite(clip) or clip<=0:raise ValueError('Clip must be positive and finite')
        weights=np.minimum(weights,clip)
    direct=np.sum(target[x]*q,axis=1)
    samples={'naive':reward,'dm':direct,'ips':weights*reward,
             'dr':direct+weights*(reward-q[np.arange(n),a])}
    result={}
    for method,values in samples.items():
        value=float(values.mean());se=float(values.std(ddof=1)/np.sqrt(n))
        result[method]={'estimate':value,'se':se,'low':value-1.96*se,'high':value+1.96*se}
    if weights.sum()==0:raise ValueError('No logged target-policy mass; SNIPS is undefined')
    value=float(np.sum(weights*reward)/weights.sum())
    influence=weights*(reward-value)/weights.mean()
    se=float(influence.std(ddof=1)/np.sqrt(n))
    result['snips']={'estimate':value,'se':se,'low':value-1.96*se,'high':value+1.96*se}
    result['diagnostics']={'n':n,'ess':float(weights.sum()**2/np.sum(weights**2)),
                           'mean_weight':float(weights.mean()),'max_weight':float(weights.max()),
                           'weight_p99':float(np.quantile(weights,.99)),
                           'min_logged_propensity':float(p.min()),'clip':clip,
                           'support_checked':behavior is not None,
                           'interval_method':'asymptotic normal influence-function intervals; IID interactions'}
    return result


def sample_size(baseline=.1,absolute_mde=.01,alpha=.05,power=.8):
    if not 0<baseline<1 or not 0<baseline+absolute_mde<1 or absolute_mde<=0:
        raise ValueError('Require a valid baseline and positive detectable increase below 1')
    if not 0<alpha<1 or not 0<power<1:raise ValueError('alpha and power must be in (0,1)')
    z=NormalDist().inv_cdf(1-alpha/2)+NormalDist().inv_cdf(power)
    variance=baseline*(1-baseline)+(baseline+absolute_mde)*(1-baseline-absolute_mde)
    return int(math.ceil(z*z*variance/absolute_mde**2))
