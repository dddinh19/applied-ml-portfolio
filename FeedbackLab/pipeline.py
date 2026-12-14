from __future__ import annotations
import numpy as np
from lab_common import manifest,render_table,write_csv,write_json
from .core import behavior_policy,check_support,crossfit_rewards,environment,estimate,policy_value,sample_log,sample_size


def run(output,n=5000,repeats=50,seed=42):
    if n<20 or repeats<2:raise ValueError('Use at least 20 observations and 2 independent runs')
    output.mkdir(parents=True,exist_ok=True)
    reward,context_probability,target=environment(seed)
    truth=policy_value(reward,context_probability,target)
    values=[];diagnostics=[];example=None;example_log=None
    for epsilon in (.5,.1,.02):
        behavior=behavior_policy(*reward.shape,epsilon)
        check_support(behavior,target,context_probability)
        print(f'FeedbackLab: exploration={epsilon}, {repeats} independent simulations',flush=True)
        for repeat in range(repeats):
            log=sample_log(reward,context_probability,behavior,n,seed+1000+repeat)
            q=crossfit_rewards(log,*reward.shape,seed+repeat)
            result=estimate(log,target,q,behavior)
            bad_q=crossfit_rewards(log,*reward.shape,seed+repeat,misspecified=True)
            misspecified=estimate(log,target,bad_q,behavior)
            clipped=estimate(log,target,q,behavior,clip=10.)
            for method in ('naive','dm','ips','snips','dr'):
                value=result[method]
                values.append({'exploration':epsilon,'run':repeat,'method':method,'truth':truth,
                               **value,'error':value['estimate']-truth,
                               'covered':int(value['low']<=truth<=value['high'])})
            for method,value in [('dr_misspecified',misspecified['dr']),('dm_misspecified',misspecified['dm']),
                                 ('ips_clipped_10',clipped['ips']),('dr_clipped_10',clipped['dr'])]:
                values.append({'exploration':epsilon,'run':repeat,'method':method,'truth':truth,
                               **value,'error':value['estimate']-truth,
                               'covered':int(value['low']<=truth<=value['high'])})
            diagnostics.append({'exploration':epsilon,'run':repeat,**result['diagnostics']})
            if epsilon==.1 and repeat==0:example=result;example_log=log
    summary=[]
    for epsilon in (.5,.1,.02):
        for method in sorted(set(v['method'] for v in values)):
            rows=[v for v in values if v['exploration']==epsilon and v['method']==method]
            summary.append({'exploration':epsilon,'method':method,'truth':truth,
                            'mean_estimate':float(np.mean([r['estimate'] for r in rows])),
                            'bias':float(np.mean([r['error'] for r in rows])),
                            'rmse':float(np.sqrt(np.mean([r['error']**2 for r in rows]))),
                            'coverage95':float(np.mean([r['covered'] for r in rows]))})
    try:
        check_support(behavior_policy(*reward.shape,0),target,context_probability)
    except ValueError as error:unsupported=str(error)
    else:raise RuntimeError('Zero-overlap experiment should have been rejected')
    logs=[{'round_id':i,'context_id':int(example_log['context'][i]),'action':int(example_log['action'][i]),
           'reward':float(example_log['reward'][i]),'propensity':float(example_log['propensity'][i])} for i in range(n)]
    write_csv(output/'example_logs.csv',logs)
    write_json(output/'environment.json',{'expected_rewards':reward.tolist(),'context_probabilities':context_probability.tolist(),
               'target_policy':target.tolist(),'behavior_policy':behavior_policy(*reward.shape,.1).tolist(),
               'data_kind':'controlled_simulation','seed':seed})
    write_csv(output/'repeated_runs.csv',values);write_csv(output/'weight_diagnostics.csv',diagnostics)
    config={'n':n,'repeats':repeats,'seed':seed,'exploration':[.5,.1,.02]}
    metrics={'data_kind':'controlled_simulation','config':config,'known_target_value':truth,
             'summary':summary,'example':example,'unsupported_case':unsupported,
             'diagnostics_by_exploration':{str(e):{'mean_ess':float(np.mean([d['ess'] for d in diagnostics if d['exploration']==e])),
                                                'mean_max_weight':float(np.mean([d['max_weight'] for d in diagnostics if d['exploration']==e]))}
                                           for e in (.5,.1,.02)}}
    write_json(output/'metrics.json',metrics)
    write_json(output/'manifest.json',manifest('FeedbackLab',[output/'environment.json'],config,'controlled_simulation'))
    table=render_table(summary,['exploration','method','mean_estimate','bias','rmse','coverage95'])
    (output/'REPORT.md').write_text(f'''# FeedbackLab — off-policy evaluation report

**Controlled simulation**, {n} IID interactions per log, {repeats} independent runs per exploration setting.
The exact target-policy value is **{truth:.6f}**, computed from the complete known reward/context distribution.

{table}

## Reliability

IPS, SNIPS, and DR use the same logs and target policy. The reward model is fitted with two-fold cross-fitting; each row is predicted using other rows only.
The misspecified model deliberately omits context. Clipping is reported as a separate biased estimator, not as an unbiased repair.
Coverage measures the fraction of nominal 95% normal intervals containing known truth across repeated simulations. Small exploration can invalidate the normal approximation; observed coverage is diagnostic evidence, not a guarantee.
DM intervals ignore reward-model estimation uncertainty and are included only as a diagnostic baseline. SNIPS uses a ratio influence function.
Rows are independent in this simulation. Real repeated-user logs would require user-clustered uncertainty and appropriate policy/logging assumptions.

## Unsupported target policy

The zero-exploration case was rejected: **{unsupported}**.
Replacing a zero propensity by a tiny number would not identify the missing outcomes.

## Reproduce and inspect

`environment.json` contains the reward table, context distribution, and full policies. `example_logs.csv` contains a reproducible sample.
`repeated_runs.csv` and `weight_diagnostics.csv` preserve per-run errors, interval coverage, effective sample size, and weight extremes.
`AB_PROPOSAL.md` is a design proposal; no production A/B test or business lift has been measured.
''')
    per_arm=sample_size()
    (output/'AB_PROPOSAL.md').write_text(f'''# A/B experiment proposal — recommendation policy

## Decision

Test whether the new policy increases the fraction of users making a meaningful engagement within seven days, while preserving reliability and user experience.
This is a proposed design, not a claim of a completed experiment. The values below are explicit planning assumptions requiring real baseline data.

## Population and randomization

Eligible signed-in users with at least one recommendation visit; exclude internal/test accounts before randomization. Assign each user 50/50 by a stable salted hash before first exposure; keep the assignment fixed across devices and sessions. Analyze intention-to-treat at user level. Log assignment, exposure, policy/model version, and outcome timestamps.

## Metrics and guardrails

Primary: binary seven-day meaningful-engagement outcome per assigned user. Define the qualifying event before launch.
Guardrails: recommendation API p95 latency (no more than 20 ms increase), error rate (no more than 0.1 percentage-point increase), and negative-feedback rate (no more than 0.2 percentage-point increase). These are proposed thresholds, not established business tolerances.
Coverage and diversity are secondary diagnostic metrics; they cannot override a failed primary decision rule.

## Size and duration

Assumed control rate: 10%; minimum detectable absolute increase: 1 percentage point; two-sided alpha=0.05; power=0.80.
An approximate independent-proportions normal calculation requires **{per_arm:,} users per arm**. Recalculate from verified baseline variance and actual eligibility before launch.
At 1,000 newly eligible users per day in total, recruitment alone takes approximately {2*per_arm/1000:.1f} days. Add seven days for outcome maturation and run over complete weekly cycles. Repeated observations do not count as extra independent users.

## Precommitted analysis and decision

Use a fixed horizon; do not stop early based on repeatedly viewed p-values. Check sample-ratio mismatch, exposure logging, and missing outcomes before interpretation. Estimate the user-level absolute treatment effect with a 95% interval. Ship only if its lower bound exceeds zero, the observed improvement meets the agreed practical threshold, and every prespecified guardrail passes its agreed non-inferiority rule with multiplicity handled in advance. Otherwise retain control or redesign.
Account for delayed outcomes, cross-device contamination, concurrent experiments, user churn, and treatment affecting logging. Record any exclusions before unblinding. Synthetic OPE results do not replace this experiment.
''')
    return metrics
