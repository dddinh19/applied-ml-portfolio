from pathlib import Path
import argparse
import json
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from FeedbackLab.pipeline import run
from FeedbackLab.core import crossfit_rewards,estimate,sample_size
from lab_common import load_table,read_json,write_json

HERE=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description='Simulate and evaluate contextual-bandit policies.')
    sub=parser.add_subparsers(dest='command',required=True)
    demo=sub.add_parser('demo');demo.add_argument('--output',type=Path,default=HERE/'outputs/demo')
    demo.add_argument('--n',type=int,default=5000);demo.add_argument('--repeats',type=int,default=50);demo.add_argument('--seed',type=int,default=42)
    score=sub.add_parser('estimate',help='Evaluate CSV logs with full context/action policy matrices')
    score.add_argument('--logs',type=Path,required=True);score.add_argument('--environment',type=Path,required=True)
    score.add_argument('--output',type=Path,required=True);score.add_argument('--seed',type=int,default=42)
    power=sub.add_parser('power');power.add_argument('--baseline',type=float,default=.1)
    power.add_argument('--mde',type=float,default=.01);power.add_argument('--alpha',type=float,default=.05)
    power.add_argument('--power',type=float,default=.8)
    args=parser.parse_args()
    if args.command=='power':
        print(json.dumps({'users_per_arm':sample_size(args.baseline,args.mde,args.alpha,args.power)}));return
    if args.command=='estimate':
        rows=load_table(args.logs);env=read_json(args.environment)
        if len(set(row['round_id'] for row in rows))!=len(rows):raise ValueError('Duplicate round IDs')
        log={'context':np.array([int(r['context_id']) for r in rows]),'action':np.array([int(r['action']) for r in rows]),
             'reward':np.array([float(r['reward']) for r in rows]),'propensity':np.array([float(r['propensity']) for r in rows])}
        target=np.array(env['target_policy']);behavior=np.array(env['behavior_policy'])
        if not rows or (log['context']<0).any() or (log['context']>=len(target)).any() or (log['action']<0).any() or (log['action']>=target.shape[1]).any():
            raise ValueError('Log context/action IDs must index the supplied policy matrices')
        q=crossfit_rewards(log,*target.shape,args.seed)
        result=estimate(log,target,q,behavior);write_json(args.output,result)
        print(json.dumps(result,indent=2));return
    result=run(args.output,args.n,args.repeats,args.seed)
    print(json.dumps({'report':str(args.output/'REPORT.md'),'known_target_value':result['known_target_value']},indent=2))


if __name__=='__main__':main()
