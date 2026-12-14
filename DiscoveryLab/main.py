from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from DiscoveryLab.data import generate_demo
from DiscoveryLab.pipeline import run
from DiscoveryLab.model import Recommender

HERE=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description='Train, evaluate, and use movie recommendation models.')
    sub=parser.add_subparsers(dest='command',required=True)
    demo=sub.add_parser('demo',help='Run a complete, explicitly synthetic temporal experiment')
    demo.add_argument('--output',type=Path,default=HERE/'outputs/demo')
    demo.add_argument('--epochs',type=int,default=24);demo.add_argument('--seed',type=int,default=42)
    train=sub.add_parser('run',help='Run on MovieLens ratings.csv and movies.csv')
    train.add_argument('--ratings',type=Path,required=True);train.add_argument('--movies',type=Path,required=True)
    train.add_argument('--train-end',type=int,required=True);train.add_argument('--validation-end',type=int,required=True)
    train.add_argument('--test-end',type=int,required=True);train.add_argument('--output',type=Path,required=True)
    train.add_argument('--epochs',type=int,default=24);train.add_argument('--seed',type=int,default=42)
    train.add_argument('--dimensions',type=int,default=24);train.add_argument('--k',type=int,default=10)
    train.add_argument('--candidates',type=int,default=80)
    train.add_argument('--max-users',type=int,help='Deterministic whole-user subset; all timestamps for selected users are retained')
    infer=sub.add_parser('recommend');infer.add_argument('--model',type=Path,default=HERE/'outputs/demo/model')
    infer.add_argument('--user',type=int,default=1);infer.add_argument('--k',type=int,default=10)
    infer.add_argument('--discovery',type=float,default=0.)
    infer.add_argument('--method', choices=['pipeline','popularity','decayed_popularity','content','mf'],
                       default='pipeline')
    infer.add_argument('--liked',type=int,nargs='*',default=[])
    infer.add_argument('--film-language', help='Only recommend titles with this listed film language')
    args=parser.parse_args()
    if args.command=='recommend':
        model=Recommender.load(args.model)
        print(json.dumps(model.recommend(args.user,args.k,method=args.method,discovery=args.discovery,liked=args.liked,
                         candidates=max(args.k,model.metadata.get('candidates',100)),
                         film_language=args.film_language)[0],indent=2));return
    if args.epochs<1: parser.error('epochs must be positive')
    if args.command=='demo':
        data=HERE/'data/processed/synthetic';config=generate_demo(data,args.seed)
        config.update({'epochs':args.epochs,'dimensions':24,'k':10,'candidates':80})
        report=run(data/'ratings.csv',data/'movies.csv',args.output,config)
    else:
        config={k:getattr(args,k) for k in ('train_end','validation_end','test_end','epochs','seed','dimensions','k','candidates','max_users')}
        if config['k']<1 or config['candidates']<config['k']: parser.error('Require candidates >= k >= 1')
        config['data_kind']='user_supplied_movielens'
        report=run(args.ratings,args.movies,args.output,config)
    print(json.dumps({'report':str(args.output/'REPORT.md'),'data_kind':report['data_kind']},indent=2))


if __name__=='__main__': main()
