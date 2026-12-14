from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from IntentSearch.data import generate_demo
from IntentSearch.pipeline import run
from IntentSearch.model import SearchIndex

HERE=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description='Train and evaluate lexical/dense/hybrid product search.')
    sub=parser.add_subparsers(dest='command',required=True)
    demo=sub.add_parser('demo')
    demo.add_argument('--output',type=Path,default=HERE/'outputs/demo')
    demo.add_argument('--epochs',type=int,default=30);demo.add_argument('--seed',type=int,default=42)
    train=sub.add_parser('run')
    train.add_argument('--products',type=Path,required=True);train.add_argument('--examples',type=Path,required=True)
    train.add_argument('--output',type=Path,required=True);train.add_argument('--locale',default='us')
    train.add_argument('--max-queries',type=int,help='Maximum whole queries per split; corpus restricted to judged union')
    train.add_argument('--epochs',type=int,default=30);train.add_argument('--seed',type=int,default=42)
    train.add_argument('--dimensions',type=int,default=48);train.add_argument('--k',type=int,default=10)
    search=sub.add_parser('search');search.add_argument('query')
    search.add_argument('--model',type=Path,default=HERE/'outputs/demo/model')
    search.add_argument('--method',choices=['bm25','dense','hybrid','rerank'],default='rerank')
    search.add_argument('--k',type=int,default=10);search.add_argument('--budget',type=int,default=40)
    search.add_argument('--max-price',type=float)
    args=parser.parse_args()
    if args.command=='search':
        print(json.dumps(SearchIndex.load(args.model).search(args.query,args.k,args.method,args.budget,args.max_price),indent=2));return
    if args.epochs<1:parser.error('epochs must be positive')
    if args.command=='demo':
        folder=HERE/'data/processed/synthetic';generate_demo(folder,args.seed)
        config={'data_kind':'synthetic_demo','seed':args.seed,'epochs':args.epochs,'k':10,'dimensions':48,'locale':'us'}
        result=run(folder/'products.csv',folder/'examples.csv',args.output,config)
    else:
        if args.k<1 or (args.max_queries is not None and args.max_queries<1):parser.error('k and max-queries must be positive')
        config={key:getattr(args,key) for key in ('seed','epochs','dimensions','k','locale','max_queries')}
        config['data_kind']='user_supplied_esci'
        result=run(args.products,args.examples,args.output,config)
    print(json.dumps({'report':str(args.output/'REPORT.md'),'data_kind':result['data_kind']},indent=2))


if __name__=='__main__':main()
