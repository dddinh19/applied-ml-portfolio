"""Inference endpoint for the selected real ESCI system. Local artifacts only."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
from http.server import BaseHTTPRequestHandler,HTTPServer
from urllib.parse import parse_qs,urlsplit
import joblib
import numpy as np
from lab_common import stable_top
from IntentSearch.esci_benchmark import Scorer,BASES,predict,DEFAULT

class RealSearch:
    def __init__(self,output:Path,quality:bool=True):
        self.output=Path(output)
        self.data=joblib.load(self.output/'index.joblib')
        self.scorer=Scorer(self.data,self.output)
        saved=joblib.load(self.output/'rankers.joblib')
        self.models=saved['models']
        self.ranker,self.retriever,self.budget=saved['selection']
        self.cross_weight=0.
        self.cross=None
        cross_report=self.output/'cross_metrics.json'
        if quality and cross_report.exists():
            self.cross_weight=json.loads(cross_report.read_text())['chosen_weight']
        if self.cross_weight>0:
            import torch
            from sentence_transformers import CrossEncoder
            self.cross=CrossEncoder(str(self.output/'cross_encoder'),device='mps' if torch.backends.mps.is_available() else 'cpu',max_length=128,trust_remote_code=False)

    def search(self,query:str,k:int=10):
        if not isinstance(query,str) or not query.strip() or len(query)>1000:raise ValueError('Query must contain 1–1000 characters.')
        if not isinstance(k,int) or not 1<=k<=50:raise ValueError('k must be between 1 and 50.')
        t=time.perf_counter();s=self.scorer
        scores=s.scores(query);idx=np.arange(len(s.ids))
        h=s.hybrid(scores,idx,cutoff=200)
        retrieval=h if self.retriever=='hybrid' else scores[BASES.index(self.retriever)]
        pool=stable_top(retrieval,s.ids,max(k,self.budget))
        if self.ranker in self.models:
            z=predict(self.models[self.ranker],self.ranker,s.features(query,scores,pool))
        else:z=h[pool] if self.ranker=='hybrid' else scores[BASES.index(self.ranker)][pool]
        if self.cross is not None:
            from IntentSearch.cross_encoder_benchmark import cross_score,rrf_blend
            z=rrf_blend(z,cross_score(self.cross,s,query,pool),s.ids[pool],self.cross_weight)
        order=stable_top(z,s.ids[pool],k)
        results=[{'product_id':str(s.ids[pool[i]]),'title':self.data['products'][pool[i]]['title'],'brand':self.data['products'][pool[i]]['brand'],'score':float(z[i])} for i in order]
        return dict(query=query,results=results,candidate_count=len(pool),catalog_size=len(s.ids),
                    retrieval=self.retriever,ranker=self.ranker,cross_encoder_weight=self.cross_weight,
                    data_kind='Amazon ESCI Task 1 US judged-union sample',price_filter_supported=False,
                    latency_ms=(time.perf_counter()-t)*1000)

PAGE="""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>IntentSearch – product search</title><style>body{max-width:760px;margin:50px auto;padding:0 20px;font:16px system-ui;color:#182733;background:#f7f9fb}h1{font-size:36px}p{color:#536270}form{display:flex;gap:10px;margin:28px 0}input{flex:1;padding:12px;border:1px solid #aab6c0;border-radius:7px;font:inherit}button{background:#224f78;color:white;border:none;border-radius:7px;padding:12px 20px;font:inherit}li{padding:15px;margin:8px 0;background:white;border:1px solid #dce3e9;border-radius:8px}small{display:block;color:#536270;margin-top:7px}</style>
<h1>IntentSearch</h1><p>Search real product titles from the Amazon ESCI benchmark. This local catalog is a research sample, not an online store.</p>
<form><input aria-label="Search products" value="wireless headphones"><button>Search</button></form><p id=info role=status></p><ol id=results></ol>
<script>const f=document.querySelector('form'),q=f.querySelector('input'),info=document.getElementById('info'),list=document.getElementById('results');f.addEventListener('submit',async e=>{e.preventDefault();info.textContent='Searching…';list.replaceChildren();try{const r=await fetch('/api/search?q='+encodeURIComponent(q.value));const v=await r.json();if(!r.ok)throw Error(v.error);info.textContent=v.catalog_size.toLocaleString()+' products • '+v.retrieval+' retrieval • '+v.ranker+' ranking • '+Math.round(v.latency_ms)+' ms';for(const p of v.results){const li=document.createElement('li');li.textContent=p.title;const sm=document.createElement('small');sm.textContent=(p.brand?p.brand+' · ':'')+p.product_id;li.append(sm);list.append(li)}}catch(e){info.textContent=e.message}});</script>"""

def handler(engine):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            try:
                u=urlsplit(self.path)
                if u.path=='/':payload=PAGE.encode();ctype='text/html; charset=utf-8';status=200
                elif u.path=='/api/search':
                    p=parse_qs(u.query,max_num_fields=5);q=p.get('q',[''])[0];k=int(p.get('k',['10'])[0])
                    payload=json.dumps(engine.search(q,k),allow_nan=False).encode();ctype='application/json';status=200
                elif u.path=='/api/health':
                    payload=b'{"status":"ok"}';ctype='application/json';status=200
                else:payload=b'{"error":"not found"}';ctype='application/json';status=404
            except (ValueError,TypeError) as exc:
                payload=json.dumps({'error':str(exc)}).encode();ctype='application/json';status=400
            self.send_response(status);self.send_header('Content-Type',ctype);self.send_header('Content-Length',str(len(payload)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(payload)
    return Handler

def main():
    p=argparse.ArgumentParser();p.add_argument('query',nargs='?');p.add_argument('--output',type=Path,default=DEFAULT)
    p.add_argument('--k',type=int,default=10);p.add_argument('--serve',action='store_true');p.add_argument('--fast',action='store_true',help='Skip cross-encoder for lower latency.');p.add_argument('--port',type=int,default=8766)
    a=p.parse_args();engine=RealSearch(a.output,quality=not a.fast)
    if a.serve:
        srv=HTTPServer(('127.0.0.1',a.port),handler(engine));print(f'IntentSearch: http://127.0.0.1:{srv.server_port}',flush=True)
        try:srv.serve_forever()
        except KeyboardInterrupt:pass
        finally:srv.server_close()
    elif a.query:print(json.dumps(engine.search(a.query,a.k),indent=2,ensure_ascii=False))
    else:p.error('Specify a query or --serve.')
if __name__=='__main__':main()
