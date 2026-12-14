from __future__ import annotations
from collections import Counter,defaultdict
from pathlib import Path
import math
import re
import numpy as np
import torch
from torch import nn
from lab_common import file_hash, normalize_rows, read_json, seed_all, stable_top, write_json
from .data import GAINS,tokens


class BM25:
    """Inverted postings with Robertson-style positive IDF and fixed k1/b."""
    def __init__(self,documents,k1=1.5,b=.75):
        self.k1=k1;self.b=b;self.lengths=np.array([len(d) for d in documents])
        self.avg=max(float(self.lengths.mean()),1.);self.postings=defaultdict(list)
        for i,doc in enumerate(documents):
            for term,count in Counter(doc).items():self.postings[term].append((i,count))
    def score(self,query):
        scores=np.zeros(len(self.lengths),dtype=np.float32)
        for term in set(query):
            postings=self.postings.get(term,[])
            if not postings:continue
            ids=np.array([p[0] for p in postings]);tf=np.array([p[1] for p in postings])
            idf=math.log(1+(len(self.lengths)-len(postings)+.5)/(len(postings)+.5))
            scores[ids]+=idf*tf*(self.k1+1)/(tf+self.k1*(1-self.b+self.b*self.lengths[ids]/self.avg))
        return scores


class DualEncoder(nn.Module):
    """Trainable mean-token query/document towers; no pretrained-model claim."""
    def __init__(self,vocabulary,dimensions):
        super().__init__()
        self.query=nn.Embedding(vocabulary,dimensions,padding_idx=0)
        self.document=nn.Embedding(vocabulary,dimensions,padding_idx=0)
        nn.init.normal_(self.query.weight,std=.15)
        self.document.weight.data.copy_(self.query.weight.data)
        self.query.weight.data[0]=0;self.document.weight.data[0]=0
    def encode(self,ids,query=False):
        embedding=self.query if query else self.document
        mask=(ids!=0).unsqueeze(-1)
        summed=(embedding(ids)*mask).sum(1)/mask.sum(1).clamp_min(1)
        return nn.functional.normalize(summed,dim=1)


class SearchIndex:
    def __init__(self,products,seed=42):
        self.products=products;self.ids=np.array([p['id'] for p in products]);self.map={p:i for i,p in enumerate(self.ids)}
        self.doc_tokens=[tokens(p['text']) for p in products];self.bm25=BM25(self.doc_tokens)
        self.seed=seed;self.ranker=None;self.losses=[];self.metadata={}

    def token_matrix(self,texts,max_length=96):
        result=np.zeros((len(texts),max_length),dtype=np.int64)
        for i,text in enumerate(texts):
            ids=[self.vocab.get(t,0) for t in tokens(text)][:max_length]
            result[i,:len(ids)]=ids
        return result

    def train_dense(self,train,dimensions=48,epochs=30):
        seed_all(self.seed);rng=np.random.default_rng(self.seed)
        vocabulary=sorted(set(t for doc in self.doc_tokens for t in doc)|set(t for g in train for t in tokens(g['query'])))
        self.vocab={term:i+1 for i,term in enumerate(vocabulary)}
        encoder=DualEncoder(len(self.vocab)+1,dimensions)
        opt=torch.optim.Adam(encoder.parameters(),lr=.015,weight_decay=1e-5)
        document=torch.as_tensor(self.token_matrix([p['text'] for p in self.products]))
        batches=[]
        for group in train:
            pos=[self.map[p] for p,l in group['labels'].items() if l=='E']
            if not pos:pos=[self.map[p] for p,l in group['labels'].items() if l=='S']
            neg=[self.map[p] for p,l in group['labels'].items() if l in ('C','I')]
            if pos and neg:batches.append((self.token_matrix([group['query']])[0],pos,neg))
        if not batches:raise ValueError('Dense training requires positive and negative judged pairs')
        self.losses=[]
        for _ in range(epochs):
            order=rng.permutation(len(batches));losses=[]
            for start in range(0,len(order),32):
                picked=[batches[j] for j in order[start:start+32]]
                queries=torch.as_tensor(np.array([r[0] for r in picked]))
                choices=np.array([[rng.choice(pos)]+rng.choice(neg,7,replace=True).tolist() for _,pos,neg in picked])
                q=encoder.encode(queries,True)
                d=encoder.encode(document[choices.reshape(-1)]).reshape(len(picked),8,-1)
                logits=(q[:,None,:]*d).sum(-1)/.12
                loss=nn.functional.cross_entropy(logits,torch.zeros(len(picked),dtype=torch.long))
                opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach()))
            self.losses.append(float(np.mean(losses)))
        self.query_embeddings=encoder.query.weight.detach().numpy().copy()
        self.document_embeddings=encoder.document.weight.detach().numpy().copy()
        self.vectors=self.encode([p['text'] for p in self.products],False)
        return self

    def encode(self,texts,query=True):
        matrix=self.token_matrix(texts);weights=self.query_embeddings if query else self.document_embeddings
        mask=(matrix!=0)[...,None]
        vectors=(weights[matrix]*mask).sum(1)/np.maximum(mask.sum(1),1)
        return normalize_rows(vectors)

    def scores(self,query):
        lexical=self.bm25.score(tokens(query));dense=self.vectors@self.encode([query])[0]
        fused=np.zeros(len(self.ids))
        # Rank fusion counts retrieved lists, not documents with zero lexical matches.
        lexical_ids=np.flatnonzero(lexical>0)
        lex=lexical_ids[stable_top(lexical[lexical_ids],self.ids[lexical_ids],200)]
        den=stable_top(dense,self.ids,200)
        fused[lex]+=1/(60+np.arange(1,len(lex)+1));fused[den]+=1/(60+np.arange(1,len(den)+1))
        return lexical,dense,fused

    def features(self,query,lexical,dense,fused):
        query_tokens=set(tokens(query));numbers={t for t in query_tokens if any(c.isdigit() for c in t)}
        overlap=np.array([len(query_tokens&set(doc))/max(len(query_tokens),1) for doc in self.doc_tokens])
        strict=np.array([float(numbers<=set(doc)) if numbers else 1. for doc in self.doc_tokens])
        return np.stack([np.log1p(lexical),dense,fused*60,overlap,strict,
                         overlap*dense,np.ones(len(self.ids))],axis=1)

    def fit_ranker(self,train,epochs=180):
        """Pairwise RankNet weighted by change in ideal-rank discounted gain."""
        differences=[];importance=[]
        for group in train:
            x=self.features(group['query'],*self.scores(group['query']))
            items=list(group['labels']);gains=np.array([GAINS[group['labels'][p]] for p in items])
            order=np.argsort(-gains,kind='stable');discount=np.empty(len(items))
            discount[order]=1/np.log2(np.arange(len(items))+2)
            ideal=float(np.sum(np.sort(gains)[::-1]/np.log2(np.arange(len(items))+2)))
            if ideal==0:continue
            for i in range(len(items)):
                for j in range(len(items)):
                    if gains[i]>gains[j]:
                        differences.append(x[self.map[items[i]]]-x[self.map[items[j]]])
                        importance.append(abs((gains[i]-gains[j])*(discount[i]-discount[j]))/ideal)
        if not differences:raise ValueError('Ranker requires differently graded pairs within training queries')
        seed_all(self.seed)
        x=torch.tensor(np.array(differences),dtype=torch.float32);weight=torch.tensor(importance,dtype=torch.float32)
        parameters=nn.Parameter(torch.zeros(x.shape[1]));opt=torch.optim.Adam([parameters],lr=.025)
        for _ in range(epochs):
            loss=(nn.functional.softplus(-(x@parameters))*weight).sum()/weight.sum()+.001*(parameters**2).sum()
            opt.zero_grad();loss.backward();opt.step()
        self.ranker=parameters.detach().numpy();self.ranker_info={'pairs':len(differences),'loss':float(loss.detach()),
                        'algorithm':'linear pairwise RankNet with ideal-discount gain weights (not LambdaMART)'}

    def search(self,query,k=10,method='rerank',budget=40,max_price=None,allowed_ids=None):
        if not isinstance(query,str) or not query.strip():raise ValueError('Query must be nonempty text')
        if len(query)>1000:raise ValueError('Query is limited to 1000 characters')
        if method not in ('bm25','dense','hybrid','rerank'):raise ValueError('Unknown retrieval method')
        if k<1 or budget<k:raise ValueError('Require budget >= k >= 1')
        if max_price is None:
            match=re.search(r'(?:under|below|less than)\s*\$?\s*(\d+(?:\.\d+)?)',query,re.I)
            if match:max_price=float(match.group(1))
        if max_price is not None and (not np.isfinite(max_price) or max_price<0):raise ValueError('Invalid maximum price')
        lexical,dense,fused=self.scores(query)
        eligible=np.array([allowed_ids is None or p['id'] in allowed_ids for p in self.products])
        missing_prices=0
        if max_price is not None:
            missing_prices=sum(eligible[j] and p['price'] is None for j,p in enumerate(self.products))
            eligible&=np.array([p['price'] is not None and p['price']<max_price for p in self.products])
        indices=np.flatnonzero(eligible)
        base={'bm25':lexical,'dense':dense,'hybrid':fused,'rerank':fused}[method]
        candidates=indices[stable_top(base[indices],self.ids[indices],budget)]
        if method=='rerank':
            if self.ranker is None:raise ValueError('Reranker is not trained')
            scores=self.features(query,lexical,dense,fused)@self.ranker
        else:scores=base
        order=candidates[stable_top(scores[candidates],self.ids[candidates],k)]
        results=[{'product_id':str(self.ids[j]),'title':self.products[j]['title'],
                  'price':self.products[j]['price'],'score':float(scores[j]),
                  'bm25':float(lexical[j]),'dense':float(dense[j])} for j in order]
        return {'query':query,'method':method,'results':results,'candidate_ids':self.ids[candidates].tolist(),
                'constraint':{'price_strictly_below':max_price,'unknown_prices_excluded':int(missing_prices)}}

    def save(self,folder,metadata):
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder/'index.npz',query=self.query_embeddings,document=self.document_embeddings,
                            vectors=self.vectors,ranker=self.ranker)
        write_json(folder/'index.json',{'schema':1,'array_sha256':file_hash(folder/'index.npz'),'products':self.products,'vocab':self.vocab,
                    'metadata':metadata,'losses':self.losses,'ranker_info':self.ranker_info})

    @classmethod
    def load(cls,folder):
        folder=Path(folder);info=read_json(folder/'index.json')
        if info['schema']!=1:raise ValueError('Unsupported search index version')
        if info.get('array_sha256') and file_hash(folder/'index.npz')!=info['array_sha256']:
            raise ValueError('Search artifact checksum mismatch')
        obj=cls(info['products']);obj.vocab=info['vocab'];obj.metadata=info['metadata']
        obj.losses=info['losses'];obj.ranker_info=info['ranker_info']
        with np.load(folder/'index.npz',allow_pickle=False) as a:
            obj.query_embeddings=a['query'];obj.document_embeddings=a['document'];obj.vectors=a['vectors'];obj.ranker=a['ranker']
        if obj.vectors.shape[0]!=len(obj.products):raise ValueError('Index/catalog version mismatch')
        return obj
