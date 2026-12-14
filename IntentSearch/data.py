from __future__ import annotations
import hashlib
import re
import numpy as np
from lab_common import load_table, write_csv, write_json

GAINS={'E':1.,'S':.1,'C':.01,'I':0.}


def tokens(text):
    return re.findall(r'[a-z0-9]+',str(text).lower())


def load_esci(products_path,examples_path,locale='us',max_queries=None):
    products=[];seen=set()
    for row in load_table(products_path):
        if row.get('product_locale')!=locale: continue
        key=str(row['product_id'])
        if key in seen: raise ValueError(f'Duplicate product/locale key: {locale}:{key}')
        seen.add(key)
        text=' '.join(str(row.get(field) or '') for field in
                      ('product_title','product_description','product_bullet_point','product_brand','product_color'))
        text=re.sub('<[^>]+>',' ',text)
        price=row.get('price')
        price=float(price) if price not in (None,'') else None
        if price is not None and (not np.isfinite(price) or price<0):
            raise ValueError(f'Invalid product price: {key}')
        products.append({'id':key,'title':str(row.get('product_title') or ''),'text':text,
                         'locale':locale,'price':price})
    if not products: raise ValueError('No products for the selected locale')
    groups={};duplicates=0
    for row in load_table(examples_path):
        if row.get('product_locale')!=locale: continue
        qid=str(row['query_id']);pid=str(row['product_id']);query=str(row['query'])
        split=str(row['split']).lower();label=str(row['esci_label']).upper()
        if split not in ('train','validation','test'): raise ValueError(f'Unknown split: {split}')
        if label not in GAINS: raise ValueError(f'Unknown ESCI label: {label}')
        if pid not in seen: raise ValueError(f'Unmatched example product: {pid}')
        if not tokens(query): raise ValueError('Empty search query')
        group=groups.setdefault(qid,{'id':qid,'query':query,'split':split,'labels':{}})
        if group['query']!=query or group['split']!=split: raise ValueError('Query ID spans conflicting text or splits')
        if pid in group['labels']:
            if group['labels'][pid]!=label: raise ValueError('Conflicting duplicate relevance judgment')
            duplicates+=1
        group['labels'][pid]=label
    # Keep test fixed; remove normalized-query overlap from training/validation.
    norm=lambda g:' '.join(tokens(g['query']))
    test_text={norm(g) for g in groups.values() if g['split']=='test'}
    removed=[qid for qid,g in groups.items() if g['split']!='test' and norm(g) in test_text]
    for qid in removed: del groups[qid]
    explicit_val={norm(g) for g in groups.values() if g['split']=='validation'}
    removed_val=[qid for qid,g in groups.items() if g['split']=='train' and norm(g) in explicit_val]
    for qid in removed_val: del groups[qid]
    if not explicit_val:
        for group in groups.values():
            if group['split']=='train' and int(hashlib.sha256(norm(group).encode()).hexdigest()[:8],16)%5==0:
                group['split']='validation'
    selected=[]
    for split in ('train','validation','test'):
        group_list=sorted((g for g in groups.values() if g['split']==split),
                          key=lambda g:hashlib.sha256(norm(g).encode()).hexdigest())
        if max_queries is not None: group_list=group_list[:max_queries]
        if not group_list: raise ValueError(f'No queries in {split}; provide more query groups')
        selected.extend(group_list)
    if max_queries is not None:
        keep={pid for g in selected for pid in g['labels']}
        products=[p for p in products if p['id'] in keep]
    audit={'products':len(products),'queries':{s:sum(g['split']==s for g in selected) for s in ('train','validation','test')},
           'duplicate_identical_judgments':duplicates,'removed_train_test_query_overlap':len(removed),
           'removed_train_validation_overlap':len(removed_val),'locale':locale,
           'corpus_scope':'judged_union_subset' if max_queries else 'supplied_locale_catalog'}
    return sorted(products,key=lambda p:p['id']),selected,audit


def generate_demo(folder,seed=42):
    rng=np.random.default_rng(seed)
    families=[('headphones','wireless bluetooth headset','quiet noise cancelling music audio'),
              ('keyboard','mechanical typing board','office ergonomic computer keys'),
              ('shoes','running sneakers footwear','athletic jogging comfortable sport'),
              ('backpack','travel rucksack bag','waterproof hiking carry luggage'),
              ('bottle','insulated flask tumbler','cold water stainless steel drink'),
              ('lamp','desk light lighting','reading bright adjustable study'),
              ('camera','digital photo camera','photography portrait lens image'),
              ('speaker','portable audio loudspeaker','bluetooth music bass wireless'),
              ('mouse','computer pointer mouse','gaming wireless ergonomic desk'),
              ('charger','usb charging adapter','power battery fast phone'),
              ('jacket','outdoor coat windbreaker','rain waterproof warm hiking'),
              ('chair','office seat chair','ergonomic adjustable back support')]
    products=[]
    for cat,(noun,synonyms,features) in enumerate(families):
        for variant in range(8):
            products.append({'product_id':f'P{cat:02d}{variant:02d}','product_locale':'us',
                             'product_title':f'{["Aero","Nova","Terra","Core"][variant%4]} {noun} X{cat}{variant}',
                             'product_description':f'{synonyms} {features} '+('premium durable' if variant%2 else 'lightweight compact'),
                             'price':40+variant*20+cat*3})
    examples=[]
    modifiers=['best','compact','premium','durable','comfortable','new','portable','everyday',
               'reliable','lightweight','small','large','adjustable','modern','travel','home',
               'daily','quality','versatile','practical','affordable','useful','simple','professional']
    for cat,(noun,synonyms,features) in enumerate(families):
        for j,modifier in enumerate(modifiers):
            query=f'{modifier} {noun if j%3==0 else synonyms.split()[j%len(synonyms.split())]} {features.split()[j%len(features.split())]}'
            if j==23: query=f'{noun} X{cat}3'
            split='train' if j<16 else ('validation' if j<20 else 'test')
            relevant=[p for p in products if int(p['product_id'][1:3])==cat]
            other=[p for p in products if p not in relevant]
            judged=relevant+[other[i] for i in rng.choice(len(other),16,replace=False)]
            for p in judged:
                same=int(p['product_id'][1:3])==cat
                variant=int(p['product_id'][3:])
                label=('E' if variant%2==j%2 else 'S') if same else 'I'
                if not same and int(p['product_id'][1:3])==(cat+1)%len(families): label='C'
                if j==23 and same: label='E' if variant==3 else 'S'
                examples.append({'query_id':f'Q{cat:02d}{j:02d}','query':query,'product_id':p['product_id'],
                                 'product_locale':'us','esci_label':label,'split':split})
    write_csv(folder/'products.csv',products);write_csv(folder/'examples.csv',examples)
    write_json(folder/'provenance.json',{'data_kind':'synthetic_demo','seed':seed,
               'note':'Constructed product families and incomplete judgments; not Amazon ESCI results.'})
