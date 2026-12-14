"""Regression checks for leakage, ranking contracts, OPE math, artifacts, and APIs."""
import json
import io
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.request import urlopen
from urllib.error import HTTPError
import numpy as np
from lab_common import ROOT,ndcg,recall,write_csv
from DiscoveryLab.data import split
from DiscoveryLab.model import Recommender
from IntentSearch.data import load_esci,tokens
from IntentSearch.model import BM25,SearchIndex
from FeedbackLab.core import check_support,crossfit_rewards,estimate,sample_size


class EvaluationContracts(unittest.TestCase):
    def test_recall_does_not_double_count_duplicates(self):
        self.assertEqual(recall([1,1,2],{1,2,3},3),2/3)

    def test_ndcg_ideal_and_wrong_order(self):
        self.assertEqual(ndcg(['a','b'],{'a':1.,'b':.1},2),1.)
        self.assertLess(ndcg(['b','a'],{'a':1.,'b':.1},2),1.)

    def test_temporal_boundary_is_half_open(self):
        rows=np.array([[1,1,5,9],[1,2,5,10],[1,3,5,19],[1,4,5,20]],dtype=float)
        history,future=split(rows,10,20)
        self.assertEqual(history[:,3].tolist(),[9])
        self.assertEqual(future[:,3].tolist(),[10,19])

    def test_future_catalog_items_are_not_available(self):
        movies={i:{'movieId':i,'title':str(i),'genres':'Drama'} for i in [1,2,3]}
        model=Recommender(movies,np.array([[1,1,5,0],[2,2,5,0]],dtype=float))
        self.assertNotIn(3,model.ids)
        results,_=model.recommend(1,1,'popularity',candidates=1)
        self.assertEqual([r['movieId'] for r in results],[2])

    def test_bm25_model_number_token_is_not_lost(self):
        engine=BM25([tokens('camera x123'),tokens('camera x124'),tokens('headphones')])
        scores=engine.score(tokens('x123'))
        self.assertGreater(scores[0],scores[1]);self.assertEqual(scores[1],0)

    def test_duplicate_locale_product_join_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'products.csv'
            rows=[{'product_id':'A','product_locale':'us','product_title':'one'}]*2
            write_csv(path,rows)
            with self.assertRaisesRegex(ValueError,'Duplicate product'):
                load_esci(path,Path(tmp)/'unused.csv')

    def test_query_groups_are_disjoint(self):
        folder=ROOT/'IntentSearch/data/processed/synthetic'
        if not (folder/'examples.csv').exists():self.skipTest('Run the demo first')
        _,groups,_=load_esci(folder/'products.csv',folder/'examples.csv')
        sets={s:{' '.join(tokens(g['query'])) for g in groups if g['split']==s} for s in ('train','validation','test')}
        self.assertFalse(sets['train']&sets['test']);self.assertFalse(sets['train']&sets['validation'])


class OPEContracts(unittest.TestCase):
    def setUp(self):
        self.log={'context':np.array([0,0,0,0]),'action':np.array([0,1,0,1]),
                  'reward':np.array([1.,0.,1.,0.]),'propensity':np.full(4,.5)}
        self.target=np.array([[.25,.75]]);self.behavior=np.array([[.5,.5]])
        self.q=np.array([[1.,0.]]*4)

    def test_exact_balanced_log_has_known_policy_value(self):
        result=estimate(self.log,self.target,self.q,self.behavior)
        for method in ('ips','snips','dr','dm'):
            self.assertAlmostEqual(result[method]['estimate'],.25)
        self.assertEqual(result['naive']['estimate'],.5)

    def test_target_equal_behavior_ips_equals_logged_mean(self):
        result=estimate(self.log,self.behavior,self.q,self.behavior)
        self.assertEqual(result['ips']['estimate'],.5)
        self.assertEqual(result['diagnostics']['ess'],4.)

    def test_zero_support_is_not_fixed_numerically(self):
        with self.assertRaisesRegex(ValueError,'not identifiable'):
            check_support(np.array([[1.,0.]]),self.target)

    def test_mismatched_logged_propensity_is_rejected(self):
        self.log['propensity'][0]=.25
        with self.assertRaisesRegex(ValueError,'differs'):
            estimate(self.log,self.target,self.q,self.behavior)

    def test_invalid_reward_and_probability(self):
        self.log['reward'][0]=float('nan')
        with self.assertRaises(ValueError):estimate(self.log,self.target,self.q)
        with self.assertRaises(ValueError):check_support(self.behavior,[[.25,.25]])

    def test_crossfit_prediction_does_not_use_own_outcome(self):
        before=crossfit_rewards(self.log,1,2,seed=7)
        self.log['reward'][0]=0.
        after=crossfit_rewards(self.log,1,2,seed=7)
        np.testing.assert_array_equal(before[0],after[0])

    def test_power_increases_as_effect_shrinks(self):
        self.assertGreater(sample_size(.1,.005),sample_size(.1,.01)*3)


@unittest.skipUnless((ROOT/'DiscoveryLab/outputs/demo/model/model.json').exists() and
                     (ROOT/'IntentSearch/outputs/demo/model/index.json').exists(), 'Run demo artifacts first')
class ModelIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rec=Recommender.load(ROOT/'DiscoveryLab/outputs/demo/model')
        cls.search=SearchIndex.load(ROOT/'IntentSearch/outputs/demo/model')

    def test_recommendations_exclude_history_and_explicit_likes(self):
        for method in ('popularity','content','mf','pipeline'):
            result,_=self.rec.recommend(1,10,method,.3,liked=[2,3])
            ids=[r['movieId'] for r in result]
            self.assertFalse(set(ids)&(self.rec.seen[1]|{2,3}))
            self.assertEqual(len(ids),len(set(ids)))

    def test_cold_start_is_finite_and_excludes_selected_items(self):
        result,_=self.rec.recommend(-999,10,liked=[1,7])
        self.assertEqual(len(result),10)
        self.assertTrue(all(np.isfinite(r['score']) for r in result))
        self.assertFalse({1,7}&{r['movieId'] for r in result})

    def test_no_history_pipeline_uses_popularity_without_empty_genre_ties(self):
        pipeline,candidates=self.rec.recommend(-999,10,'pipeline',candidates=40)
        baseline,_=self.rec.recommend(-999,10,'popularity')
        self.assertEqual([r['movieId'] for r in pipeline],[r['movieId'] for r in baseline])
        self.assertEqual(len(candidates),40)

    def test_price_constraint_and_candidate_deduplication(self):
        result=self.search.search('headphones under $100',10,'rerank',40)
        self.assertTrue(all(r['price']<100 for r in result['results']))
        self.assertEqual(len(result['candidate_ids']),len(set(result['candidate_ids'])))
        self.assertTrue({r['product_id'] for r in result['results']}<=set(result['candidate_ids']))

    def test_unknown_price_does_not_satisfy_constraint(self):
        original=self.search.products[0]['price']
        try:
            self.search.products[0]['price']=None
            result=self.search.search('headphones',10,max_price=1000)
            self.assertNotIn(self.search.products[0]['id'],result['candidate_ids'])
            self.assertEqual(result['constraint']['unknown_prices_excluded'],1)
        finally:self.search.products[0]['price']=original

    def test_judged_only_search_does_not_leak_unjudged_items(self):
        allowed={p['id'] for p in self.search.products[:12]}
        result=self.search.search('headphones',10,allowed_ids=allowed)
        self.assertTrue({r['product_id'] for r in result['results']}<=allowed)

    def test_invalid_inference_arguments(self):
        with self.assertRaises(ValueError):self.rec.recommend(1,discovery=float('nan'))
        with self.assertRaises(ValueError):self.search.search('')
        with self.assertRaises(ValueError):self.search.search('x',max_price=float('nan'))
        with self.assertRaises(ValueError):self.search.search('x',budget=1,k=10)

    def test_artifact_reload_preserves_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.rec.save(Path(tmp)/'rec',self.rec.metadata)
            restored=Recommender.load(Path(tmp)/'rec')
            self.assertEqual(self.rec.recommend(1)[0],restored.recommend(1)[0])
            self.search.save(Path(tmp)/'search',self.search.metadata)
            restored_search=SearchIndex.load(Path(tmp)/'search')
            self.assertEqual(self.search.search('wireless headphones'),restored_search.search('wireless headphones'))

    def test_like_insertion_order_does_not_change_profiles(self):
        path=ROOT/'DiscoveryLab/outputs/movielens-small/model'
        model=Recommender.load(path) if (path/'model.json').exists() else self.rec
        user=model.users[0]
        before=model.features(user).copy()
        original=model.likes[user]
        try:
            model.likes[user]=set(reversed(sorted(original)))
            np.testing.assert_array_equal(before,model.features(user))
        finally:model.likes[user]=original

    def test_corrupted_artifact_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            self.rec.save(path,self.rec.metadata)
            with (path/'embeddings.npz').open('ab') as stream:stream.write(b'corrupted')
            with self.assertRaisesRegex(ValueError,'checksum'):
                Recommender.load(path)


@unittest.skipUnless((ROOT/'FeedbackLab/outputs/demo/metrics.json').exists(),'Run demo artifacts first')
class APIIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from server import Application
        cls.app=Application()

    def test_all_application_routes(self):
        self.assertEqual(self.app.route('/api/health')['status'],'ok')
        self.assertEqual(len(self.app.route('/api/reports')),3)
        self.assertEqual(len(self.app.route('/api/recommend?user=1&k=5')['results']),5)
        self.assertEqual(len(self.app.route('/api/search?q=headphones&k=5')['results']),5)
        self.assertGreater(len(self.app.route('/api/catalog')['movies']),0)

    def test_api_rejects_invalid_requests(self):
        for route in ['/api/recommend?k=500','/api/recommend?liked=9999999','/api/search?q=x&budget=0']:
            with self.assertRaises(ValueError):self.app.route(route)
        with self.assertRaises(KeyError):self.app.route('/api/not-found')

    def test_http_response_and_error_status(self):
        from server import make_server
        try:server=make_server(self.app,port=0)
        except PermissionError:self.skipTest('Execution sandbox does not permit listening sockets')
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        base=f'http://127.0.0.1:{server.server_port}'
        try:
            with urlopen(base+'/api/health',timeout=5) as r:
                self.assertEqual(r.status,200);self.assertEqual(json.load(r)['status'],'ok')
            with urlopen(base+'/',timeout=5) as r:self.assertIn(b'DiscoveryLab',r.read())
            with self.assertRaises(HTTPError) as caught:urlopen(base+'/api/recommend?k=-1',timeout=5)
            self.assertEqual(caught.exception.code,400)
            with self.assertRaises(HTTPError) as caught:urlopen(base+'/unknown',timeout=5)
            self.assertEqual(caught.exception.code,404)
        finally:server.shutdown();server.server_close();thread.join(timeout=5)

    def test_http_handler_without_a_listening_socket(self):
        from server import handler_class
        class Connection:
            def __init__(self,path):
                self.input=io.BytesIO(f'GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n'.encode())
                self.output=bytearray()
            def makefile(self,*args):return self.input
            def sendall(self,data):self.output.extend(data)
        for path,status in [('/',200),('/api/health',200),('/api/recommend?k=-1',400),('/missing',404)]:
            connection=Connection(path)
            handler_class(self.app)(connection,('127.0.0.1',12345),object())
            response=bytes(connection.output)
            self.assertIn(f' {status} '.encode(),response.split(b'\r\n')[0])
            self.assertIn(b'Content-Length:',response)
            if path=='/':self.assertIn(b'New direction',response)


if __name__=='__main__':unittest.main()
