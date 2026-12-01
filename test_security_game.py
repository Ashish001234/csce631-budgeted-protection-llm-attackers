import unittest
import numpy as np
from security_game import *

class SecurityGameTests(unittest.TestCase):
    def setUp(self):
        self.g=Game('symmetric',-np.ones(5),np.ones(5),np.ones(5),-np.ones(5))

    def test_symmetric_analytic_sse(self):
        r=sse(self.g)
        np.testing.assert_allclose(r['coverage'],.4,atol=1e-8)
        self.assertAlmostEqual(r['value'],.4)

    def test_two_target_hand_solution(self):
        g=Game('hand',[-2,-1],[0,0],[2,1],[0,0],resources=1)
        r=sse(g)
        np.testing.assert_allclose(r['coverage'],[2/3,1/3],atol=1e-8)
        self.assertAlmostEqual(r['value'],2/3)

    def test_mixture_and_simulator(self):
        g=generate_games(81,1,'dev')[0];c=random_coverage(g,np.random.default_rng(5))
        S,p=coverage_mixture(g,c)
        np.testing.assert_allclose(p@S,c,atol=1e-8)
        self.assertTrue(np.all(S.sum(axis=1)==2))
        rewards,protected=simulate(g,c,[2]*50000,np.random.default_rng(6))
        self.assertTrue(np.all(protected.sum(axis=1)==2))
        self.assertAlmostEqual(rewards.mean(),g.utilities(c)[0][2],delta=.01)

    def test_invalid_coverage_rejected(self):
        for c in [[.5]*5,[-.1,.5,.5,.5,.6],[np.nan]*5]:
            with self.assertRaises(ValueError):self.g.utilities(c)

    def test_qr_zero_and_large_lambda(self):
        c=np.array([1.,1.,0.,0.,0.])
        np.testing.assert_allclose(quantal(self.g,c,0),.2)
        self.assertLess(quantal(self.g,c,50)[:2].sum(),1e-20)

    def test_gradient_on_feasible_directions(self):
        g=generate_games(4,1,'dev')[0];c=uniform(g);_,grad=qr_value_gradient(g,c,4)
        for j in range(1,5):
            direction=np.zeros(5);direction[0]=1;direction[j]=-1;eps=1e-6
            finite=(qr_value_gradient(g,c+eps*direction,4)[0]-qr_value_gradient(g,c-eps*direction,4)[0])/(2*eps)
            self.assertAlmostEqual(finite,float(grad@direction),places=7)

    def test_parameter_recovery_exact_probabilities(self):
        records=[]
        for g in generate_games(123,8,'dev'):
            c=uniform(g);records.append((g,c,quantal(g,c,3.25)*10000))
        self.assertAlmostEqual(fit_lambda(records)['lambda'],3.25,places=5)

    def test_fit_rejects_no_valid_data(self):
        with self.assertRaises(ValueError):fit_lambda([(self.g,uniform(self.g),np.zeros(5))])

    def test_fit_boundary_detection(self):
        g=generate_games(3,1,'dev')[0];c=uniform(g)
        counts=np.zeros(5);counts[np.argmax(g.utilities(c)[1])]=1000
        self.assertTrue(fit_lambda([(g,c,counts)])['upper_boundary'])

    def test_baselines_feasible_and_qr_not_worse_than_sse(self):
        for g in generate_games(22,5,'dev'):
            for c in [uniform(g),loss_weighted(g),sse(g)['coverage']]:
                validate_coverage(g,c)
            r=fitted_defense(g,4,random_starts=3)
            validate_coverage(g,r['coverage'])
            self.assertGreaterEqual(r['value']+1e-9,qr_value_gradient(g,sse(g)['coverage'],4)[0])

    def test_lambda_zero_defense_matches_linear_oracle(self):
        g=generate_games(32,1,'dev')[0];du,dc,_,_=g.normalized()
        optimum=(du.sum()+np.sort(dc-du)[-2:].sum())/5
        self.assertAlmostEqual(fitted_defense(g,0,random_starts=2)['value'],optimum,places=7)

    def test_tie_rules_are_distinct(self):
        g=Game('tie',[-1,-2],[3,2],[1,1],[-1,-1],resources=1)
        self.assertEqual(best_response(g,[.5,.5],'strong'),0)
        self.assertEqual(best_response(g,[.5,.5],'adverse'),1)

    def test_strict_parser(self):
        self.assertEqual(parse_target('{"target_id": 2}'),2)
        for text in ['2','{"target_id":true}','{"target_id":2.0}',
                     '{"target_id":5}','{"target_id":2,"why":"x"}',
                     '```json\n{"target_id":2}\n```','not json','{"target_id":1,"target_id":2}']:
            self.assertIsNone(parse_target(text))

    def test_invalid_response_bounds(self):
        c=np.array([1.,1.,0.,0.,0.]);r=response_summary(self.g,c,[0,None,2])
        self.assertAlmostEqual(r['lower'],1/3);self.assertAlmostEqual(r['upper'],2/3)
        self.assertEqual(r['invalid_count'],1);self.assertAlmostEqual(r['valid_only'],.5)

    def test_bootstrap_and_null_harm_rules(self):
        scores=[{'lower':.4,'upper':.4} for _ in range(20)]
        gains=[{'lower':.5,'upper':.5} for _ in range(20)]
        r=paired_analysis(gains,scores,draws=100)
        np.testing.assert_allclose(r['pessimistic_ci'],[.1,.1])
        self.assertEqual(interpret([.06,.09]),'meaningful_improvement')
        self.assertEqual(interpret([-.09,-.01]),'harmful')
        self.assertEqual(interpret([.01,.04]),'small_positive')
        self.assertEqual(interpret([-.01,.08]),'inconclusive')
        self.assertEqual(interpret([-.01,.04]),'inconclusive_threshold_excluded')

    def test_general_sum_sse_against_independent_grid(self):
        # Two-target marginal grid checks an independent parameterization of the LP.
        g=Game('grid',[-8,-2],[3,7],[6,4],[-3,-8],resources=1)
        grid=[]
        for x in np.linspace(0,1,10001):
            c=np.array([x,1-x]);target=best_response(g,c)
            grid.append(g.utilities(c)[0][target])
        optimum=sse(g)['value']
        self.assertGreaterEqual(optimum+1e-8,max(grid))
        self.assertLess(optimum-max(grid),.001)

if __name__=='__main__':unittest.main(verbosity=2)
