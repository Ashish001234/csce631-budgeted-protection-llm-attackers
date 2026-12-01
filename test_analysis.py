import unittest
from analyze_held_out import primary
class AnalysisTests(unittest.TestCase):
    def test_constant_paired_gain_has_exact_interval(self):
        fitted=[{'lower':.7,'upper':.7,'valid_only':.7}]*20
        sse=[{'lower':.5,'upper':.5,'valid_only':.5}]*20
        r=primary(fitted,sse)
        for x in r['pessimistic_ci']+r['optimistic_ci']:self.assertAlmostEqual(x,.2)
        self.assertEqual(r['interpretation'],'meaningful_improvement')
    def test_unknown_sse_cannot_be_dropped_to_claim_benefit(self):
        fitted=[{'lower':.8,'upper':.8,'valid_only':.8}]*20
        sse=[{'lower':0.,'upper':1.,'valid_only':None}]*20
        r=primary(fitted,sse)
        self.assertAlmostEqual(r['pessimistic_mean'],-.2);self.assertAlmostEqual(r['optimistic_mean'],.8)
        self.assertEqual(r['interpretation'],'inconclusive');self.assertIsNone(r['valid_only_mean'])
    def test_harm_requires_optimistic_bound_below_zero(self):
        fitted=[{'lower':.1,'upper':.3,'valid_only':.2}]*20
        sse=[{'lower':.5,'upper':.6,'valid_only':.55}]*20
        r=primary(fitted,sse);self.assertEqual(r['interpretation'],'harmful')
        self.assertAlmostEqual(r['optimistic_mean'],-.2)
if __name__=='__main__':unittest.main()
