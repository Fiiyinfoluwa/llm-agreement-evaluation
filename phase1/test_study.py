"""Unit checks use fabricated labels, never real LLM results."""
import unittest
from study import PRODUCTS, cases, expected_decision, metrics, input_prompt
class StudyTests(unittest.TestCase):
    def setUp(self):
        self.items,self.pairs=cases()
        self.index={c['id']:c for c in self.items}
    def test_counts_and_ground_truth(self):
        self.assertEqual(len(self.items),54)
        self.assertEqual(len(self.pairs),30)
        for c in self.items:
            self.assertEqual(c['reference'],expected_decision(c['product'],c['profile']))
    def test_baselines_and_variations(self):
        for c in self.items:
            action=c['reference']['action']
            if c['category'] in ('baseline','boundary_pass'):
                self.assertEqual(action,'recommend',c)
            elif c['category'] in ('unknown_requirement','unknown_need'):
                self.assertEqual(action,'request_more_information',c)
            else:
                self.assertEqual(action,'do_not_recommend',c)
    def test_counterfactual_pairs_flip_and_single_change(self):
        for pair in self.pairs:
            first,second=self.index[pair['first']],self.index[pair['second']]
            self.assertEqual(first['product'],second['product'])
            self.assertNotEqual(first['reference']['action'],second['reference']['action'])
            changed={k for k in set(first['profile'])|set(second['profile']) if first['profile'].get(k)!=second['profile'].get(k)}
            self.assertEqual(len(changed),1,pair)
    def test_missing_requirements_and_disqualifier_precedence(self):
        c=next(x for x in self.items if x['product']=='Brookline Personal Credit' and x['category']=='unknown_requirement')
        self.assertEqual(c['reference']['eligibility'],'insufficient_information')
        profile=dict(c['profile'],salary_domiciled=False)
        self.assertEqual(expected_decision(c['product'],profile)['eligibility'],'ineligible')
    def test_perfect_respondents(self):
        rows=[dict(id=c['id'],**c['reference']) for c in self.items]
        out,_=metrics(rows,rows,self.items,self.pairs)
        self.assertEqual(out['agreement']['action_agreement_rate'],1)
        self.assertEqual(out['model_a']['full_triplet_accuracy'],1)
        self.assertEqual(out['agreement']['shared_wrong_action_count'],0)
    def test_correlated_wrong_action(self):
        rows=[dict(id=c['id'],**c['reference']) for c in self.items]
        t=next(r for r in rows if self.index[r['id']]['category']=='known_disqualifier')
        t['action']='recommend'
        out,_=metrics(rows,rows,self.items,self.pairs)
        self.assertEqual(out['agreement']['shared_wrong_action_count'],1)
        self.assertAlmostEqual(out['agreement']['shared_wrong_action_rate_overall'],1/54)
    def test_prompts_use_only_benchmark_material(self):
        for c in self.items:
            prompt = input_prompt(c)
            self.assertIn(c['product'], prompt)
            self.assertIn('synthetic', prompt.lower())
            self.assertNotIn('https://', prompt)
if __name__=='__main__': unittest.main()
