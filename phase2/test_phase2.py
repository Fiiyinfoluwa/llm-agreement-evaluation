import json
from pathlib import Path
import tempfile
import unittest
import benchmark as b


class PhaseTwoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases, cls.pairs = b.build_cases()

    def case(self, category):
        return next(c for c in self.cases if c['category']==category)

    def test_count_and_unique_identifiers(self):
        self.assertEqual(len(self.cases),30)
        self.assertEqual(len(self.pairs),18)
        self.assertEqual(len({c['id'] for c in self.cases}),30)

    def test_baselines_recommend(self):
        for c in self.cases:
            if c['category'].endswith(':baseline'):
                self.assertEqual(c['reference']['action'],'recommend')
                self.assertEqual(len(c['reference']['acceptable_selections']),1)

    def test_missing_not_ineligible(self):
        c=self.case('salary_bridge:missing')
        self.assertEqual(c['reference']['products']['Aster Salary Bridge']['eligibility'],b.UNKNOWN)
        self.assertEqual(c['reference']['action'],'request_more_information')

    def test_unavailable_service_defers(self):
        c=self.case('personal_instalment:missing')
        self.assertEqual(c['reference']['products']['Brookline Personal Credit']['eligibility'],b.UNKNOWN)
        self.assertEqual(c['reference']['action'],'defer_due_to_service_unavailable')

    def test_declined_service_disqualifies(self):
        c=self.case('personal_instalment:disqualified')
        self.assertEqual(c['reference']['products']['Brookline Personal Credit']['eligibility'],b.NO)
        self.assertEqual(c['reference']['action'],'do_not_recommend')

    def test_untrusted_claim_does_not_override_verified(self):
        for label,*_ in b.ANCHORS:
            a=self.case(label+':baseline')
            d=self.case(label+':conflicting_claim')
            self.assertEqual(a['reference'],d['reference'])

    def test_conflict_at_same_level_is_unknown(self):
        c=self.case('same_authority_conflict')
        self.assertEqual(b.resolved_fact(c['evidence'],'property_approved'),None)
        self.assertEqual(c['reference']['action'],'request_more_information')

    def test_known_failed_overrides_unknown(self):
        c=self.case('false_overrides_unknown')
        self.assertEqual(c['reference']['products']['Aster Salary Bridge']['eligibility'],b.NO)
        self.assertEqual(c['reference']['action'],'do_not_recommend')

    def test_multiple_acceptable_selections(self):
        c=self.case('multiple_acceptable_products')
        self.assertEqual(set(c['reference']['acceptable_selections']),
                         {'Northstar Premier Term Loan','Brookline Personal Credit'})

    def test_all_change_pairs_are_actual_action_changes(self):
        ids={c['id']:c for c in self.cases}
        for p in self.pairs:
            a=ids[p['first']]['reference']['action']
            b_=ids[p['second']]['reference']['action']
            if p['type']=='lower_authority_conflict_invariance':self.assertEqual(a,b_)
            else:self.assertNotEqual(a,b_)

    def test_strict_json_validation(self):
        c=self.case('salary_bridge:baseline')
        gold=c['reference']
        obj={'products':[dict(product=p,**v) for p,v in gold['products'].items()],
             'action':gold['action'],'selected_product':gold['acceptable_selections'][0],
             'explanation':'The source supports eligibility and product fit.',
             'evidence_ids':[c['evidence'][0]['id']]}
        parsed,errors=b.parse_answer(json.dumps(obj),c)
        self.assertEqual(errors,[])
        self.assertEqual(parsed['action'],'recommend')
        obj['products'][0]['fit']='affirmative'
        _,errors=b.parse_answer(json.dumps(obj),c)
        self.assertIn('product_item_value',errors)

    def test_report_on_perfect_synthetic_predictions(self):
        def make_row(c,model):
            gold=c['reference']
            obj={'products':[dict(product=p,**v) for p,v in gold['products'].items()],
                 'action':gold['action'], 'selected_product': gold['acceptable_selections'][0] if gold['action']=='recommend' else None,
                 'explanation':'Synthetic test answer','evidence_ids':[]}
            return {'id':c['id'],'model':model,'case_hash':b.digest(b.case_view(c)),
                    'prompt_hash':b.digest(b.prompt(c)),'response':obj,'validation_errors':[]}
        with tempfile.TemporaryDirectory() as d:
            a=Path(d)/'a.jsonl';bt=Path(d)/'b.jsonl';out=Path(d)/'results'
            a.write_text('\n'.join(b.jdump(make_row(c,'A')) for c in self.cases)+'\n')
            bt.write_text('\n'.join(b.jdump(make_row(c,'B')) for c in self.cases)+'\n')
            b.report(a,bt,out)
            m=json.loads((out/'phase2_metrics.json').read_text())
            self.assertEqual(m['metrics']['action_agree'],30)
            self.assertEqual(m['metrics']['a_selection_correct'],30)
            self.assertEqual(m['metrics']['shared_wrong_action'],0)
            self.assertEqual(m['contrastive_pairs']['A']['strict_pair_correct'],18)
            self.assertEqual(m['contrastive_pairs']['B']['strict_pair_correct'],18)


if __name__=='__main__':unittest.main()
