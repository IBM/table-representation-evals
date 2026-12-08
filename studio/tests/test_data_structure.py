import unittest

from scripts.evaluate_structure import freeze_selection, summarize
from studio_data.store import DATA_ROOT, load_scenario


class StructuralEvaluationTests(unittest.TestCase):
    @unittest.skipUnless((DATA_ROOT/'prepared/grounded-analytics/serving.json').exists(),'Prepare real BIRD data first.')
    def test_selection_is_deterministic_and_keeps_unchanged_witnesses(self):
        payload=load_scenario('grounded-analytics')
        first=freeze_selection(payload)
        self.assertEqual(first,freeze_selection(payload))
        self.assertEqual(len(first),3)
        self.assertTrue(all(len(x['verified_seeds'])==3 for x in first))
        self.assertTrue(all(seed['negative_transformation']['semantic_preservation']=='changed' for x in first for seed in x['verified_seeds']))
        self.assertTrue(any(seed['negative_witness']['before_count']==seed['negative_witness']['after_count'] for x in first for seed in x['verified_seeds']))

    def test_summary_includes_failures_in_attempted_denominator(self):
        rows=[{'condition':'rows','recipe_id':'exact','status':'completed','triplet_margin':1,'triplet_pass':True,'tie':False},
              {'condition':'rows','recipe_id':'exact','status':'failed','table_id':'t','seed':42,'reason':'worker failed'}]
        result=summarize(rows,['exact'])['rows']['exact']
        self.assertEqual((result['attempted'],result['completed'],result['failed']),(2,1,1))
        self.assertEqual(result['strict_triplet_accuracy'],.5)
        self.assertEqual(result['strict_triplet_accuracy_completed'],1)


if __name__=='__main__':unittest.main()
