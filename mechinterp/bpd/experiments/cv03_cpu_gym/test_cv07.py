import unittest
import cv07 as g
import torch
from test_cv06 import AttentionFixture, fixture_rows

class CV07Tests(unittest.TestCase):
    def test_gate(self):
        def item(v,whole=False): return {'blank_accuracy':v,'whole_exact':whole}
        rows=[{'root':str(i),'clean_input':item(1,True),'zero':item(.8),'oracle':item(.9),'random_sham':item(.8),'reverse':item(.7)} for i in range(16)]
        self.assertEqual(g.opportunity(rows)['verdict'],'DEVELOPMENT_FIT_PILOT')
        for r in rows: r['zero']=item(1,True)
        self.assertEqual(g.opportunity(rows)['verdict'],'REDESIGN_OR_PILOT_ONLY')
        self.assertIn('insufficient_corrupted_zero_edit_failures',g.opportunity(rows)['reasons'])
        with self.assertRaises(ValueError): g.opportunity(rows[:15])
    def test_oracle_fixture(self):
        model=AttentionFixture().eval(); row=fixture_rows()['d00']
        old=g.c.DOSE; g.c.DOSE=g.DOSE
        try:
            r=g.root_oracle(model,'d00',row)
            self.assertEqual(r['zero_edit_parity'],0.)
            self.assertEqual(row['question'][r['cell']],'.')
            for a in ('oracle','random_sham','reverse'):
                self.assertLessEqual(r[a]['delivery']['relative_vector_error'],1e-5)
                self.assertEqual(r[a]['delivery']['off_site_max'],0.)
        finally: g.c.DOSE=old
    def test_selection_ignores_answers(self):
        model=AttentionFixture().eval(); row=fixture_rows()['d00']
        cache=g.c.prefix(model,row['corrupt'])
        a=g.select_cell(model,row,cache)
        self.assertEqual(a,g.select_cell(model,{**row,'answer':'0'*81},cache))

if __name__=='__main__': unittest.main()
