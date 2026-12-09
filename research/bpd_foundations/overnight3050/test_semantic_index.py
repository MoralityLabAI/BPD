import json,unittest
from pathlib import Path
import numpy as np
from research.bpd_foundations.overnight3050.semantic_index import document,rank_embeddings

class SemanticIndexTest(unittest.TestCase):
    def row(self,identifier='sample'):
        sha='a'*40;path='research/bpd_foundations/example.md'
        return {'id':identifier,'source':{'commit':sha,'git_blob_sha1':'b'*40,'path':path,
          'url':'https://github.com/MoralityLabAI/BPD/blob/'+sha+'/'+path},
          'objective':'recover a state','controls':['matched random'],
          'outcome':{'private_label':'DO_NOT_EMBED_THIS'},'training_loss':'ALSO_EXCLUDED'}
    def test_document_excludes_outcomes_and_preserves_exact_link(self):
        source=self.row();record=document(source)
        self.assertNotIn('DO_NOT_EMBED_THIS',record['text'])
        self.assertNotIn('ALSO_EXCLUDED',record['text'])
        self.assertEqual(record['source'],source['source'])
        bad=self.row();bad['source']['url']='https://example.com/wrong'
        with self.assertRaises(ValueError):document(bad)
    def test_rank_is_deterministic_and_retains_source(self):
        records=[document(self.row(x)) for x in ('a','b','c')]
        result=rank_embeddings(np.array([[1,0],[0,1],[1,0]],np.float32),
                               np.array([1,0],np.float32),records,3)
        self.assertEqual([x['id'] for x in result],['a','c','b'])
        self.assertEqual(result[0]['source'],records[0]['source'])
        with self.assertRaises(ValueError):rank_embeddings(np.zeros((3,2)),np.ones(2),records,2)
    def test_committed_atlas_rows_have_source_locks(self):
        path=Path(__file__).with_name('ATLAS.jsonl')
        records=[document(json.loads(line)) for line in path.read_text(encoding='utf8').splitlines() if line]
        self.assertEqual(len(records),len({r['id'] for r in records}))
        self.assertGreaterEqual(len(records),10)
if __name__=='__main__':unittest.main()
