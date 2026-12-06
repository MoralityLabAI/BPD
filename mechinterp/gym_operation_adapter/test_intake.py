import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from intake import process,run

def ev(kind,**kw):
    return {"type":"response_item","payload":{"type":kind,**kw}}
def msg(t,role="user",**kw):
    return ev("message",role=role,content=[{"type":"input_text","text":t}],**kw)

class Intake(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.p=Path(self.tmp.name)/"rollout-test.jsonl"
    def write(self,events):
        self.p.write_text("\n".join(json.dumps(e) for e in events))
    def test_pair_and_exclusion(self):
        self.write([msg("BPD"),ev("reasoning",summary="hidden"),msg("hidden",role="assistant",channel="analysis"),ev("function_call",call_id="1",name="shell",arguments="python audit.py"),ev("function_call_output",call_id="1",output="PASS"),ev("function_call",call_id="2",name="shell",arguments="aborted")])
        c=Counter()
        _,rows=process(self.p,"local",c)
        self.assertEqual([r["event"]["kind"] for r in rows],["user","tool_pair"])
        self.assertEqual(c["unmatched_calls"],1)
        self.assertTrue(all(not r["training_admission"] for r in rows))
    def test_quarantine(self):
        for t in ["BPD ARG-03-N","BPD api_key=example_secret"]:
            self.write([msg(t)])
            c=Counter()
            self.assertEqual(process(self.p,"local",c)[1],[])
            self.assertEqual(c["quarantined_files"],1)
    def test_dedupe(self):
        self.write([msg("BPD /home/alice/project")])
        out=self.p.parent/"private"
        run([self.p,self.p],"other",out)
        c=json.loads((out/"receipt.json").read_text())
        self.assertEqual(c["counts"]["duplicate_files"],1)
        self.assertNotIn("/home/alice",(out/"review_events.jsonl").read_text())
    def test_off_topic(self):
        self.write([msg("garden")])
        self.assertEqual(process(self.p,"local",Counter())[1],[])
if __name__=="__main__":
    unittest.main()
