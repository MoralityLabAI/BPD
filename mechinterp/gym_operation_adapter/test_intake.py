import gzip
import importlib.util
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from intake import archive_sessions, inspect_records, local_records, process, run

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
        for t in ["BPD ARG-03-N","BPD api_key=example_secret", "BPD run/confirmation/private.jsonl"]:
            self.write([msg(t), ev("function_call", call_id="pending", name="shell", arguments="audit")])
            c=Counter()
            self.assertEqual(process(self.p,"local",c)[1],[])
            self.assertEqual(c["quarantined_files"],1)
            inspected = inspect_records(local_records(self.p), Counter(), retain_unpaired=True)
            self.assertEqual(inspected["items"], [])

    def test_dedupe(self):
        self.write([msg("BPD /home/alice/project")])
        out=self.p.parent/"private"
        run([self.p,self.p],"other",out)
        c=json.loads((out/"receipt.json").read_text())
        self.assertEqual(c["counts"]["duplicate_files"],1)
        self.assertNotIn("/home/alice",(out/"review_events.jsonl").read_text())
    def test_archive_uses_original_source_lines_and_excludes_hidden_phase(self):
        path = self.p.with_suffix(".jsonl.gz")
        events = [
            msg("LoopScope"),
            ev("custom_tool_call", name="exec", namespace="functions", call_id="c", input="test"),
            ev("custom_tool_call_output", call_id="c", output="status"),
            msg("hidden", role="assistant", phase="analysis"),
        ]
        with gzip.open(path, "wt", encoding="utf-8") as stream:
            for line, event in zip((2, 5, 9, 11), events):
                payload = event["payload"]
                stream.write(json.dumps({
                    "session_id": "s", "source_line": line,
                    "event_type": payload["type"], "payload": payload,
                }) + "\n")
        [(sid, inspected)] = [
            (sid, inspect_records(records, Counter())) for sid, records in archive_sessions(path)
        ]
        self.assertEqual(sid, "s")
        user, pair = inspected["items"]
        self.assertEqual(user["line"], 2)
        self.assertEqual(pair["call"]["line"], 5)
        self.assertEqual(pair["call"]["tool"], "functions.exec")
        self.assertEqual(pair["result"]["line"], 9)

    def test_archive_rejects_a_session_split_into_multiple_groups(self):
        path = self.p.with_suffix(".jsonl.gz")
        with gzip.open(path, "wt", encoding="utf-8") as stream:
            for sid in ("a", "b", "a"):
                stream.write(json.dumps({
                    "session_id": sid, "source_line": 2, "event_type": "message",
                    "payload": msg("BPD")["payload"],
                }) + "\n")
        with self.assertRaisesRegex(ValueError, "multiple groups"):
            for _, records in archive_sessions(path):
                list(records)

    def test_approval_metadata_is_not_an_observed_response_or_credential(self):
        self.write([
            msg("BPD"),
            msg(json.dumps({"outcome": "allow", "rationale": "read source",
                            "risk_level": "low", "user_authorization": "high"}), role="assistant"),
        ])
        counts = Counter()
        _, rows = process(self.p, "other", counts)
        self.assertEqual([row["event"]["kind"] for row in rows], ["user"])
        self.assertEqual(counts["quarantined_files"], 0)

    @unittest.skipUnless(importlib.util.find_spec("zstandard"), "optional zstandard dependency")
    def test_zstd_rollout(self):
        import zstandard

        path = self.p.with_suffix(".jsonl.zst")
        with zstandard.open(path, "wt", encoding="utf-8") as stream:
            stream.write(json.dumps(msg("BPD activation patch")) + "\n")
        _, rows = process(path, "local", Counter())
        self.assertEqual(rows[0]["event"]["line"], 1)

    def test_user_workspace_wrapper_is_removed_after_custody_screening(self):
        wrapper = (
            "# AGENTS.md instructions\n<INSTRUCTIONS>project notes</INSTRUCTIONS>"
            "<environment_context>local paths</environment_context>\n"
        )
        self.write([msg(wrapper + "Run the BPD fixture.")])
        _, rows = process(self.p, "local", Counter())
        self.assertEqual(rows[0]["event"]["text"], "Run the BPD fixture.")
        self.write([msg(wrapper.replace("project notes", "sealed test") + "BPD")])
        self.assertEqual(process(self.p, "local", Counter())[1], [])

    def test_off_topic(self):
        self.write([msg("garden")])
        self.assertEqual(process(self.p,"local",Counter())[1],[])
if __name__=="__main__":
    unittest.main()
