import importlib.util
import pathlib
import unittest

PATH = pathlib.Path(__file__).resolve().parents[1] / "audit_gym.py"
spec = importlib.util.spec_from_file_location("audit_gym", PATH)
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


def make_arm(arm="bpd_net"):
    ids=list(range(128))
    return {"arm":arm,"updates":16,"presentations":128,"status":"COMPLETE",
            "selected_ids":ids,"selected_class_counts":[64,64],
            "selection_sha256":a.sha(a.json.dumps(ids,separators=(",",":")).encode()),
            "selection_cpu_s":.02,"optimizer_setup_cpu_s":.001,"arm_cpu_s":.1,
            "arm_wall_s":.1,"eval_cpu_s":.01,"budget_cpu_s":None,"budget_slack_s":None,
            "scoring":{"native_forward_batches":21,"target_interventions":9,
                       "matched_sham_interventions":9,"tolerance":a.TOL,
                       "max_target_l2_dose":1.,"clean_max_abs":0.,
                       "restore_max_abs":0.,"target_delta_max_abs_error":0.,
                       "matched_dose_max_abs_error":0.,"mean_raw_delta":.2,
                       "mean_sham_delta":.1,"mean_score":.1},
            "evaluation":{d:{"correct":64,"total":128,"nll":.7} for d in a.DEPTHS}}


class AuditTests(unittest.TestCase):
    def test_parse_rejects_duplicate_and_nan(self):
        for item in ('{"a":1,"a":2}', '{"a":NaN}'):
            with self.assertRaises(ValueError):
                a.parse(item)

    def test_treatment_contract(self):
        v=make_arm()
        a.audit_arm("bpd_net",v,"presentations",2.)
        v["scoring"]["matched_dose_max_abs_error"]=1e-3
        with self.assertRaisesRegex(ValueError,"sham dose mismatch"):
            a.audit_arm("bpd_net",v,"presentations",2.)

    def test_selection_digest(self):
        v=make_arm()
        v["selected_ids"][0]=200
        with self.assertRaisesRegex(ValueError,"selection digest mismatch"):
            a.audit_arm("bpd_net",v,"presentations",2.)

    def test_root_block_not_pseudoreplication(self):
        rows=[]
        for root, values in ((911,(1.,3.)), (1009,(-2.,-2.))):
            for task, delta in zip(a.TASKS,values):
                net, control = make_arm(),make_arm("head_grad")
                net["evaluation"]["4"]["nll"]=3.
                control["evaluation"]["4"]["nll"]=3.+delta
                rows.append({"root":root,"task":task,"protocol":"cpu",
                             "arms":{"bpd_net":net,"head_grad":control}})
        report=a.paired(rows,"cpu","head_grad","4","nll")
        self.assertEqual(report["all_observed"]["roots"],2)
        self.assertEqual(report["all_observed"]["mean"],0.)
        self.assertEqual(report["all_cells"],4)
        rows[0]["arms"]["bpd_net"]["status"]="BUDGET_OVERRUN"
        report=a.paired(rows,"cpu","head_grad","4","nll")
        self.assertEqual(report["valid_cells"],3)
        self.assertEqual(report["complete_budget_root_blocks"]["roots"],1)
        self.assertEqual(report["complete_budget_root_blocks"]["mean"],-2.)
        self.assertIsNone(report["complete_budget_root_blocks"]["root_bootstrap_95"])


if __name__=="__main__":
    unittest.main()
