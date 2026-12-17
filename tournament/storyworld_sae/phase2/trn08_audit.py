"""Independently replay the archived (including ineligible) native panel arrays."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def audit(report_path,raw):
    report=json.loads(report_path.read_text());assert sha(raw)==report['raw_sha256']
    with np.load(raw,allow_pickle=False) as z:
        a={k:z[k] for k in z.files}
    clean_target=a['clean__target'];clean_probs=a['clean__probabilities']; clean_logits=a['clean__logits'].astype(np.float64)
    result={'raw_sha256':sha(raw),'arms':{},'archived_eligible':report['eligible']}
    for arm,r in report['arms'].items():
        p=arm+'__'; logits=a[p+'logits'].astype(np.float64);probs=a[p+'probabilities'];v=np.exp(logits-logits.max());v/=v.sum()
        err=float(np.max(abs(v-probs)))
        d=a[p+'after'].astype(float)-a[p+'before'].astype(float)
        rd=a[p+'target'].astype(float)-clean_target;pd=probs.astype(float)-clean_probs
        if not np.array_equal(d,a[p+'delivered_delta']) or not np.array_equal(rd,a[p+'response']) or not np.array_equal(pd,a[p+'probability_delta']):raise ValueError('derived vector mismatch '+arm)
        if abs(float(np.linalg.norm(d))-r['delivered_l2'])>1e-12 or err>2e-6:raise ValueError('receipt or logit parity mismatch '+arm)
        logit_delta=logits-clean_logits; centered=logit_delta-logit_delta.mean()
        result['arms'][arm]={'delivered_l2':float(np.linalg.norm(d)),'target_response_l2_by_visit':np.linalg.norm(rd,axis=-1).tolist(),'logit_probability_max_abs':err,'centered_logit_effect_rms':float(np.sqrt(np.mean(centered**2))),'eligible':r['eligible']}
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('report',type=Path);p.add_argument('raw',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.write_text(json.dumps(audit(a.report,a.raw),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
