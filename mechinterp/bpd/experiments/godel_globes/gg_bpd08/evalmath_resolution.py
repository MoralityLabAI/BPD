"""Run EvalMath's distribution-free sample-count checks without inventing effects."""
import argparse
import hashlib
import importlib.util
import json
from fractions import Fraction
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--evalmath',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();script=a.evalmath/'skills/evalmath-mechinterp-power/scripts/preflight.py'
    spec=importlib.util.spec_from_file_location('evalmath_preflight',script)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    # Only order-statistic coverage is queried. Placeholder ranks are not
    # observed sham effects and no estimated quantile value is reported.
    minimum=next(n for n in range(1,1000) if m.upper_quantile(list(range(n)))[1] is not None)
    comparisons=6;alpha=Fraction(1,20);sign_roots=0
    while comparisons*Fraction(1,2)**sign_roots>alpha:sign_roots+=1
    result={'schema':'gg-bpd08b/evalmath-resolution/v1',
      'evalmath_script_sha256':hashlib.sha256(script.read_bytes()).hexdigest(),
      'status':'POWER_UNIDENTIFIABLE_NO_ADMITTED_CAUSAL_EFFECTS',
      'observed_pilot_effects':0,'observed_sham_effects':0,
      'min_independent_sham_roots_95th_percentile_95pct_confidence':minimum,
      'minimum_ideal_one_sided_exact_sign_roots_bonferroni_six_comparisons':sign_roots,
      'planned_confirmation_units':128,'confirmation_population_opened':False,
      'effect_based_80_percent_power_sample_size':None,
      'limitations':'Order-statistic and all-positive sign minima are necessary structural bounds, not a sufficient sample size or an empirical sham floor. No effects were imputed; common-grammar and checkpoint independence is unverified.'}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
