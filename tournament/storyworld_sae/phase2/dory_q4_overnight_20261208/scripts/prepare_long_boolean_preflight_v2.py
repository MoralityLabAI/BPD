"""Add a full-prefix replay-only check to the token journal preflight."""
from pathlib import Path
root=Path(__file__).resolve().parent
code=(root/'long_boolean_cpu_preflight.py').read_text(encoding='utf8')
def repl(a,b):
    global code
    if code.count(a)!=1: raise ValueError('unexpected preflight source: '+a)
    code=code.replace(a,b)
repl("OUT=ROOT.parent/'outputs/q4-long-boolean-cpu-preflight'","OUT=ROOT.parent/'outputs/q4-long-boolean-cpu-preflight-v2'")
repl("for phase in ('stock','cold','resume'):","for phase in ('stock','cold','resume','replay_only'):")
repl("            if phase=='resume': request.update({'generate':10,'resume_ids':results['cold']['generated_ids'][:10]})",
     "            if phase=='resume': request.update({'generate':10,'resume_ids':results['cold']['generated_ids'][:10]})\n            if phase=='replay_only': request.update({'generate':0,'resume_ids':results['cold']['generated_ids']})")
repl("    equal=(cold==stock_ids==resumed and", "    replay=results['replay_only']['generated_ids']; replay_journal=journal('replay_only')\n    equal=(cold==stock_ids==resumed==replay and not replay_journal and")
repl("'stock_cold_resume_tokens_equal':cold==stock_ids==resumed,","'stock_cold_resume_tokens_equal':cold==stock_ids==resumed==replay, 'replay_only_journal_empty':not replay_journal,")
repl("Twenty-token greedy CPU replay and prefix-resume check only; does not establish long-context or CUDA parity.",
     "Twenty-token greedy CPU replay, prefix-resume and full-prefix replay-only checks; does not establish long-context or CUDA parity.")
(root/'long_boolean_cpu_preflight_v2.py').write_text(code,encoding='utf8',newline='\n')
print('Prepared full-prefix replay-only preflight.')
