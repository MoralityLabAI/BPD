"""Register the one-root train/test experiment before any Dory state writes."""
from pathlib import Path
import hashlib,json

root=Path(__file__).resolve().parent.parent
out=root/'outputs/fdn07-trained-dory-bridge-20261208';out.mkdir(parents=True,exist_ok=True)
source=Path('D:/Codex/fdn07-live-dory-20261208/native-model.pt')
model_sha=hashlib.sha256(source.read_bytes()).hexdigest()
spec={'scope':'one-model exploratory train/test pilot, not confirmation','source_commit':'4ceb488fabc5e31fd616c28156c8622fa789b39d',
      'dory_model_sha256':'7c70b0d949722201a5af6bc42c1d2552a300901d93d194f13c3fe1fb1cea3cab','native_checkpoint_sha256':model_sha,
      'train_prefixes':[[0,0],[0,1]],'test_prefixes':[[0,0,0],[0,0,1]],'starts':[0,1],
      'words':[[0],[1],[0,0],[0,1],[1,0],[1,1]],'input_projection_seed':71401,'output_projection_seed':71402,
      'bridge_seed':71403,'dory_site':'l_out-55','dory_readout':'l_out-95','dory_state_fraction':0.05,'trm_input_fraction':0.1,
      'bridge_steps':256,'learning_rate':0.01,'gpu_layers':4,'loops':2}
(out/'registration.json').write_text(json.dumps(spec,indent=2)+'\n',encoding='utf8',newline='\n')
plan='''# Trained Dory/TRM state bridge: exploratory protocol

Use the one previously trained native TRM from the live-Dory engineering pilot and its original ordinary Maximin6 edit; preserve that model and its policy. The live Q4 Dory runtime gets direct access to all 128 coordinates of the TRM's current two-token H and L tensors: flatten H/L, encode with a fixed seed-71401 128-to-2560 orthonormal random map, normalize the direction, and write it into Dory's l_out-55 as a 5%-of-site-norm residual. The write is made inside the actual Dory forward; verify exact native write-back, matched perturbation norm and a downstream change at l_out-95. This normalized fixed projection does not preserve the absolute norm of the TRM state. A wrong-state control injects the corresponding no-bridge state from the paired opposite initial bit at the same step with the same 5% dose. Dory's text receives the original symbolic history and instruction that the state was inverted, but not the answer; all Dory controls receive identical text. These task semantics are privileged side information.

Project the live Dory l_out-95 state to 32 dimensions using a fixed seed-71402 random orthonormal matrix. Fit a 32-to-32 linear return bridge by backpropagating next-token cross entropy through the frozen TRM only. Use a normalized output direction and a per-token displacement fixed to 10% of the TRM input-token norm. Dory and the input projection remain frozen, and the Q4 runtime is outside autograd: there is no claim of end-to-end Dory training. Fit separately on true-state and wrong-state Dory features with the same initial weights, standardization fitted on their pooled training features, Adam learning rate 0.01, 256 full-batch updates and identical frozen TRM states. The training data use no-bridge teacher-forced intermediate states; at evaluation every arm runs its own recurrent state, and every Dory state injection is computed from the current live TRM state. This distribution shift is a limitation.

Training contexts: starts 0/1 crossed with length-two prefixes II and IX (four contexts), and six reversible continuation words I, X, II, IX, XI, XX. Collect one- and two-step supervision for all words: 40 Dory-state examples per true/wrong arm, not 40 independent roots. Test contexts: starts 0/1 crossed with the distinct length-three prefixes III and IIX, four contexts and six continuation words each. These four test contexts are held out from bridge fitting and were not in the preceding live-Dory probe. All are generated from one fitted native model and the same fixed algebra; no cross-model generalization is established.

On the same held-out contexts and original edited states compare: no bridge; initial untrained bridge with true current TRM state injected into Dory; trained true-state bridge; and trained wrong-state bridge. At test, Dory runs freshly for each continuation step; no cached Dory activation substitutes for a forward. True-trained and untrained arms inject their respective current H/L states. The wrong-state arm injects the paired opposite-initial-bit no-bridge state for that context and step; it is a mismatched-state control, not a causal erasure proof. Keep Dory write dose matched, and return-bridge input displacement matched across the three bridge arms. Report per-step delivery, output predictions, all-six correctness, paired changes, training loss and fit, Dory calls, H/L state changes, GPU telemetry, and independent audit. No resets or arbitrary-length claims in this engineering pilot.

Before the main capture, a smoke on a predetermined training context checks exact l_out-55 write-back and whether the intervention changes downstream l_out-95. If delivery fails, preserve the failed receipt and stop rather than silently selecting another site. Native true/wrong/zero-state inputs, six continuation words, all failures and held-out identities are fixed before scoring. Dory features may be retained as training data; Dory is re-run on live states during held-out evaluation. Prior FDN-07 development results remain unchanged. No pretrained downloads, remote inference, protected cohorts, confirmation, new two-bit algebra, or merge.
'''
(out/'PLAN.md').write_text(plan,encoding='utf8',newline='\n')
print(json.dumps({'path':str(out),'native_checkpoint_sha256':model_sha,'train_contexts':4,'held_out_contexts':4}))
