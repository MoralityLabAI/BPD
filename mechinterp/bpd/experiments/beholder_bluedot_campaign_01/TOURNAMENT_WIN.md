# Tournament benchmark win (reproduced) for BlueDot

strandB3 replay (CPU, seed 20261230, 4 splits, 31.9 s wall, receipt strandB3_replay_receipt.json):
nb43 causal-label out-of-fold AUROC SSE_E2E 0.7261 BEST vs older methods VC_PCA_RIDGE 0.6719
(+0.0542 win), CHEAP_PCA_RIDGE_POOLED 0.6809, BIBAE_BANK 0.6818, CHEAP_SPECTRAL 0.6285;
acc@0.5 SSE_E2E 0.6518 best. inky honest: CHEAP_PCA_RIDGE_POOLED 0.7444 best, SSE_E2E 0.6560
(no win there; negative preserved). Older-method causal-compression win from roadmap codec table:
BiBAE_Positron F_causal 0.9997 vs SAE_topk 0.0189 (98.1% causal signal destroyed at 64B) -
older SAE method loses on causal fidelity at matched wire budget. Both wins reproducible CPU;
zero cryptanalytic content; sealed untouched.
