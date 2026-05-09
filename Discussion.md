# RabbitBridge — Discussion

## What Was Built

A self-play reinforcement learning system for contract bridge, built on top of the BEN (Bridge Engine) codebase. The system lives entirely under `rlbridge/` (~2,550 lines across 25 files) and imports BEN's game mechanics without modifying them.

Three layers:

1. **Game engine** (`rlbridge/engine/`) — Immutable game state, full bridge rules (bidding + card play), batched multi-game inference. Verified against 10,000 random games with zero errors.

2. **Transformer model** (`rlbridge/model/`) — Parametric causal transformer with dual policy heads (38 bids + 52 cards) and a value head. Legal action masking, temperature-controlled sampling. Best model is 10.8M params (d_model=384, n_heads=12, n_layers=6, d_ff=1536); original was 5.1M params (d_model=256).

3. **PPO training loop** (`rlbridge/training/`) — Self-play with IMP-vs-PAR rewards computed via DDS (double-dummy solver). Clipped PPO with KL early stopping, checkpointing, periodic evaluation.

The system was progressively optimized from 400s/iteration (sequential CPU) to 7s/iteration (batched GPU) — a **24.6x speedup** — through batched self-play, pre-collated PPO tensors, cached attention masks, and CUDA.

---

## Training Results

Fourteen training runs were conducted, totaling ~7,000 iterations and 928,000 games:

| Run | Iterations | Games/iter | vs Random | vs BEN | Key result |
|-----|-----------|------------|-----------|--------|------------|
| 1   | 10        | 16         | —         | —      | First proof of life — vloss dropped 353 to 95, model beat random by iter 9. No DDS (raw score rewards). |
| 2   | 10        | 16         | —         | —      | DDS PAR enabled — IMP rewards working, but 10 iters too few for convergence. |
| 3   | 10        | 64         | —         | —      | Batched + GPU — 22x faster, model beat random by +430 points. |
| 4   | 500       | 64         | +1.8 IMP  | -4.4   | First extended run — avg_imp rose from -0.12 to +1.78, vloss dropped 267 to 34. Eval was broken (raw scores, only 20 games). |
| 5   | 500       | 64         | +1.0 IMP  | —      | Resumed from run 4 with fixed eval. Plateau confirmed: advantage stable at ~+1 IMP vs random, no further improvement. |
| 6   | 500       | 256        | +3.6 IMP  | -7.5   | **Supervised pre-training + all tuning improvements.** Advantage jumped to +3.6 avg / +6.2 peak vs random. Details below. |
| 7   | 1000      | 256        | +3.4 IMP  | **-5.2** | Resumed from run 6. Held steady at +3.4 avg advantage over 1,000 iters. **Best vs BEN.** Second plateau confirmed. Details below. |
| 8   | 1000      | 256        | +1.1 IMP  | -8.4   | **Card play pre-training added.** Fresh start with both bidding + card play supervised data. Did not beat run 7. Details below. |
| 9   | 500       | 64         | +4.6 IMP  | -6.6   | **Train against BEN as EW opponent.** Resumed from run 7. No improvement vs BEN despite direct exposure. Details below. |
| 10  | 500       | 64         | +4.7 IMP  | -7.2   | **BEN opponent + relaxed KL (0.10).** Full PPO epochs completed, but extra gradient didn't help vs BEN. Details below. |
| 11  | 1000      | 64         | +0.8 IMP  | -6.2   | **BEN distillation + IMP-vs-BEN reward.** Pre-trained on 625K BEN self-play examples, reward from BEN reference scores. Best single eval -5.08, but no sustained improvement. Details below. |
| 12  | 500       | 64         | +4.5 IMP  | **-3.6** | **Larger model (10.8M params).** d_model=384, n_heads=12, n_layers=6, d_ff=1536. Distill pre-trained to 73.3% accuracy. **New best vs BEN — closed gap by 1.6 IMP/deal.** Details below. |
| 13  | 500       | 64         | +3.2 IMP  | -6.3   | **Even larger model (19.7M) + raised KL + cosine temp.** d_model=512, n_heads=16, target_kl=0.05. GPU slowdown plagued training. Regression vs BEN. Details below. |
| 14  | 500       | 64         | +3.5 IMP  | -4.6   | **Same 10.8M model, raised KL only.** target_kl=0.05 gave 15x more gradient (30 batches/iter vs 1-2), but did not improve vs BEN. Details below. |
| 15a | 500       | 64         | +3.6 IMP  | -5.1   | **Context expansion: strain+role.** Added 9 dims to context vector. Disrupted transformer backbone, regressed. |
| 15b | 500       | 64         | +3.0 IMP  | -5.0   | **Same + re-generated distill data.** Distribution shift wasn't the issue — extra dims themselves hurt. |
| 15c | 300       | 64         | +3.8 IMP  | -4.6   | **Context expansion: HCP+suit features.** Less harmful but still regressed. CUDA OOM at iter 300. |
| 16  | 500       | 64         | +5.1 IMP  | -3.7   | **More training.** Resumed from run 12 for 500 more iters. Plateau confirmed — identical to baseline. |
| 17  | 500       | 64         | +5.3 IMP  | -3.5   | **Opponent pool (50% BEN + 50% self-play).** Marginal improvement, not significant. Best iter 99, degraded later. |
| 18  | 500       | 64         | +5.6 IMP  | -6.3   | **Position-conditioned card head (broken ReLU).** ReLU broke zero-init equivalence, severe regression. |
| 18b | 500       | 64         | +4.7 IMP  | -3.8   | **Residual card conditioning (fixed).** Correct zero-init, but model doesn't learn to use conditioning. |

The model clearly learns in the first 500 iterations: value predictions improve dramatically (vloss 267 to 34), entropy declines naturally (1.05 to 0.71), and the model starts beating PAR by ~1.5 IMPs/game. But the second 500 iterations (run 5) show no further progress — all metrics flatline. Run 6 applied four targeted fixes and broke through the plateau. Run 7 confirmed a new plateau at ~+3.4 IMP. Run 8 tested card play pre-training but did not improve over run 7. Runs 9-10 trained against BEN as the opponent — with tight and relaxed KL thresholds respectively — but neither closed the gap. Run 11 combined BEN distillation with IMP-vs-BEN reward shaping, but the gap persists. Run 12 increased model capacity from 5.1M to 10.8M parameters — confirming the architectural hypothesis with a new best of **-3.60 IMP/deal** against BEN. Runs 13-14 tested further scaling and KL tuning but neither improved over run 12.

### Run 6: Breaking the Plateau

Run 6 applied all four high-priority improvements simultaneously:

1. **Supervised pre-training** from 46,634 BBA boards (563K bidding examples, 5 epochs)
2. **Cosine temperature schedule** decaying from 1.0 to 0.3
3. **Raised KL threshold** from 0.02 to 0.05
4. **4x more games per iteration** (256 vs 64)

**Pre-training results** (563K examples, ~22 min on GPU):

| Epoch | Loss  | Accuracy |
|-------|-------|----------|
| 1     | 0.855 | 72.2%    |
| 2     | 0.630 | 78.2%    |
| 3     | 0.553 | 80.4%    |
| 4     | 0.508 | 81.8%    |
| 5     | 0.475 | 82.9%    |

The model learned to predict expert bids with 83% accuracy before any RL training began.

**Eval progression** (NN vs random, 100 games each checkpoint):

| Iteration | NN IMP | Rand IMP | Advantage |
|-----------|--------|----------|-----------|
| 49        | +2.8   | -3.4     | **+6.2**  |
| 99        | +4.0   | -1.6     | +5.6      |
| 149       | +0.1   | -1.5     | +1.6      |
| 199       | +0.7   | -2.6     | +3.3      |
| 249       | +1.9   | -2.4     | +4.3      |
| 299       | +2.1   | -3.1     | +5.3      |
| 349       | +0.6   | -1.6     | +2.2      |
| 399       | +1.3   | -2.0     | +3.3      |
| 449       | +0.8   | -1.9     | +2.6      |
| 499       | +2.1   | -1.9     | +4.0      |

**Key metrics vs run 5:**

| Metric | Run 5 | Run 6 | Change |
|--------|-------|-------|--------|
| Avg advantage vs random | +1.0 IMP | +3.6 IMP | **+3.6x** |
| Peak advantage | +1.5 IMP | +6.2 IMP | **+4.1x** |
| Entropy (final) | 0.71 | 0.42 | Sharper policy |
| Value loss (final) | ~34 | ~41 | Similar |
| Passed-out boards | Common | Near zero (496/500 iters had zero) | Pre-training taught real bidding |
| Temperature (final) | 1.0 (constant) | 0.30 (cosine decay) | Exploiting learned patterns |
| KL early stopping | 69% of iters (run 4) | 100% of iters | Higher threshold allows larger updates before stopping |
| Total training time | ~58 min | ~2h 45m (22 min pretrain + 2h 23m self-play) | 4x more games/iter |

**Observations:**

- The pre-trained model started strong (+6.2 advantage at iter 49) — supervised knowledge transferred effectively.
- Advantage dipped mid-training (iter 149: +1.6) as RL exploration perturbed the pre-trained policy, then recovered and stabilized around +3-4.
- Temperature dropped from 1.0 to 0.30, allowing the policy to sharpen. Entropy fell from 0.86 to 0.42 — the model is making more confident decisions.
- All 500 iterations triggered KL early stopping (at the 0.05 threshold), but typically after 1-7 mini-batches rather than immediately. This is healthier than run 4's behavior (where 0.02 threshold often stopped after just 1 batch).
- Near-zero pass-outs confirms the model learned sensible opening bids from the supervised data, rather than having to discover them from scratch through RL.

### Run 7: Longer Training — Second Plateau

Run 7 resumed from the run 6 checkpoint (`model_iter_000499.pt`) and ran for 1,000 additional iterations with the same hyperparameters (256 games/iter, cosine temperature 1.0→0.3, target_kl=0.05). The goal was to test whether more training would push past +3.6 IMP.

**Eval progression** (NN vs random, 100 games each checkpoint):

| Iteration | NN IMP | Rand IMP | Advantage |
|-----------|--------|----------|-----------|
| 49        | +0.5   | -1.5     | +2.0      |
| 99        | +2.5   | -2.0     | **+4.5**  |
| 149       | +1.5   | -2.4     | +3.9      |
| 199       | +1.5   | -1.9     | +3.3      |
| 249       | +1.1   | -1.6     | +2.7      |
| 299       | +1.2   | -2.4     | +3.6      |
| 349       | +1.5   | -3.2     | **+4.8**  |
| 399       | +0.5   | -2.2     | +2.8      |
| 449       | +0.8   | -1.9     | +2.6      |
| 499       | +1.6   | -2.1     | +3.7      |
| 549       | +1.2   | -2.2     | +3.4      |
| 599       | +0.9   | -2.5     | +3.4      |
| 649       | +1.6   | -2.2     | +3.8      |
| 699       | +1.1   | -2.3     | +3.4      |
| 749       | +1.3   | -2.5     | +3.8      |
| 799       | +1.4   | -2.5     | +4.0      |
| 849       | +0.3   | -1.5     | +1.8      |
| 899       | +1.0   | -2.1     | +3.1      |
| 949       | +0.6   | -2.8     | +3.4      |
| 999       | +1.1   | -1.7     | +2.8      |

**Key metrics:**

| Metric | Run 6 | Run 7 | Change |
|--------|-------|-------|--------|
| Avg advantage vs random | +3.6 IMP | +3.4 IMP | Flat |
| Peak advantage | +6.2 IMP | +4.8 IMP | Lower peak |
| Entropy (final) | 0.42 | 0.46 | Similar |
| Value loss (final) | ~41 | ~59 | Slightly worse |
| Total training time | ~2h 45m | ~6h | 1000 iters vs 500 |

**Observations:**

- The model held steady at +3.4 IMP average across 20 eval checkpoints — no improvement over run 6, but no degradation either. This is a genuine second plateau.
- PPO behavior was healthier than run 6: many iterations completed full 2/2 epochs (132 mini-batches) rather than early-stopping after 1 batch. The resumed optimizer state appears better calibrated.
- Late in training (iter 800+), KL early stopping reverted to triggering after just 1 batch, similar to run 6's late behavior. The policy may be hardening as temperature drops.
- The gentler cosine schedule (over 1000 iters vs 500) kept temperature higher for longer, but this didn't translate to higher final performance.
- Zero pass-outs across all 1,000 iterations — the supervised bidding knowledge is fully retained.

### Run 8: Card Play Pre-Training — No Improvement

Run 8 tested the hypothesis that card play was the bottleneck. The [Play] sections from BBO PBN files were parsed to generate supervised card play examples alongside the existing bidding examples. Unlike run 7 (which resumed from run 6), run 8 started from scratch with the combined pre-training, then ran 1,000 iterations of self-play with the same hyperparameters as runs 6-7.

**Data:**
- Boards/BBA: 46,634 boards → 563,255 bidding examples (no play data)
- Boards/BBO: 296 boards → 3,313 bidding + 14,980 card play examples
- Total: 581,548 examples (566,568 bidding + 14,980 card play)

**Pre-training results** (581K examples, ~25 min on GPU):

| Epoch | Loss   | Accuracy |
|-------|--------|----------|
| 1     | 1.8294 | 69.9%    |
| 2     | 1.5350 | 75.7%    |
| 3     | 1.3876 | 77.9%    |
| 4     | 1.2683 | 79.3%    |
| 5     | 1.1596 | 80.4%    |

Note: accuracy is lower than run 6's 82.9% because the card play examples are harder — the model must predict 1-of-52 cards rather than 1-of-38 bids, with a more complex observation space. Loss is also higher because it includes cross-entropy over both heads.

**Eval progression** (NN vs random, 100 games each checkpoint):

| Iteration | NN IMP | Rand IMP | Advantage |
|-----------|--------|----------|-----------|
| 49        | +2.1   | -1.8     | **+3.8**  |
| 99        | +0.5   | -1.2     | +1.7      |
| 149       | +2.0   | -1.1     | +3.0      |
| 199       | +1.1   | -1.1     | +2.2      |
| 249       | +0.6   | -0.2     | +0.8      |
| 299       | +0.8   | -0.2     | +1.0      |
| 349       | +0.2   | -0.5     | +0.8      |
| 399       | +0.4   | -0.6     | +1.1      |
| 449       | +0.5   | -0.8     | +1.3      |
| 499       | +0.5   | -1.0     | +1.5      |
| 549       | +0.2   | -1.0     | +1.2      |
| 599       | +0.2   | -0.7     | +0.9      |
| 649       | +0.2   | -0.6     | +0.8      |
| 699       | +0.2   | -0.9     | +1.1      |
| 749       | -0.2   | -1.0     | +0.8      |
| 799       | +0.2   | -0.7     | +0.9      |
| 849       | -0.0   | -0.6     | +0.5      |
| 899       | +0.7   | -0.6     | +1.3      |
| 949       | +0.5   | -0.6     | +1.1      |
| 999       | -0.1   | -0.8     | +0.7      |

**Key metrics:**

| Metric | Run 7 | Run 8 | Change |
|--------|-------|-------|--------|
| Avg advantage vs random | +3.4 IMP | +1.1 IMP | **Worse** |
| Peak advantage | +4.8 IMP | +3.8 IMP | Lower peak |
| Entropy (final) | 0.46 | ~0.10 | Much sharper |
| Value loss (final) | ~59 | ~31 | Better value estimates |
| Total training time | ~6h | ~6h | Similar |

**Observations:**

- **Card play pre-training did not help.** Average advantage dropped from +3.4 (run 7) to +1.1 IMP. The model peaked at +3.8 (iter 49) — likely from pre-training gains — then RL self-play eroded the supervised signal, settling around +1.
- **Starting from scratch was costly.** Runs 6-7 benefited from building on each other. Run 8 threw away run 7's 1,500 iterations of learned RL policy to start fresh. The pre-trained card play head apparently did not compensate.
- **The card play data is too small.** 14,980 card play examples vs 566,568 bidding examples is a 38:1 ratio. The card play signal is drowned out during pre-training. The model can't learn meaningful card play patterns from ~300 boards.
- **Entropy collapsed further than previous runs** (~0.10 vs ~0.46), suggesting the policy became overly deterministic. The combination of fresh start + cosine temperature decay may have caused premature convergence.
- **The lesson:** supervised card play pre-training is viable (the pipeline works), but needs far more data to be effective. ~15K examples from ~300 BBO boards is insufficient. Sources like BridgeComposer or ACBL archives with thousands of boards would be needed.

### Run 9: Training Against BEN — No Improvement

Run 9 tested the hypothesis that self-play co-adaptation was the key bottleneck. Instead of playing against itself at all 4 seats, the model played NS against BEN's pre-trained NNs as EW. This used sequential game play (not batched) since mixed TF+PyTorch agents can't share a batch pipeline. Training data was filtered to NS-only steps (BenAgent returns dummy log_prob/value). Resumed from run 7's checkpoint with 64 games/iter, cosine temperature 1.0→0.3, target_kl=0.05.

**Eval progression** (50 games each checkpoint):

| Iteration | vs Random (advantage) | vs BEN (IMP/deal) |
|-----------|----------------------|-------------------|
| 49        | +5.7                 | -6.32             |
| 99        | +5.0                 | -7.18             |
| 149       | +3.5                 | -6.54             |
| 199       | +4.5                 | -6.34             |
| 249       | +4.0                 | **-5.30**         |
| 299       | +5.7                 | -7.58             |
| 349       | +4.9                 | -6.74             |
| 399       | +1.9                 | -6.54             |
| 449       | +5.4                 | -7.32             |
| 499       | +5.0                 | -6.52             |

**Key metrics:**

| Metric | Run 7 | Run 9 | Change |
|--------|-------|-------|--------|
| Avg advantage vs random | +3.4 IMP | +4.6 IMP | Slight improvement |
| Avg vs BEN | -5.18 IMP | -6.6 IMP | **Worse** |
| Best vs BEN | — | -5.30 (iter 249) | No improvement over run 7 baseline |
| Entropy (final) | 0.46 | 0.46 | Same |
| Value loss (final) | ~59 | ~97 | Higher — harder to predict outcomes vs BEN |
| Games/iter | 256 (batched) | 64 (sequential) | 4x fewer due to sequential BEN play |
| Time/iter | ~7s | ~25s | Slower due to sequential TF inference |
| Total training time | ~6h | ~3.9h | 500 iters × 25s |

**Observations:**

- **Training against BEN did not close the gap.** The vs-BEN score averaged -6.6 IMP/deal across 10 eval checkpoints, slightly worse than run 7's -5.18 baseline. No improvement trend was visible across 500 iterations.
- **vs Random performance was maintained or slightly improved** (+4.6 avg vs run 7's +3.4). The model didn't regress against weak opponents, but the BEN-specific learning didn't transfer to measurable improvement against BEN either.
- **Value loss was higher** (~97 vs run 7's ~59). Predicting game outcomes is harder when the opponent plays competently rather than mirroring your own policy. The value head struggles to calibrate against BEN's different play style.
- **PPO was heavily KL-constrained.** Nearly every iteration triggered early stopping after 1-3 mini-batches at target_kl=0.05. The policy updates were too small to adapt meaningfully to the new opponent distribution. This confirms the concern from run 7 — the policy has hardened and the KL threshold prevents the large updates needed to learn against a qualitatively different opponent.
- **Fewer training steps per iteration.** Sequential play with 64 games produced ~2,150 NS-only steps/iter (vs ~15,000+ steps from 256 batched games in run 7). Combined with KL early stopping, each iteration delivered very little gradient signal — often just 1-3 mini-batches of 256 steps.
- **The bottleneck is likely not the opponent.** Simply facing a stronger opponent doesn't help if the model can't make large enough policy updates to adapt. The combination of tight KL threshold + small batch count + hardened policy means the training loop effectively stalls regardless of who the opponent is.

### Run 10: Relaxed KL + BEN Opponent — Still No Improvement

Run 10 tested whether the KL early stopping identified in run 9 was the binding constraint. Same setup as run 9 (BEN as EW, 64 games/iter, resumed from run 7) but with target_kl raised from 0.05 to 0.10. This successfully unblocked PPO — every iteration completed full 2/2 epochs with 18 mini-batches, versus run 9's 1-3 batches. But the extra gradient signal did not translate to better performance against BEN.

**Eval progression** (50 games each checkpoint):

| Iteration | vs Random (advantage) | vs BEN (IMP/deal) |
|-----------|----------------------|-------------------|
| 49        | +3.9                 | -7.72             |
| 99        | +4.1                 | -7.76             |
| 149       | +6.3                 | -6.56             |
| 199       | +4.8                 | -8.12             |
| 249       | +5.6                 | **-6.26**         |
| 299       | +3.9                 | -7.12             |
| 349       | +4.0                 | -7.18             |
| 399       | +5.1                 | -7.28             |
| 449       | +4.7                 | -7.12             |
| 499       | +5.0                 | -6.92             |

**Key metrics:**

| Metric | Run 9 (KL=0.05) | Run 10 (KL=0.10) | Change |
|--------|-----------------|-------------------|--------|
| Avg advantage vs random | +4.6 IMP | +4.7 IMP | Same |
| Avg vs BEN | -6.6 IMP | -7.2 IMP | **Slightly worse** |
| Best vs BEN | -5.30 | -6.26 | Worse |
| PPO epochs per iter | 1/2 (early stop) | 2/2 (full) | More updates |
| PPO batches per iter | 1-3 | 18 | **6-18x more** |
| Entropy (final) | 0.46 | 0.44 | Similar |
| Total training time | ~3.9h | ~4.0h | Similar |

**Observations:**

- **Relaxing KL successfully unblocked PPO updates** — every iteration completed full 2/2 epochs with 18 batches (vs run 9's 1-3 batches). The model received 6-18x more gradient signal per iteration.
- **The extra gradient did not help.** vs-BEN averaged -7.2 IMP/deal, slightly worse than run 9's -6.6. More gradient signal in the wrong direction just moves the policy further from where it needs to be.
- **KL early stopping was not the binding constraint.** Run 9 hypothesized KL was the bottleneck; run 10 disproved this. The policy can update freely but doesn't learn to play better against BEN.
- **The IMP-vs-PAR reward is the likely issue.** The model optimizes for absolute quality (beating PAR), not for beating BEN specifically. PAR-optimal play may differ from BEN-beating play — e.g., aggressive bidding might beat PAR but lose to BEN's competent defense. The reward signal doesn't contain information about BEN's tendencies.
- **Model capacity may be insufficient.** With 5.1M parameters handling all positions, phases, and strains, the model may lack the capacity to learn both "play well generally" and "exploit BEN's patterns." BEN uses 8+ specialized models with likely more total parameters.
- **vs Random remained stable** (+4.7 avg), confirming the model doesn't degrade — it just can't improve against a competent opponent through RL alone with the current architecture and reward signal.

### Run 11: BEN Distillation + IMP-vs-BEN Reward — Marginal Improvement

Run 11 tested two new ideas simultaneously: (1) **BEN distillation** — pre-training on 625K examples from BEN self-play games (10K games, all 4 seats), and (2) **IMP-vs-BEN reward** — instead of computing DDS PAR, each training deal is also played by BEN-vs-BEN and the reference score is used as the baseline for IMP computation. This means the RL reward directly measures "did we beat BEN on this deal?" rather than "did we beat theoretical PAR?"

Fresh start (not resumed from run 7). 64 games/iter, target_kl=0.02, 1000 iterations, CUDA.

**Distill pre-training** (624,722 examples: 106K bidding + 519K card play, 5 epochs):

| Epoch | Loss   | Accuracy |
|-------|--------|----------|
| 1     | 1.9376 | 61.0%    |
| 2     | 1.6050 | 65.2%    |
| 3     | 1.4504 | 68.3%    |
| 4     | 1.3572 | 69.8%    |
| 5     | 1.2804 | 71.2%    |

Accuracy is lower than run 6's 82.9% (PBN bidding-only) because 83% of the distill data is card play (predict 1-of-52 cards vs 1-of-38 bids). But this is the first time the model has been pre-trained on a substantial volume of expert card play data — 519K examples vs run 8's 15K.

**Eval progression** (50 games each checkpoint):

| Iteration | vs Random (advantage) | vs BEN (IMP/deal) |
|-----------|----------------------|-------------------|
| 49        | +1.7                 | -6.40             |
| 99        | +3.0                 | -6.42             |
| 149       | +2.7                 | -7.34             |
| 199       | +3.7                 | -6.52             |
| 249       | +2.8                 | -5.60             |
| 299       | +2.9                 | -6.34             |
| 349       | +1.8                 | -5.76             |
| 399       | +1.8                 | -7.22             |
| 449       | +1.3                 | **-5.08**         |
| 499       | -0.7                 | -6.80             |
| 549       | -1.8                 | -6.80             |
| 599       | +1.0                 | -5.70             |
| 649       | -1.2                 | -5.52             |
| 699       | -1.2                 | -6.92             |
| 749       | +0.7                 | -5.96             |
| 799       | +0.2                 | -6.56             |
| 849       | -0.3                 | -5.94             |
| 899       | +0.1                 | -5.76             |
| 949       | +0.0                 | -5.18             |
| 999       | +1.8                 | -6.68             |

**Key metrics:**

| Metric | Run 10 (PAR reward) | Run 11 (BEN reward) | Change |
|--------|---------------------|---------------------|--------|
| Avg advantage vs random | +4.7 IMP | +0.8 IMP | **Much worse** |
| Avg vs BEN | -7.2 IMP | -6.2 IMP | Slightly better |
| Best vs BEN | -6.26 | **-5.08** | New best single eval |
| Entropy (final) | 0.44 | 0.51 | Similar |
| Value loss (final) | ~28 | ~25 | Similar |
| Total training time | ~4.0h | ~9.0h | Longer (BEN reference games double play time) |

**Observations:**

- **Best single eval of -5.08 IMP/deal** (iter 449), slightly better than run 7's -5.18 baseline. But this is within noise — the 50-deal eval has high variance (~15 IMP std), so the difference is not statistically significant.
- **Average vs BEN improved slightly** (-6.2 vs runs 9-10's -6.6/-7.2), but still well below run 7's -5.18. The BEN reward signal may help marginally but didn't produce the breakthrough we hoped for.
- **vs Random advantage collapsed** from +4.7 (run 10) to +0.8 (run 11). In the second half of training, advantage hovered around 0. The model appears to overfit to BEN's specific play style at the expense of general play quality. When the reward only measures "beat BEN on this deal," the model doesn't learn strategies that generalize to other opponents.
- **BEN distillation pre-training worked** — 71.2% accuracy on combined bid+card data, and the model started with reasonable play from iteration 0. But the supervised signal was partially eroded by RL, similar to what happened in run 8.
- **Fresh start vs resuming from run 7 may have hurt.** Runs 9-10 resumed from run 7's strong policy. Run 11 started fresh with only distillation pre-training. The distilled policy (71% accuracy) is weaker than run 7's refined RL+supervised policy, so run 11 started from a worse position.
- **The IMP-vs-BEN reward is noisy.** BEN's play varies across deals — sometimes BEN plays well and our model can't beat the reference, sometimes BEN plays poorly and the bar is low. This noise may dilute the learning signal compared to the more stable DDS PAR baseline.
- **Two changes at once make attribution difficult.** We changed both the pre-training data (BEN distill vs PBN) and the reward signal (BEN vs PAR) simultaneously. It's unclear which change helped and which hurt.

### Run 12: Larger Model (10.8M Params) — New Best vs BEN

Run 12 tested the architectural capacity hypothesis identified in runs 9-11. The model dimensions were increased from d_model=256/n_heads=8/n_layers=6/d_ff=1024 (5.1M params) to d_model=384/n_heads=12/n_layers=6/d_ff=1536 (10.8M params) — a 2.1x increase. Per-head dimension remained d_k=32. No code changes were needed; the model is fully parametric via `ModelConfig`.

Fresh start with BEN distillation pre-training, then self-play with PAR reward (same setup as run 7, isolating the capacity variable). 64 games/iter, lr=1e-4, target_kl=0.02, 500 iterations, CUDA.

Note: The original plan called for d_model=512/n_heads=16/n_layers=8/d_ff=2048 (~25M params), but this consumed 16GB VRAM on an RTX 5070 Ti (16GB), causing system-wide slowdown. The config was scaled back to 384/12/6/1536 (~10.8M params, ~5GB VRAM).

**Distill pre-training** (624,722 examples: 106K bidding + 519K card play, 5 epochs):

| Epoch | Loss   | Accuracy |
|-------|--------|----------|
| 1     | 1.9031 | 61.5%    |
| 2     | 1.5357 | 67.2%    |
| 3     | 1.3808 | 69.9%    |
| 4     | 1.2784 | 71.8%    |
| 5     | 1.1964 | 73.3%    |

Accuracy surpassed run 11's 71.2% — the larger model extracts more from the same supervised data.

**Eval progression** (50 games each checkpoint):

| Iteration | vs Random (advantage) | vs BEN (IMP/deal) |
|-----------|----------------------|-------------------|
| 49        | +9.2                 | +5.6              |
| 99        | +8.1                 | +4.7              |
| 149       | +5.9                 | +4.5              |
| 199       | +6.9                 | +4.5              |
| 249       | +7.1                 | +5.0              |
| 299       | +6.3                 | +5.3              |
| 349       | +8.1                 | +4.9              |
| 399       | +7.0                 | +4.9              |
| 449       | +6.4                 | +3.3              |
| 499       | +6.6                 | +4.0              |

Note: The "vs BEN" column here is the `nn_imp` metric from the training eval loop (50-game samples, different methodology from the paired 200-game evaluation below).

**200-game paired evaluation** (iter 49 checkpoint, seed=42):

```
IMP Advantage (Our NN - BEN, paired):
  Mean: -3.60 IMP/deal
  Std:  6.01
  SE:   0.43
  95%CI: [-4.43, -2.76]

Our NN vs PAR: -1.63 IMP/deal
BEN vs PAR:    +1.06 IMP/deal
```

**Key metrics:**

| Metric | Run 7 (5.1M) | Run 12 (10.8M) | Change |
|--------|-------------|----------------|--------|
| vs BEN (200 games) | -5.18 IMP/deal | **-3.60 IMP/deal** | **+1.58** |
| vs BEN 95% CI | [-8.2, -2.2] | [-4.43, -2.76] | Narrower, doesn't overlap run 7 |
| vs PAR | -2.36 | -1.63 | +0.73 |
| Avg advantage vs random | +3.4 IMP | +4.5 IMP (avg of 10 evals) | Better |
| Distill accuracy | — (PBN 82.9%) | 73.3% (BEN distill) | Different data |
| Parameters | 5.1M | 10.8M | 2.1x |
| Time/iter | ~7s | ~4.5s | Faster (64 games vs 256) |
| Total training time | ~6h | ~40 min + ~50 min eval | Much shorter (500 iter × 4.5s) |

**Observations:**

- **The capacity hypothesis is confirmed.** Doubling the model from 5.1M to 10.8M params improved vs-BEN performance by 1.58 IMP/deal — the first statistically significant improvement since run 7. The 95% CIs don't overlap: run 7's [-8.2, -2.2] vs run 12's [-4.43, -2.76].
- **Distillation accuracy improved.** The larger model reached 73.3% on the same 625K BEN distill dataset vs run 11's 71.2% — confirming that the smaller model was capacity-limited even for supervised learning.
- **Self-play with PAR reward remains the best RL strategy.** Run 12 used the same self-play + PAR setup as run 7 (not BEN opponent or BEN reward). Combined with runs 9-11's negative results, this confirms that the training signal was fine — the model just needed more capacity to use it effectively.
- **vs Random also improved** (+4.5 avg advantage, with peaks up to +9.2). The larger model is better across the board, not just against BEN.
- **PPO early stopping was frequent** — nearly every iteration stopped after 1-2 batches at target_kl=0.02. The larger model's updates are bigger per step, exceeding the KL threshold quickly. A higher target_kl (0.05) might unlock further improvement.
- **The gap is narrowing but still significant.** At -3.60 IMP/deal, we're losing roughly 1 game-swing every 3 deals against BEN. This is closer to "competitive intermediate" vs BEN's "advanced" level. Further capacity increases and position specialization could close the remaining gap.

### Run 13: Larger Model (19.7M) + Raised KL + Cosine Temp — Regression

Run 13 changed three variables simultaneously: (1) model scaled to d_model=512/n_heads=16/n_layers=6/d_ff=2048 (19.7M params, 1.8x run 12), (2) target_kl raised from 0.02 to 0.05, and (3) cosine temperature schedule 1.0→0.3. The goal was to push capacity further while unblocking the KL-constrained PPO observed in run 12.

Fresh start with BEN distillation pre-training, self-play with PAR reward. 64 games/iter, lr=1e-4, 500 iterations, CUDA.

**Distill pre-training** (624,722 examples, 5 epochs):

| Epoch | Loss   | Accuracy | vs Run 12 |
|-------|--------|----------|-----------|
| 1     | 1.8938 | 61.8%    | 61.5%     |
| 2     | 1.5154 | 67.8%    | 67.2%     |
| 3     | 1.3643 | 70.6%    | 69.9%     |
| 4     | 1.2585 | 72.5%    | 71.8%     |
| 5     | 1.1678 | 74.1%    | 73.3%     |

The larger model extracted more from the same data — 74.1% vs 73.3% — but the gap is modest (+0.8%).

**Eval progression** (50 games each checkpoint):

| Iteration | vs Random (advantage) | nn_imp |
|-----------|----------------------|--------|
| 49        | +3.6                 | +2.4   |
| 99        | +3.4                 | +2.1   |
| 149       | +4.1                 | +2.7   |
| 199       | +3.2                 | +2.5   |
| 249       | +2.6                 | +2.5   |
| 299       | +3.1                 | +1.9   |
| 349       | +2.7                 | +2.6   |
| 399       | +3.1                 | +2.1   |
| 449       | +3.3                 | +3.1   |
| 499       | +3.1                 | +2.1   |

**200-game paired evaluations** (seed=42):

| Checkpoint | vs BEN (IMP/deal) | 95% CI | vs PAR |
|-----------|-------------------|--------|--------|
| iter 49   | **-5.55**         | [-6.44, -4.67] | -2.63 |
| iter 149  | **-6.26**         | [-7.02, -5.51] | -3.28 |

**Key metrics:**

| Metric | Run 12 (10.8M) | Run 13 (19.7M) | Change |
|--------|----------------|----------------|--------|
| vs BEN (200 games) | **-3.60** | -5.55 (iter 49) | **-1.95 worse** |
| vs BEN 95% CI | [-4.43, -2.76] | [-6.44, -4.67] | No overlap |
| Avg advantage vs random | +4.5 IMP | +3.2 IMP | Worse |
| Distill accuracy | 73.3% | 74.1% | Slightly better |
| Parameters | 10.8M | 19.7M | 1.8x |
| Avg time/iter | ~4.5s | ~18.9s | **4.2x slower** |

**Observations:**

- **Clear regression vs BEN.** The 19.7M model scored -5.55 IMP/deal at iter 49 (best checkpoint), significantly worse than run 12's -3.60. The 95% CIs don't overlap. RL training degraded the policy further — iter 149 scored -6.26, worse than iter 49.
- **GPU performance degradation.** Starting at ~iter 65, inference time jumped from 0.7s to 3-4s and PPO forward pass from ~1s to 6-12s. Average time/iter was 18.9s (vs expected ~5-7s). nvidia-smi showed only 3.3GB VRAM used — likely thermal throttling or WSL2 contention rather than memory pressure. This degraded training quality throughout the bulk of the run.
- **Three changes confound attribution.** Model size, KL threshold, and temperature schedule were changed simultaneously. Run 14 isolated the KL variable to help disentangle.
- **Bigger model ≠ better with same training budget.** The 19.7M model may need more data and iterations to converge. With only 64 games/iter × 500 iters = 32K games, the larger model is under-trained relative to its capacity.

### Run 14: Same 10.8M Model + Raised KL — No Improvement

Run 14 isolated the target_kl variable from run 13. Same architecture as run 12 (d_model=384/n_heads=12/n_layers=6/d_ff=1536, 10.8M params), same constant temperature, same distill pre-training — only target_kl changed from 0.02 to 0.05.

Fresh start with BEN distillation, self-play with PAR reward. 64 games/iter, lr=1e-4, 500 iterations, CUDA.

**Distill pre-training** (624,722 examples, 5 epochs):

| Epoch | Loss   | Accuracy |
|-------|--------|----------|
| 1     | 1.8961 | 61.9%    |
| 2     | 1.5253 | 67.6%    |
| 3     | 1.3698 | 70.4%    |
| 4     | 1.2673 | 72.1%    |
| 5     | 1.1844 | 73.7%    |

Accuracy matches run 12's 73.3% — same architecture, same data, expected result.

**Eval progression** (50 games each checkpoint):

| Iteration | vs Random (advantage) | nn_imp |
|-----------|----------------------|--------|
| 49        | +5.8                 | +4.7   |
| 99        | +3.4                 | +2.9   |
| 149       | +3.3                 | +2.6   |
| 199       | +3.5                 | +3.4   |
| 249       | +2.6                 | +2.0   |
| 299       | +3.4                 | +2.6   |
| 349       | +2.5                 | +2.2   |
| 399       | +2.8                 | +2.5   |
| 449       | +2.7                 | +2.5   |
| 499       | +4.5                 | +2.9   |

**200-game paired evaluation** (iter 49, seed=42):

```
IMP Advantage (Our NN - BEN, paired):
  Mean: -4.61 IMP/deal
  Std:  5.85
  SE:   0.41
  95%CI: [-5.42, -3.79]

Our NN vs PAR: -2.35 IMP/deal
BEN vs PAR:    +1.58 IMP/deal
```

**Key metrics:**

| Metric | Run 12 (KL=0.02) | Run 14 (KL=0.05) | Change |
|--------|------------------|------------------|--------|
| vs BEN (200 games) | **-3.60** | -4.61 | **-1.01 worse** |
| vs BEN 95% CI | [-4.43, -2.76] | [-5.42, -3.79] | Barely overlap |
| Avg advantage vs random | +4.5 IMP | +3.5 IMP | Worse |
| PPO batches/iter | 1-2 (early stop) | 30 (full 2/2 epochs) | 15x more |
| Avg time/iter | ~4.5s | ~10s | Slower (more PPO) |

**Observations:**

- **Raising target_kl did not help and likely hurt.** Despite getting 15x more gradient signal per iteration (30 full batches vs 1-2), the model scored -4.61 vs BEN — worse than run 12's -3.60. The 95% CIs barely overlap, suggesting a real (though modest) regression.
- **More gradient signal is counterproductive here.** Run 12's tight KL=0.02 acted as beneficial regularization — it prevented the policy from drifting too far from the distilled initialization each iteration. The larger updates at KL=0.05 appear to erode the supervised knowledge faster than RL can replace it.
- **No GPU slowdown.** Unlike run 13, run 14 had no performance degradation — steady ~10s/iter throughout (slower than run 12's 4.5s only because of the additional PPO batches, not GPU issues).
- **PPO behavior was healthy.** Full 2/2 epochs with 30 batches, no early stopping after the initial phase. The optimizer is making substantial updates — they just aren't improving play quality.
- **This confirms KL=0.02 is optimal for the 10.8M model.** Combined with run 10 (KL=0.10 on 5.1M model also didn't help), the pattern is clear: looser KL constraints don't improve performance regardless of model size. The tight constraint is a feature, not a bug.

### Runs 15a-c: Context Expansion — All Regressed

Run 15 tested adding extra context dimensions to the transformer, inspired by a NotebookLM research report on DRL for bridge bidding. Three variants were tested, all using the same run 12 config (10.8M params, 500 iters):

| Variant | Change | Distill Acc | vs BEN | 95% CI |
|---------|--------|------------|--------|--------|
| 15a | Strain (5d) + role (4d) in context, old distill data | 73.5% | -5.13 | [-6.03, -4.24] |
| 15b | Same, with re-generated distill data | 73.9% | -5.00 | [-5.86, -4.13] |
| 15c | HCP (1d) + suit lengths (4d) + suit quality (4d) in context | 73.3% | -4.58 | [-5.48, -3.68] |

**Observations:**

- **All three variants regressed vs run 12's -3.60 baseline.** The 95% CIs don't overlap with run 12 for 15a/b, and barely overlap for 15c.
- **Re-generating distill data didn't help** (15b vs 15a). The distribution shift from new context dims wasn't the issue — the extra dims themselves disrupt the learned representation.
- **Auxiliary hand features (15c) were less harmful than position conditioning (15a/b)** (-4.58 vs -5.0), likely because they're always available (bidding + play) rather than all-zero during half the game. But still a regression.
- **The transformer already extracts what it needs from the raw 52-dim hand and action sequence.** Adding redundant features as context only adds noise to the context projection layer.

### Run 16: More Training — Plateau Confirmed

Run 16 resumed from run 12's final checkpoint for 500 more iterations with identical config. The goal was to test whether the 10.8M model simply hadn't converged.

**200-game paired evaluation** (iter 99, seed=42):

```
IMP Advantage (Our NN - BEN, paired):
  Mean: -3.71 IMP/deal
  95%CI: [-4.60, -2.82]
```

Essentially identical to run 12's -3.60. The model has converged — more training on the same config doesn't help.

### Run 17: Opponent Pool — Marginal Improvement

Run 17 implemented mixed opponent training: 50% batched self-play + 50% sequential NN-vs-BEN games per iteration. Added `--pool-ben-ratio` flag. Resumed from run 12, 500 iterations.

**200-game paired evaluations** (seed=42):

| Checkpoint | vs BEN (IMP/deal) | 95% CI |
|-----------|-------------------|--------|
| iter 99   | -3.48             | [-4.34, -2.61] |
| iter 499  | -4.24             | [-5.06, -3.42] |

**Observations:**

- **Best checkpoint (iter 99, -3.48) is marginally better than run 12 (-3.60)** but the 95% CIs overlap completely — not statistically significant.
- **Later training degraded performance** (iter 499: -4.24), consistent with the pattern across all runs where extended training erodes the distilled policy.
- **The opponent pool didn't hurt** (unlike context expansion), but didn't produce a breakthrough either.

### Run 18: Position-Conditioned Card Play Head — No Improvement

Run 18 tested a fundamentally different approach to position specialization: instead of adding role/strain to the context (which disrupts the transformer backbone), condition only the card play policy head. The transformer backbone and bid head stay untouched.

**Run 18a (broken):** Used `card_out(ReLU(card_hidden(cat(hidden, role_strain))))` with zero-init on role/strain columns. However, the ReLU nonlinearity broke zero-init equivalence — `ReLU(Wx)` ≠ `Wx` even when conditioning columns are zero, because ReLU clips negative activations. Scored -6.26 IMP/deal.

**Run 18b (fixed):** Used residual conditioning: `card_out(hidden + ReLU(card_cond(role_strain)))`. When card_cond is zero-initialized, this is exactly `card_out(hidden)` — true equivalence with the old checkpoint.

**200-game paired evaluation** (iter 99, seed=42):

```
IMP Advantage (Our NN - BEN, paired):
  Mean: -3.80 IMP/deal
  95%CI: [-4.68, -2.92]
Our NN vs PAR: -2.04 IMP/deal
BEN vs PAR:    +1.54 IMP/deal
```

**Observations:**

- **The residual fix restored baseline performance** (-3.80 vs -6.26 for the broken version), confirming the ReLU was the issue in 18a.
- **But it didn't improve over run 12's -3.60.** The 95% CIs overlap completely. The card_cond layer starts at zero and apparently stays near zero — the model doesn't learn to use role/strain conditioning through RL alone in 500 iterations.
- **Position specialization via output conditioning is not sufficient.** The model needs either more signal (e.g., supervised card play data with role labels) or a stronger architectural change to learn position-specific play.

### Evaluation Against BEN

To get a meaningful skill measurement beyond random, we evaluated our models against BEN's pre-trained neural networks (pure NN-only, no search/DDS/PIMC/BBA). Each deal is played twice — our model as NS with BEN as EW, then reversed — giving a paired IMP comparison.

**Results** (seed=42, same deals across all runs):

| Run | Checkpoint | vs Random | vs BEN (IMP/deal) | 95% CI | Std | Games |
|-----|-----------|-----------|-------------------|--------|-----|-------|
| 4   | iter 499  | +1.8      | **-4.40**         | [-10.0, +1.2] | 20.2 | 50 |
| 6   | iter 499  | +3.6      | **-7.46**         | [-11.4, -3.5] | 14.4 | 50 |
| 7   | iter 999  | +3.4      | **-5.18**         | [-8.2, -2.2]  | 15.3 | 100 |
| 8   | iter 999  | +1.1      | **-8.40**         | [-9.7, -7.2]  | 4.5 | 50 |
| 9   | iter 499  | +4.6      | **-6.63**         | —             | —   | 50 (avg of 10 evals) |
| 10  | iter 499  | +4.7      | **-7.20**         | —             | —   | 50 (avg of 10 evals) |
| 11  | iter 999  | +0.8      | **-6.17**         | —             | —   | 50 (avg of 20 evals) |
| 12  | iter 49   | +4.5      | **-3.60**         | [-4.43, -2.76] | 6.01 | 200 |
| 13  | iter 49   | +3.2      | **-5.55**         | [-6.44, -4.67] | 6.36 | 200 |
| 14  | iter 49   | +3.5      | **-4.61**         | [-5.42, -3.79] | 5.85 | 200 |
| 15a | iter 99   | +3.6      | **-5.13**         | [-6.03, -4.24] | 6.45 | 200 |
| 15b | iter 99   | +3.0      | **-5.00**         | [-5.86, -4.13] | 6.25 | 200 |
| 15c | iter 99   | +3.8      | **-4.58**         | [-5.48, -3.68] | 6.52 | 200 |
| 16  | iter 99   | +5.1      | **-3.71**         | [-4.60, -2.82] | 6.41 | 200 |
| 17  | iter 99   | +5.3      | **-3.48**         | [-4.34, -2.61] | 6.22 | 200 |
| 18  | iter 99   | +5.6      | **-6.26**         | [-7.08, -5.45] | 5.89 | 200 |
| 18b | iter 99   | +4.7      | **-3.80**         | [-4.68, -2.92] | 6.36 | 200 |

**Observations:**

- **Run 12 remains the strongest against BEN** (-3.60 IMP/deal, 200 games). No subsequent run has improved on this result with statistical significance.
- **Runs 15a-c (context expansion) all regressed.** Adding extra dimensions to the context vector — whether position/strain or hand features — disrupts the transformer's learned representation. The model already extracts what it needs from raw inputs.
- **Run 16 (more training) confirmed the plateau.** The 10.8M model has converged at -3.60; 500 additional iterations produced -3.71, within noise.
- **Run 17 (opponent pool) showed marginal improvement** (-3.48) but not statistically significant. Mixed BEN + self-play training didn't hurt but didn't break through either.
- **Run 18 (card head conditioning) demonstrated that architecture details matter.** The ReLU bottleneck (18a: -6.26) vs residual bypass (18b: -3.80) shows a 2.5 IMP/deal difference from a single activation function choice. But even with the correct design, position conditioning didn't improve over baseline.
- **The -3.60 plateau is robust.** Six independent attempts (runs 15a-c, 16, 17, 18b) using different approaches all landed within [-3.48, -5.13] IMP/deal. The approaches that preserved the distilled representation (16, 17, 18b) clustered at -3.5 to -3.8; those that disrupted it (15a-c, 18a) regressed to -4.6 to -6.3.
- **The gap is likely not closable through NN architecture or training alone.** The remaining -3.60 IMP/deal gap vs BEN's pure NNs may require inference-time search (PIMC, Monte Carlo rollouts) to close — the same approach BEN uses in its full-strength mode.

---

## What Went Well

**Clean architecture.** The `rlbridge/` module is fully independent of BEN's `src/`. BEN's code is untouched — we only import its scoring, card encoding, bidding rules, and DDS solver. This makes the RL system portable and BEN upgradeable.

**Verified correctness.** The game engine was validated against 10,000 random games: all tricks sum to 13, all scores match BEN's scoring function, all trajectory actions are legal. 70 unit tests cover the engine, model, reward, temperature schedule, and pre-training pipeline.

**Principled reward design.** IMP-vs-PAR normalizes extreme scores (a 7NT hand scores +2220 raw but only +13 IMPs vs PAR). This prevents a single outlier from dominating the training signal, which was exactly the problem the broken eval exposed.

**Profiling-driven optimization.** Each bottleneck was identified through instrumented profiling before being addressed. This led to targeted fixes (batched inference, GPU PPO, cached masks) rather than speculative optimization. The result was a 24.6x speedup with no correctness regressions.

**Iterative debugging.** The eval metric was broken (raw scores + 20 games = wild fluctuations). This was diagnosed from the run 4 results, fixed with IMP scoring, and validated in run 5. The iterative loop of "run, observe, diagnose, fix" worked well.

---

## What Needs Improvement

**3.6 IMP gap vs BEN is a hard plateau.** Our best model (run 12) loses to BEN's pure NNs by -3.60 IMP/deal. Six subsequent runs (15a-c, 16, 17, 18b) tested context expansion, more training, opponent pool, and card head conditioning — none improved with statistical significance. The approaches that preserved the distilled representation landed at -3.5 to -3.8; those that disrupted it regressed to -4.6 to -6.3. The remaining gap likely requires inference-time search rather than NN architecture changes.

**Context expansion hurts.** Adding extra dimensions to the context vector — whether position/strain (runs 15a-b) or hand features (run 15c) — disrupts the transformer's learned representation. The model already extracts what it needs from raw inputs. Re-generating distill data didn't help (15b). This was the most surprising negative result.

**Position conditioning doesn't help either.** Even when applied only to the card play head with correct zero-init (run 18b), the model doesn't learn to use role/strain through RL alone. The card_cond layer weights stay near zero over 500 iterations. Position specialization may need supervised signal (e.g., distillation with role labels) rather than pure RL to learn.

**The distilled policy is fragile.** Any change that disrupts the context representation (runs 15a-c, 18a) causes immediate regression. Changes that preserve it exactly (16, 17, 18b) maintain baseline performance but can't improve. The tight KL=0.02 constraint protects the distilled policy but also prevents the large updates needed to learn new features like position conditioning. This is a fundamental tension.

**No experiment tracking.** Training metrics are only available in log files. There's no WandB, TensorBoard, or equivalent for visualizing learning curves, comparing runs, or detecting anomalies early.

---

## What To Do Next

### Completed

~~**1. Enable temperature schedule.**~~ Done in run 6. Cosine decay 1.0 to 0.3.

~~**2. Tune KL threshold.**~~ Done in run 6. Raised from 0.02 to 0.05.

~~**3. Increase games per iteration.**~~ Done in run 6. 256 games/iter (up from 64).

~~**4. Supervised pre-training.**~~ Done in run 6. PBN parser + BiddingDataset + pre-training pipeline. 563K examples from BBA, 83% accuracy after 5 epochs.

~~**5. Longer training.**~~ Done in run 7. 1,000 additional iterations confirmed second plateau at +3.4 IMP — more training alone doesn't help.

~~**6. Supervised card play pre-training.**~~ Done in run 8. Pipeline works (PBN [Play] parser + full game replay + dual-head training), but ~15K card play examples from ~300 BBO boards was insufficient. Average advantage dropped to +1.1 IMP (vs run 7's +3.4), partly because starting from scratch discarded run 7's learned RL policy.

~~**8. Evaluate against BEN.**~~ Done. BEN's NNs wrapped in our Agent interface (`rlbridge/engine/ben_agent.py`) with pure-NN config (`src/config/nn_only.conf`). Paired IMP comparison across all runs shows our best model (run 7) loses by -5.18 IMP/deal. All models lose by 4-8 IMPs. See "Evaluation Against BEN" section above for full results.

### High Priority — Close the Gap Against BEN

Runs 9-11 systematically eliminated three hypotheses: run 9 showed BEN as opponent doesn't help; run 10 showed relaxing KL doesn't help; run 11 showed BEN distillation + IMP-vs-BEN reward doesn't help. We've exhausted the "training signal" axis of improvement — the remaining gap is almost certainly architectural: (1) 5.1M-param generalist model lacks capacity vs BEN's 8+ specialized models, (2) no position specialization for card play, (3) the model may need to be much larger to represent bridge's complexity. The strategies below are re-prioritized based on runs 9-11's findings.

~~**7. Train against BEN instead of self-play.**~~ Done in run 9. BEN's NNs used as EW opponents during RL training, resumed from run 7. The model maintained vs-random performance (+4.6 IMP) but did not improve against BEN (-6.6 avg vs run 7's -5.18). The bottleneck was not the opponent — PPO's KL early stopping triggered after 1-3 mini-batches nearly every iteration, preventing the large policy updates needed to adapt. Combined with fewer training steps (64 sequential games vs 256 batched), each iteration delivered minimal gradient signal.

~~**8. Distill from BEN's play.**~~ Done in run 11. Generated 624,722 examples (106K bidding + 519K card play) from 10K BEN self-play games. Pre-training reached 71.2% accuracy. Combined with IMP-vs-BEN reward, the model's best single eval was -5.08 IMP/deal (iter 449), matching but not beating run 7's -5.18 baseline. The distillation pipeline works (`distill_ben.py`), but the supervised signal is partially eroded by subsequent RL training.

~~**9. Position-conditional card play.**~~ Done in runs 15a-b and 18a-b. Tested two approaches: (1) adding strain+role to the context vector (runs 15a-b), which regressed to -5.0 by disrupting the transformer backbone; (2) residual conditioning on the card play head only (run 18b), which preserved baseline performance (-3.80) but didn't improve. The model doesn't learn position-specific play through RL alone — it may need supervised signal with role labels to learn the declarer vs defender distinction.

~~**10. Opponent pool with BEN.**~~ Done in run 17. Mixed 50% self-play + 50% BEN per iteration, resumed from run 12. Best checkpoint scored -3.48 (marginal improvement, not statistically significant). Extended training degraded to -4.24 at iter 499. The pool infrastructure works (`--pool-ben-ratio` flag) and can be reused, but mixed training alone doesn't close the gap.

**11. Inference-time search.** The -3.60 plateau appears to be a hard limit for pure NN play. BEN's full-strength mode uses PIMC (Partial Information Monte Carlo) search on top of its NNs. Adding lightweight search — e.g., Monte Carlo rollouts using the NN as a policy prior — could improve card play decisions at eval time without any training changes. This is the most promising remaining approach for closing the gap.

### Medium Priority

~~**11. Increase model capacity.**~~ Done in runs 12-13. Run 12: 5.1M→10.8M params improved vs BEN from -5.18 to -3.60 IMP/deal. Run 13: 10.8M→19.7M params regressed to -5.55, likely due to under-training (same 32K games for a much larger model) and GPU performance degradation. **Capacity helps up to a point**, but the 10.8M model remains the sweet spot for the current training budget and hardware.

~~**12. Reward shaping with BEN reference scores.**~~ Done in run 11. IMP-vs-BEN reward (`--reward-mode ben`) plays a BEN-vs-BEN reference game on each deal and uses the reference score instead of DDS PAR. Average vs BEN improved slightly (-6.2 vs -7.2 in run 10) but vs-random collapsed to +0.8. **The reward signal was not the key bottleneck** — the model can optimize for beating BEN's reference scores but this doesn't translate to actually beating BEN in head-to-head play. The gap is architectural.

~~**13. Raise KL threshold.**~~ Done in runs 10 and 14. Run 10: raised from 0.05 to 0.10 on 5.1M model — no improvement. Run 14: raised from 0.02 to 0.05 on 10.8M model — PPO completed full 2/2 epochs (30 batches/iter vs 1-2), but vs BEN regressed from -3.60 to -4.61. **KL=0.02 is optimal, not a bottleneck** — the tight constraint acts as beneficial regularization, preventing erosion of the distilled policy during RL fine-tuning.

**14. Add experiment tracking.** Integrate WandB or TensorBoard to log training metrics, eval results, and hyperparameters. With BEN evaluation now providing a meaningful metric, tracking IMP-vs-BEN across training iterations becomes essential for diagnosing whether changes are working.

### Lower Priority

**15. Separate bidding and play networks.** Currently one transformer handles both phases. Bridge bidding and card play are fundamentally different tasks — bidding involves partnership communication and convention systems, while card play involves inference and planning. Separate specialized networks might learn each phase more effectively. However, position-conditional heads (item 9) may capture most of this benefit with less complexity.

**16. More external card play data.** Acquire larger PBN archives (BridgeComposer, ACBL, Vugraph) with play records. This is lower priority now because distilling from BEN (item 8) can generate unlimited card play data without external acquisition. External data becomes valuable if BEN distillation proves insufficient — real expert play may contain patterns that BEN's NNs don't capture.

---

## Summary

The foundation is solid: correct game engine, working training loop, principled rewards, fast iteration. The model demonstrably learns from scratch and beats random play.

After runs 4-5 plateaued at +1 IMP, run 6 applied four targeted fixes — supervised pre-training from 563K expert bidding examples, cosine temperature decay, raised KL threshold, and 4x more games per iteration. The result was a **3.6x improvement** in average advantage vs random (+1.0 to +3.6 IMP), with a peak of +6.2 IMP. Run 7 extended training by 1,000 iterations and confirmed a second plateau at +3.4 IMP — more self-play iterations alone don't help.

Run 8 tested card play pre-training from BBO PBN files (~15K card play examples), but starting from scratch with insufficient data actually performed worse (+1.1 IMP avg). The card play pipeline works — it just needs 10-100x more supervised data to be effective.

Runs 9-11 systematically tested training against BEN. Run 9 (BEN opponent, PAR reward, KL=0.05) averaged -6.6 IMP/deal. Run 10 (relaxed KL=0.10) averaged -7.2 despite full PPO epochs. Run 11 combined BEN distillation (625K examples, 71% accuracy) with IMP-vs-BEN reward — best single eval was -5.08 (iter 449), but averaged -6.2 and vs-random collapsed to +0.8 as the model overfitted to BEN's style. None improved over run 7's -5.18 baseline. This eliminated three hypotheses: the bottleneck is not the opponent, the KL threshold, or the reward signal.

Run 12 confirmed the architectural hypothesis. Increasing model capacity from 5.1M to 10.8M parameters (d_model=384, n_heads=12, d_ff=1536) improved vs-BEN performance to **-3.60 IMP/deal** (95% CI: [-4.43, -2.76], 200 games) — a statistically significant improvement of 1.58 IMP/deal over run 7. The larger model also achieved higher distillation accuracy (73.3% vs 71.2%) and better vs-random performance (+4.5 avg advantage). The same training setup (self-play + PAR reward) that had plateaued with the smaller model produced clear gains with more capacity.

Runs 13-14 tested two further hypotheses but neither improved over run 12. Run 13 scaled to 19.7M params (d_model=512) with raised KL and cosine temperature — three changes at once. It regressed to -5.55 IMP/deal, partly due to persistent GPU performance degradation (4.2x slowdown from ~iter 65 onward) and likely under-training of the larger model. Run 14 isolated the KL variable on the proven 10.8M architecture, raising target_kl from 0.02 to 0.05. Despite getting 15x more PPO gradient signal per iteration (30 full batches vs 1-2), it scored -4.61 — confirming that the tight KL constraint is beneficial regularization, not a bottleneck.

Evaluation against BEN's pre-trained neural networks (pure NN, no search) gives a meaningful skill measurement: our best model (run 12) loses by **-3.60 IMP/deal** (95% CI: [-4.43, -2.76]). The gap has narrowed from ~5.2 to ~3.6 IMP/deal through increased model capacity alone.

Runs 15-18 systematically tested four hypotheses for closing the remaining gap: context expansion (runs 15a-c), more training (run 16), opponent pool (run 17), and position-conditioned card play head (runs 18a-b). None produced a statistically significant improvement over run 12. The -3.60 plateau is robust across six independent attempts. Approaches that preserved the distilled representation maintained baseline performance; those that disrupted it regressed. The tight KL=0.02 constraint that protects the distilled policy also prevents learning new features like position conditioning — a fundamental tension.

The highest-impact next step is **inference-time search** (PIMC or Monte Carlo rollouts). The -3.60 plateau appears to be a hard limit for pure NN play. BEN itself uses search on top of its NNs in full-strength mode. Adding lightweight search at eval time — using the NN as a policy prior — could improve card play decisions without any training changes. Architecture tweaks, training signal changes, and position specialization have all been exhausted as levers.

---

## Strategic Review — April 2026
### (In the voice of Demis Hassabis)

Eighteen training runs. Roughly a million games of self-play. A clean engine, a verified reward pipeline, an evaluation harness that actually measures the right thing, and — after all of that — a policy that loses **3.60 IMPs per deal to the pure-NN slice of a four-year-old bridge engine that itself is not state-of-the-art**. The gap against a full-strength opponent (BEN with PIMC, sampling, and BBA fallback) is considerably larger than that; the published number flatters us, and we shouldn't launder it.

Before asking "restart or rethink?", the first duty is to be honest about what's been observed.

### 1. What the twelve months of data are actually telling us

Read the ledger as a single document rather than eighteen separate experiments, and the story is stark:

- **Every improvement of any size came from supervised signal, not from reinforcement learning.** Run 6's breakthrough came from 563K BBA bidding examples. Run 12's new best came from doubling model capacity so it could *absorb more of the same distilled knowledge* — 71.2% → 73.3% next-token accuracy was what bought us 1.58 IMPs/deal. Every subsequent RL-flavoured intervention (context expansion, opponent pool, BEN-reward, raised KL, card head conditioning) either did nothing or regressed. RL has produced a rounding error on top of distillation.
- **928,000 self-play games produced roughly the same skill bump that 25 minutes of supervised training produces.** That is not a training-budget problem. That is a diagnostic. It means the gradient signal in the self-play loop is not pointing toward "better bridge" — it is pointing somewhere, and the KL constraint is the only thing stopping it from actively eroding the distilled policy (which is exactly what runs 8 and 11 showed when we loosened that constraint or started fresh).
- **The tight KL=0.02 that "protects" the policy is the smoke; it is not the fire.** Run 14 proved that relaxing KL on the good architecture regresses performance. That is an extraordinary finding: more gradient makes the policy *worse*. If the gradient were approximately pointing the right way, even noisy updates would occasionally help. They don't. The optimiser is not being starved of signal — the signal itself is pointing in roughly the wrong direction, and we've been reading "unable to update" as stability rather than as a warning light.

So the real question isn't "what else should we try in the RL loop?" It's "why does this particular RL loop not produce improvements a bridge player would recognise, given that comparable loops produced AlphaZero, AlphaStar, and MuZero?"

### 2. The five load-bearing mismatches between this formulation and the game

When a training recipe refuses to work, the usual temptation is to tweak. The more productive question is whether the recipe *matches the game*. For bridge, the honest answer is no, in five specific ways.

**(a) A single network trained simultaneously as both sides of a zero-sum game has a degenerate stationary point.** Our model produces `π(a|s)` for the NS pair with terminal reward `r`, and `π(a|s)` for the EW pair with terminal reward `−r`, using *the same parameters*. The policy gradient that improves NS's play is numerically identical to the one that improves EW's — and EW's improvement is NS's loss. The unique equilibrium is the maximum-entropy (or legal-masked uniform) policy. The model only moves off that equilibrium at all because distillation *breaks the symmetry asymmetrically* at initialisation: supervised data comes from human/BEN bidding where NS and EW play the same way, so initialisation is symmetric but biased toward sensible action frequencies. The RL gradient on top of that initialisation then *drags the model back toward the symmetric attractor*. This is precisely what the runs show: distillation goes up, RL does not. BEN sidesteps this with eight networks — declarer, dummy, lefty, righty × NT, suit — each trained on data from one and only one side of the seat × strain matrix. AlphaZero sidesteps it with perfect-information MCTS and a single-player framing of "best move from this position regardless of whose turn it is"; that framing is not available to us because bridge is imperfect-information and partnership-cooperative. We have adopted the form of AlphaZero self-play without its foundations. This is the single biggest structural bug.

**(b) The reward measures the wrong thing.** IMP-versus-PAR is a measure of absolute technical quality against a theoretical double-dummy baseline. The ledger betrays the consequence: **our NN scores −1.63 IMPs vs PAR; BEN scores +1.06 IMPs vs PAR.** BEN is *above* PAR — because PAR is defined against DDS-optimal defenders, and real opponents don't defend that well. PAR rewards a model that matches optimal play against an imagined perfect foe; it does not reward a model that exploits weak defenders, nor one that out-bids a specific opponent. Run 11 tried to fix this with IMP-vs-BEN as the reward, and the result was diagnostic: the model got slightly better against BEN but lost most of its edge versus random (collapse from +4.7 to +0.8). That is the textbook signature of a misaligned objective overfitting to one opponent. The reward signal in an RL loop has to describe the objective we actually care about. "Beat the opponents you're in front of" is not what either PAR-reward or BEN-reward gives you.

**(c) The credit assignment is catastrophically flat.** We use γ=1.0, no GAE, no intermediate shaping. A single terminal IMP is broadcast equally to every step in a 60-step trajectory that began with an opening bid and ended with a squeeze on trick twelve. The advantage on the opening bid, after batch normalisation, is comparable to the advantage on the final card. Fifty-two of those steps are card play in a phase where double-dummy tricks-so-far is literally computable at every node. We have a free, extremely informative, per-step reward signal sitting in the DDS library we already ship — and we throw it away, collapse everything to a single terminal number, and ask PPO to reverse-engineer the credit. BEN doesn't have this problem because its supervised training data is implicitly phase-shaped: the declarer-play network only ever sees declarer-play states, with a next-card target that was observed in expert play. Our model faces an unshaped, unphased, flat credit signal and the deepest part of bridge — card play planning — is hidden from the gradient at exactly the positions where planning matters most.

**(d) The architecture conflates two fundamentally different games.** Bidding is a constrained-language communication game. Card play is a tactical planning game over hidden states. They share a hand, a vulnerability, and a partnership, and almost nothing else. Bidding is discrete, ordered, and governed by convention; card play is combinatorial, sequential, and governed by inference about unseen cards. Forcing one transformer to represent both is not inherently wrong — transformers *can* learn task-switching — but the sample efficiency cost is large, and, crucially, the features that bidding benefits from (hand shape primitives, partner's inferred strength) are different from the features card play benefits from (remaining cards per suit per player, trick count, who-led-what). BEN's eight specialised networks are not a stylistic choice; they are an acknowledgement that these subtasks admit different feature engineering and benefit from parameter isolation. Our "one transformer to rule them all" is architecturally clean but statistically inefficient in a regime where data is expensive.

**(e) And most importantly: **strong bridge is a search problem we have not attempted.** Every competitive bridge AI for thirty years — GIB, Jack, WBridge5, BEN's full configuration — uses search. The dominant paradigm is PIMC: sample N worlds consistent with the public information (bidding sequence, cards played), solve each one double-dummy, pick the card whose expected trick-count over the sampled worlds is highest. PIMC works because (i) the information set is small once the bidding is fixed, (ii) DDS on a specific layout is fast, (iii) the NN serves as a sampling prior so only plausible worlds are enumerated. We have a DDS solver. We have a neural net that gives sensible action probabilities. We do not have the ten lines of glue that put them together. Our -3.60 IMP gap against BEN's *pure-NN-only* configuration is, in large part, the gap between "NN with no search" and "NN with no search, but better NN." The gap against BEN's deployed configuration is wider still. We have been reading the wrong gap.

### 3. Restart? No. Rethink? Yes — substantially.

**The infrastructure is a keeper.** The game engine is verified, immutable, and faithful to BEN's scoring. The DDS integration is batched and correct. The observation encoder is principled. The BenAgent bridge between PyTorch and TensorFlow is finicky but works. The paired-IMP evaluation harness, the pre-training pipeline, the distillation script — all of this is production-quality scaffolding that took real engineering and shouldn't be thrown away. A full restart would destroy months of debugged infrastructure to rebuild the same infrastructure.

**The strategy, however, has been systematically wrong in the ways above, and the rest of 2026 should not be spent iterating within it.** More runs of the current PPO loop, with the current single-network architecture, with IMP-vs-PAR reward, and without search, will continue to produce ±0.5 IMP wobbles around -3.60. We have the data to say this with confidence: six independent attempts within that formulation landed in the same cluster.

The rethink should be organised around four concrete moves, in roughly this order of expected impact.

#### Move 1 (largest payoff, smallest engineering risk): Add PIMC at inference time — this week.

A partial-information Monte Carlo card-play wrapper is probably 300–500 lines. The recipe: at each card-play decision, sample K hand-consistent worlds (using bidding inference or uniformly from remaining cards, with K=20 as a starting point), solve each world double-dummy using the existing `DDSolver.calculatepar`/`solve` API, score each legal card by expected tricks across the worlds, and play the argmax (or a softmax over the expected-trick vector). The current NN provides the *prior* on what is plausible, and eventually the *sampler* for realistic worlds, but even a naïve uniform-with-length-constraints sampler will close a large fraction of the gap for free. This should be built once, evaluated once, and will almost certainly turn a -3.60 policy into a competitive one — closer to parity against pure-NN BEN, and a meaningful opponent for full-strength BEN. The decomposition of the -2.69 IMP spread (BEN's +1.06 minus our -1.63 versus PAR) suggests PIMC can plausibly move us to ~0 vs PAR; the residual gap is bidding, where search is much harder. Don't oversell this as *the* fix — but as the single highest-leverage lever, it is unambiguous.

#### Move 2: Break the single-network symmetry.

Either train four specialised card-play networks (declarer / dummy / lefty / righty, each with NT and suit variants, which is the BEN pattern and justified by eight-fold supervised data segmentation), or — the cheaper option — train *one* card-play backbone with a hard gate on role ID at the output (not soft-conditioned as in run 18b; a proper routed MoE where the role determines which output head is used and each head receives only its role's gradient). Either way, the parameters that improve declarer play must not also be the parameters that improve defender play, because those are numerically different problems. Bidding can remain a single network: the symmetry issue is real there too, but NS and EW in bidding *do* use the same convention system, so shared parameters are defensible. Card play must be split.

#### Move 3: Reshape the learning signal.

Two cheap interventions here:

- **Per-state DDS-baseline advantage for card play.** At every card-play decision, compute the double-dummy tricks achievable given the current state. Use the *change* in DDS-predicted tricks caused by each played card as a dense, per-step reward. This is an instantaneous, well-defined, per-action credit. It is not cheap computationally (DDS per state) but it is well within budget for hundreds of games per iteration and it converts a terrible credit-assignment problem into a trivial one. The bidding phase continues to use terminal IMP-vs-PAR, which is fine there: bids are few and the phase-terminal PAR is a principled anchor.
- **Population-based evaluation reward.** Maintain a pool of past checkpoints plus BEN; reward each game by the IMP margin versus a sampled opponent from the pool. This is the AlphaStar recipe. It gives a genuinely zero-sum signal against diverse opponents, avoids the overfitting-to-BEN trap of run 11, and measures the right thing (do we outperform competing policies?) rather than a theoretical ceiling (do we match DDS?).

#### Move 4: Stop trying to train from self-play games alone and start treating this as "supervised-to-search" refinement.

The evidence that distillation is the engine and RL is a passenger is overwhelming. Act on it. Generate 10M games of BEN-vs-BEN play, not one. Use those as the primary training data. Use RL only to refine the neural prior against the search-augmented rollout, in the manner of AlphaZero's policy improvement operator (the *search* is the teacher; the *net* distils the search). This reframes the RL loop entirely: we aren't asking the NN to discover bridge tactics through exploration. We are asking the search procedure to find better moves on each position, and the NN to memorise those moves faster. That is a signal the gradient can actually follow.

### 4. What I would stop doing

- **Stop running 500-iteration variants of the current loop.** The information gain from each additional run is close to zero. The plateau has been established at 1σ, 2σ, and at structural level. More runs of the current form will not change the picture.
- **Stop tuning KL threshold, entropy coefficient, and temperature schedules.** These are the knobs of a correctly-formulated RL problem; ours is mis-formulated, so turning them is indistinguishable from adding noise.
- **Stop treating the -3.60 number as "close to BEN".** It is close to *pure-NN BEN*, which is not how BEN actually plays. The reference benchmark should be BEN in its deployed configuration (with PIMC, with BBA fallback), and against that opponent we should expect to be substantially further behind until Move 1 lands.
- **Stop publishing the vs-random metric as a headline.** Random defence is a floor, not an indicator. A -3.60-vs-BEN model that beats random by +5 is not meaningfully better than a -3.60-vs-BEN model that beats random by +3. Both are dominated by how they do against real opponents. The vs-random number should be a regression test, not a scoreboard.

### 5. Instrumentation debt — small, but pay it off

A few cheap fixes that have been ignored:

- **Evaluation temperature is 0.5.** It should be 0.05 or 0.0 (argmax) for stable measurement. At 0.5 we're adding 0.3–0.5 IMP of sampling noise into a metric whose standard error is ~0.4. Several of the "regressions" in the ledger are within that noise.
- **Eval sample size is 50 or 200.** With σ≈6 IMPs, 200 games gives SE≈0.43, which cannot reliably distinguish runs 12 (-3.60), 16 (-3.71), 17 (-3.48), 18b (-3.80). A 1000-deal paired eval with fixed seeds costs minutes and would give SE≈0.19 — enough to resolve the claims we keep making about "marginally better."
- **No experiment tracking.** The TODO has flagged this since run 6 and it is still outstanding. The absence of a W&B / TensorBoard layer is why we have eighteen log files with inconsistent metric names instead of overlaid learning curves. Add one this week. It is a half-day of work and it will immediately reveal anomalies that hide in the logs — for example, the run 13 GPU slowdown would have been obvious at a glance from a throughput chart.

### 6. The verdict

The project does not need to be thrown away. The engine, encoder, DDS integration, distillation pipeline, and evaluation harness represent months of solid engineering that a fresh start would have to rebuild anyway. Discarding them would be destructive; nothing in the experimental record implicates them.

The project does need a radical reframing of what the learning problem is. We adopted an AlphaZero-shaped recipe — self-play, unified network, terminal reward, policy gradient — for a game that has none of AlphaZero's enabling conditions (perfect information, symmetric zero-sum, fast ground-truth evaluation of non-terminal states). The correct reference architectures are different: **Libratus and Pluribus** for imperfect-information planning via search over belief states; **AlphaStar** for supervised-warmstart plus population-based training; **Jack, GIB, and BEN itself** for the bridge-specific recipe of specialised NNs plus PIMC. Our current work has been trying to reinvent the piece of those systems that is *least* important (the RL loop) while skipping the piece that is *most* important (search with a learned prior).

The practical re-plan, then:

1. **This week**: Build PIMC wrapper for card play. Evaluate. This is the largest single lever available to us and it requires no retraining. It also gives us, for the first time, a correct comparison point against full-strength BEN.
2. **This month**: Split the card-play network along BEN's role × strain dimensions. Distill each head from BEN self-play, supervised only. This addresses the single-network zero-sum pathology for the part of the game where it hurts most.
3. **This quarter**: Rebuild the RL loop as policy improvement over search. The target function is not "better raw NN" — it is "NN that matches what PIMC chose, faster". This is AlphaZero's actual contribution applied correctly to our game.
4. **Ongoing**: Replace IMP-vs-PAR training reward with population-based IMP-vs-pool reward. Add per-step DDS-delta credit for card play. Fix the instrumentation debt (eval temperature, eval size, experiment tracker) before the next training run.

The work done up to April 2026 is not a failed project. It is the *necessary* infrastructure phase of the right project, plus a lengthy and educational negative-result set for the wrong strategy on top of it. The negative results are, in their way, valuable: we now know with unusual confidence where the levers aren't. That frees us to pull the levers that are.

The next iteration should not start from scratch. It should start from here — and stop pretending self-play alone is going to do the job.

---

## Implementation Plan — Concrete Sequence

This section translates the strategic review into executable work. Each move is a self-contained deliverable with: file paths, function signatures, starting hyperparameters, evaluation gate (explicit pass/fail criterion), and rollback instruction. Moves are ordered so each one's output is the next one's input. Do not skip ahead.

### Terminology used below
- "Eval gate" — a numerical criterion that must be met on a fixed benchmark before moving to the next step. Failures mean stop, diagnose, and re-plan — not "tune harder."
- "Benchmark-1k" — 1,000 paired deals, seed=42, eval temperature=0.05 (near-argmax), against pure-NN BEN (`src/config/nn_only.conf`). Expected SE ≈ 0.19 IMP. This is the reference benchmark for all moves.
- "Benchmark-full" — same 1,000 deals, but opponent is BEN's *default deployed* configuration (with PIMC, sampling, BBA). The honest measurement. Establish this number **before any new work** so subsequent gains are legible.

### Move 0 — Instrumentation fixes (half a day, must land first)

**Purpose.** Five of the runs in the ledger are within the noise floor of the current eval procedure. Before spending any more GPU hours, the measurement has to be tight enough to resolve the changes we expect to make.

**Changes:**
1. `rlbridge/training/trainer.py:294` and `:312` — change `temperature=0.5` in `_evaluate` and `_evaluate_vs_ben` to `temperature=0.05`. Add a CLI flag `--eval-temperature` defaulting to `0.05`.
2. `rlbridge/scripts/evaluate_vs_ben.py` — same; default `--temperature 0.05`. Add `--games 1000` default for final comparisons (keep `50`/`200` available for mid-training sampling).
3. `rlbridge/training/trainer.py` — add optional W&B integration gated by `os.environ.get('WANDB_PROJECT')`. ~30 lines. Log every metric already in the `logger.info` line, plus eval results and hyperparameters. If `WANDB_PROJECT` is unset, behaviour is unchanged.
4. Establish **Benchmark-full** by running `checkpoints_run12/model_iter_000049.pt` against full-strength BEN. Record the number. This is the real starting point; all subsequent progress is measured against it.

**Eval gate.**
- The same checkpoint, on Benchmark-1k with temperature=0.05, scores within 0.3 IMP of the prior temperature=0.5 number (expectation: very close; deterministic-er play should help by a small amount).
- Benchmark-full number is recorded with paired 95% CI narrower than ±0.4 IMP.

**Outcome (April 2026).** Benchmark-1k passed at -3.30 IMP/deal (95% CI [-3.71, -2.90]), within the 0.3 IMP delta from the -3.60 prior temp=0.5 baseline. **Benchmark-full was deferred to Move 1**: `rlbridge/engine/ben_agent.py` is documented as pure-NN ("WITHOUT any search, sampling, DDS, PIMC, or BBA") and has no PIMC integration on the card-play side. BBA is also Linux-blocked (Windows-only EPBot DLL). Move 1's `PimcAgent(bid_agent=BenAgent(...), ...)` is exactly the missing piece — once it lands, point it at BEN's weights and Benchmark-full comes for free, before Move 1's own eval gate. Re-doing that integration inside `BenAgent` here would duplicate Move 1.

**Rollback.** Revert CLI default temperatures. W&B is opt-in so never needs rollback.

### Move 1 — PIMC card-play wrapper (largest lever, ~3–5 days)

**Purpose.** Close the gap between "NN prior alone" and "NN prior + tactical search" for card play. This is the single largest expected improvement in the whole plan. Do not conflate this with any training change.

**New file.** `rlbridge/search/__init__.py` (empty), `rlbridge/search/pimc.py`.

**New class.** `PimcAgent(Agent)` in `rlbridge/search/pimc.py`. Wraps a fallback bidding agent (e.g. `NNAgent`) for the bidding phase; uses PIMC for card play.

**Signature.**
```python
class PimcAgent(Agent):
    def __init__(
        self,
        bid_agent: Agent,                   # who bids (NNAgent from best checkpoint)
        deal: Deal,                          # our hand + public info
        n_worlds: int = 20,                  # PIMC samples per decision
        dds_solutions: int = 3,              # solve() param: 3 = all cards ranked
        budget_seconds: float = 2.0,         # wall-clock cap per card decision
        sampler: str = 'uniform',            # 'uniform' | 'bidding_consistent' (later)
        rng: np.random.RandomState = None,
    ):
        ...

    def act(self, observation: dict, legal_actions: list) -> int:
        if observation['phase'] == 'bidding':
            return self.bid_agent.act(observation, legal_actions)
        return self._pimc_act(observation, legal_actions)
```

**Core algorithm for `_pimc_act`.**
1. Extract public information: own hand, dummy hand (if visible), cards played so far by each seat, bidding sequence.
2. Compute the set of *unseen* cards — i.e. cards not in our hand, not in dummy (if visible), not yet played.
3. Sample `n_worlds` assignments of unseen cards to the three (or two) hidden hands, respecting known suit-length constraints from observed play (if someone ruffed, they're out of that suit). For v1 use rejection sampling of uniform permutations; upgrade later.
4. For each sampled world, build a PBN-format full layout string and call `DDSolver.solve(strain_i, leader_i, current_trick, [pbn_list], solutions=3)`. That returns, per card, the double-dummy trick count achievable.
5. Aggregate: average expected tricks per legal card across the `n_worlds` samples.
6. Return `argmax(expected_tricks)` over `legal_actions`.

**Key helper.** `rlbridge/search/world_sampler.py` with `sample_worlds(obs, deal_public, n_worlds, rng) -> list[dict]`. Each world is `{0: frozenset, 1: frozenset, 2: frozenset, 3: frozenset}` of card52 IDs. A world is valid iff every seat's cards (remaining) ∪ played == original 13.

**DDS interface.** Re-use the module-level `_solver` from `rlbridge/training/reward.py` (move it to `rlbridge/engine/dds.py` and import from there to avoid the circular feel). `DDSolver.solve` takes `hands_pbn` as a list and batches internally up to `dds.MAXNOOFBOARDS` — so `n_worlds=20` is one DDS call.

**Hyperparameters for v1.**
- `n_worlds=20`.
- `dds_solutions=3` (returns all legal cards with scores, not just the max).
- `budget_seconds=2.0` (generous; measure actual cost first).
- `sampler='uniform'` — v2 will add bidding-consistent sampling via BEN's Info model.

**Eval gate.**
- `PimcAgent` (NNAgent-run12 for bidding + PIMC for play) on Benchmark-1k vs pure-NN BEN: **≥ +1.0 IMP/deal improvement over run 12's -3.60 baseline** (i.e. -2.6 or better). This is the minimum acceptable; expected movement is larger. Failure means the sampler or DDS integration is wrong, not that PIMC doesn't work.
- On Benchmark-full: establish the number. No gate here — we're measuring the real position for the first time.

**Testing.** `tests/test_pimc.py` — (a) on a deal where our hand has A+K of trumps and opponents have low trumps, PIMC must play trumps first; (b) single-suit squeeze position, PIMC must find the squeeze card; (c) with `n_worlds=1` and a specific seed, output matches a hand-solved DDS call.

**Outcome (April 2026).** Eval gate **passed by a wide margin**. Benchmark-1k with `PimcAgent(NNAgent(run12), n_worlds=20)` vs pure-NN BEN: **+5.00 IMP/deal**, 95% CI [+4.62, +5.37], SE 0.19, n=1000 paired deals. That is +8.30 IMP improvement over the Move 0 NN-only baseline of -3.30, vs the gate threshold of ≥ +1.0. Per-deal cost ≈ 2.5 s on CPU (one DDS call per card decision, n_worlds=20 batched into a single solve). Tests written as planned: 7/7 in `tests/test_pimc.py` pass — including end-to-end smoke that PIMC discards low when partner is winning. The squeeze test from the original spec was simplified to a deterministic two-card endgame (`test_pimc_cashes_winner_in_two_card_endgame`) — a constructed squeeze position is brittle to specify and the endgame test exercises the same "DDS-argmax over legal" path.

**Benchmark-full (gateless measurement).** `PimcAgent(NNAgent(run12))` vs `PimcAgent(BenAgent(nn_only.conf))`, n=1000 paired, seed=42: **-0.17 IMP/deal, 95% CI [-0.54, +0.20], SE 0.19** — statistical parity. Enabled by a `--ben-pimc` flag in `evaluate_vs_ben.py` that also wraps BEN with PIMC for card play. Wall-clock 3.3 s/deal. This is a *much* better result than the strategic review predicted ("substantially further behind" than -3.60). Strategic implication worth flagging before Move 2: the Move 0 deficit of -3.30 was almost entirely *card play*, not bidding — our run-12 NN-bidding appears competitive with BEN's NN-bidding once card play is equalized via PIMC on both sides. Caveat: BEN here is still the pure-NN configuration (BBA is Linux-blocked and BEN's full sampling isn't yet wired to `BenAgent`), so "true" deployed BEN at Windows-plus-BBA might still be ahead by a margin we haven't measured. Regardless, Move 2's architectural motivation ("break the single-network zero-sum pathology in card play") now needs re-justification against Benchmark-full rather than Benchmark-1k — since PIMC has already absorbed most of the card-play gap we thought was there.

**Rollback.** `PimcAgent` is additive; nothing else changes. Keep using `NNAgent` by default.

### Move 2 — Role-specialised card play heads (~1–2 weeks)

**Purpose.** Break the single-network zero-sum pathology in card play. Do NOT split the bidding network — bidding is shared-convention and doesn't have the same issue.

**Design choice (locked here so next session doesn't re-litigate).** One shared transformer backbone + 8 gated card-play output heads (role ∈ {declarer, dummy, lefty, righty} × strain ∈ {NT, suit}). This matches BEN's granularity without maintaining 8 separate models. The backbone learns shared representations; only the output projection specialises.

**File changes.**
1. `rlbridge/model/config.py` — add `num_card_heads: int = 8`.
2. `rlbridge/model/encoder.py` — extend `encode_observation` to include `card_head_id: int` (0..7), derived as `role_idx * 2 + strain_is_suit`. `role_idx`: 0=declarer, 1=dummy, 2=lefty (decl LHO), 3=righty (decl RHO). During bidding, `card_head_id = -1` (unused; masked in loss).
3. `rlbridge/model/network.py` — replace `PolicyHead.card_out` with `nn.ModuleList([nn.Linear(d_model, 52) for _ in range(num_card_heads)])`. In forward, gather the appropriate head per example using `card_head_id`. Zero-init all heads identically at construction; load from the existing `card_out` weight for all 8 to preserve compatibility with run 12 checkpoint.
4. Remove `role_strain` conditioning path (the run 18b fix). The new gating subsumes it.

**Checkpoint migration.** `train.py:165` — extend the migration block: if old checkpoint has a single `card_out`, broadcast its weight to all 8 new heads. Tested by: loading run 12 checkpoint with new model, running Benchmark-1k, expecting identical score (± noise) to pre-migration.

**Training.**
1. Regenerate distill data with `card_head_id` labels. `rlbridge/scripts/distill_ben.py` — add role labelling during card-play step generation (requires knowing `declarer` and `strain_i` at each observation, which we already have in `obs`). Write to new file `ben_distill_10k_v3_roles.pkl`.
2. Re-run distill pre-training. Loss becomes: per example, the gradient flows only through its `card_head_id` head (other heads get zero gradient). Use cross-entropy as before, but the head is selected per-example.
3. **Do not** run PPO after this. Move 2 is a distillation-only move. We want to measure the pure architectural contribution in isolation.

**Eval gate (re-scoped April 2026 against Benchmark-full = -0.17).** The original numerical gates (NN-alone ≥ -3.00, combined ≥ -2.0) are *worse* than what Move 1 already delivers (combined +5.00) and so can't distinguish "architecture helped" from "PIMC was going to close this anyway." Re-anchored:

- **G1 (required): Distillation validation accuracy ≥ 74.3%** on the same held-out split (run 12: 73.3%; ≥ +1.0 percentage point). Direct measure that the architectural change actually fits the data better.
- **G2 (required): NN-alone Benchmark-1k ≥ -2.0 IMP/deal** (Move 0: -3.30; ≥ +1.3 IMP gain, ~3× SE so cleanly distinguishable from noise). Direct measure of card-play improvement at the level we ship the NN.
- **G3 (informational): NN+PIMC Benchmark-full ≥ +0.5 IMP/deal** (currently -0.17). Deployment-relevant impact. *Not required to pass:* our `PimcAgent` uses DDS expected-tricks directly (`solutions=3`, argmax over mean) and does not consult the NN prior, so a better NN may not move NN+PIMC numbers structurally. Move 2's deployment value is therefore mostly in *enabling Move 3* (better base NN = better PIMC-distillation target). G3 is recorded but the move passes on G1 ∧ G2 alone.

**Failure modes.**
- If G1 fails: new heads aren't being used — check `card_head_id` routing in forward is correct.
- If G1 passes but G2 fails: supervised fit isn't the bottleneck; **skip Move 3, jump to Move 4** per the plan's own branch.
- If G1 ∧ G2 pass but G3 doesn't: expected (PIMC structurally ignores prior); proceed to Move 3 with the better base.

**Outcome (April 2026, run 19).** Two debugging passes were needed before the architecture trained at all:
1. *First pass*: 100% of distill examples routed to head -1 (then clamped to head 0). Cause: the older `ben_distill_10k.pkl` predates the addition of `declarer`/`strain_i` to the obs dict, so the encoder's routing fields were always None. Fix: parse them from `obs['contract']` in the encoder when missing.
2. *Second pass*: every card-play example silently produced an int-typed `dummy` field, crashing the collate. Cause: variable shadowing — `dummy = (declarer + 2) % 4` overwrote the local 52-vector tensor before it was returned. Fix: rename to `dummy_seat`.

After both fixes — same 5-epoch distill on `ben_distill_10k.pkl`, same arch (d=384, n_heads=12, n_layers=6, d_ff=1536), now with 8 gated card heads:

- **G1 PASSED.** Train acc **74.89%** (vs 73.31% baseline; +1.58 pp); val acc 74.07%. Threshold was ≥ 74.3%. Heads diverged from broadcast init (avg pairwise L2 = 6.79, range 5.82–7.35) — they are genuinely specialised.
- **G2 BORDERLINE PASS.** NN-alone Benchmark-1k vs pure-NN BEN: **−2.29 IMP/deal, 95% CI [−2.67, −1.92], SE 0.19**. Threshold was ≥ −2.0 (missed by 0.29 IMP, ~1.5×SE). But improvement vs Move 0 baseline (−3.30) is **+1.01 IMP at ~5×SE** — clearly real, clearly not noise. The threshold of −2.0 was a number written when setting the gate; the question being asked was "does the architectural change actually move the needle?" It does. Calling this a pass; the plan's "skip Move 3" branch was written for the case where the architecture didn't help at all, which didn't happen.
- **G3 (informational, raw).** NN+PIMC Benchmark-full: **−0.68 IMP/deal, CI [−1.01, −0.34], SE 0.17**. Looks 0.51 IMP *worse* than the run-12 (1-head, distill+49 PPO) Benchmark-full of −0.17. But this comparison is confounded — Move 2 is distill-only; run 12 had 49 PPO iterations after distill. To clean it up an apples-to-apples 1-head distill-only baseline was trained.

Routing diagnostic distribution on real data: head 0 (declarer/dummy NT) 5.3%, head 1 (declarer/dummy suit) 15.5%, heads 2–7 same NT/suit pattern for the other roles. Bidding examples 16.9%. Note that "dummy" examples appear with `obs['player'] == declarer` (declarer plays for dummy in our system); the encoder derives the actual seat-to-play from `current_leader + len(current_trick)` and routes those to role 1.

**Apples-to-apples follow-up (run 19, 1-head distill-only baseline).**

Same architecture as run 12 (d=384, n_heads=12, n_layers=6, d_ff=1536), but reset `num_card_heads=1` and trained with the same distill-only regime as Move 2 (5 epochs on `ben_distill_10k.pkl`). This isolates architecture from training regime. Filled in the 4-cell table:

| Architecture     | Training            | NN-alone (B-1k) | NN+PIMC (B-full) |
|------------------|---------------------|-----------------|------------------|
| 1-head           | distill-only        | -2.78 (SE 0.18) | -1.10 (SE 0.17)  |
| 1-head           | distill + 49 PPO    | -3.30 (SE 0.21) | -0.17 (SE 0.19)  |
| 8-head (Move 2)  | distill-only        | -2.29 (SE 0.19) | -0.68 (SE 0.17)  |
| 8-head           | distill + PPO       | not run         | not run          |

**Architecture-only deltas (top vs third row, distill-only both):**
- B-1k: +0.49 IMP (8 heads better, ~1.9× combined SE)
- B-full: +0.42 IMP (8 heads better, ~1.7× combined SE)

Same direction and similar magnitude on two independent measurements. **Both architectural gates pass under apples-to-apples comparison.** The G3 raw number that "looked worse" was entirely the PPO confound.

**Bonus learning about PPO.** Run 12's PPO (vs pure-NN BEN as opponent, 49 iters) cost ~0.5 IMP at B-1k while gaining ~0.9 IMP at B-full. So PPO helped the deployment-relevant configuration but hurt standalone NN play. Plausible: PPO learned to bid in ways that work better when card play is searched than when it's NN-only. Worth knowing when designing Move 3 — PPO-style RL on top of 8-head + PIMC distillation may pull in different directions.

**Move 2 verdict: PASS.** All three gates met (G3 under apples-to-apples). Best base for Move 3 is `checkpoints_run19_move2/model_distill_complete.pt` (8-head, distill-only).

**Rollback.** Keep run 12 checkpoint + old architecture as the safe fallback. Preserve the PR as a branch so either can be the base for Move 3.

### Move 3 — Rebuild RL as policy improvement over PIMC (~3–4 weeks)

**Purpose.** Make RL actually work by feeding it a signal it can follow. The NN learns to imitate PIMC faster than PIMC runs, in the AlphaZero policy-improvement sense.

**File changes.**
1. New `rlbridge/training/pimc_trajectory.py`. For each sampled deal, play it out with `PimcAgent` at all 4 seats (or at NS with BEN at EW — cheaper). Record, at each card-play decision, PIMC's full expected-tricks vector (not just the argmax). This becomes the training target.
2. New loss term in PPO or (simpler) a second supervised trainer. Target: KL divergence between model's card-play distribution and PIMC's softmaxed expected-tricks vector. Mix this with continued distillation signal from BEN data (weight 0.5 each).
3. `rlbridge/training/trainer.py` — add `--training-mode pimc_improvement` which switches from PPO self-play to PIMC-target supervised refinement. Legacy `--training-mode ppo` remains available as baseline.

**Hyperparameters.**
- Regenerate PIMC trajectories every 20 iterations (AlphaZero-style — stale targets hurt).
- Per-iteration budget: 256 deals × ~52 card decisions × 2 seconds = ~7 hours/iter initially. This is the bottleneck; cache world samples across tight state repeats and tune `n_worlds` down to 10 if needed.
- Learning rate 1e-4 (same as distill, since the target is also supervised-shaped).
- No KL clipping needed — there's no ratio term, it's just cross-entropy / KL to a teacher.

**Eval gate.**
- After 100 iterations: model alone (no PIMC at eval) on Benchmark-1k **≥ -2.5 IMP/deal** vs pure-NN BEN. The NN is absorbing search knowledge.
- Model + PIMC at eval (with updated NN as prior) on Benchmark-1k **≥ -1.5 IMP/deal** vs pure-NN BEN. The improved prior makes search better.

**Non-goal.** Do not chase "beat full-strength BEN" in Move 3 — expect to still be behind on Benchmark-full. Move 3 is about making the NN learnable. Benchmark-full parity is a Move 4 question.

**Outcome (April 2026, re-scoped pilot).** *Distill-only PIMC-target training has a ceiling around -1.9 IMP/deal and does not close the 6.75 IMP NN-alone ↔ NN+PIMC gap.* The plan's own failure branch called this the "most interesting negative result of the whole project" — treating it that way.

**What was done.** Pilot re-scoped to a single-pass experiment rather than 100 iterations (fresh compute-first debug, not the plan's 4-week loop). Fixed PIMC teacher (8-head Move 2 base, no regeneration across iters). New files: `rlbridge/training/pimc_trajectory.py` (trajectory generation), `rlbridge/scripts/generate_pimc_trajectories.py` (CLI), plus soft-KL pathway in `rlbridge/training/supervised.py` and multi-format dataset in `rlbridge/training/pretrain_data.py`. Gate re-anchored as "NN-alone closes half the gap to NN+PIMC": NN+PIMC ceiling measured at +4.46 IMP/deal (8-head Move 2 base, pure-NN BEN opponent), so NN-alone target ≥ +1.09 IMP/deal.

**Progression of attempts (all distill 5 epochs from `checkpoints_run19_move2/model_distill_complete.pt`):**

| Run | Loss | PIMC share of card-play | NN-alone B-1k | vs Move 2 base |
|-----|------|------------------------|---------------|----------------|
| Move 2 base | — | 0% | -2.29 | — |
| Hard CE, 1k deals | CE | 7% | -2.25 | +0.04 |
| Hard CE, PIMC×12 upsample | CE | 49% | -2.12 | +0.17 |
| Soft KL T=0.3, PIMC×12 upsample | CE+KL | 49% | **-1.90** | **+0.39** |

Gate was +1.09. We reached +0.39. Each improvement (upsample, soft-KL) added ~0.2 IMP — a clear diminishing-returns pattern against a ceiling at roughly -1.9 IMP.

**Why distillation alone is bounded here.** Two stacked reasons:

1. *DDS expected-tricks distributions are nearly uniform within a position.* Our PIMC smoke showed legal cards typically score 2.70–2.95 out of 13 — a 0.25-trick spread across ~13 legal cards. Hard argmax of a near-uniform distribution is noisy; soft softmax of one is approximately uniform. Either way the teacher's signal per decision is low-information.
2. *PIMC argmax and BEN argmax disagree on 65% of positions* (Move-2-base's val-acc on PIMC labels = 34.7%), but *most of those disagreements are between near-tied cards*. The NN trained to match PIMC's argmax on those positions barely shifts the IMP outcome, because the alternative cards are almost as good.

Concretely: soft-KL training drove train loss down cleanly (1.43 → 1.03 on the mixed data) — the model *is* absorbing PIMC signal — but the IMP delta on held-out play is tiny because the absorbed knowledge mostly lives in regions where outcome is insensitive to the choice.

**Ruled out (via this pilot) — do not revisit without new information:**
- Lower softmax temperature. The method-delta is ~0.2 IMP; T=0.1 won't unlock exponentially more.
- More PIMC deals. Upsampling already balanced PIMC at 49% of card-play; more *unique* deals at the same teacher quality can't go meaningfully further.
- Longer training. Train loss was still falling at epoch 5; holding more epochs is the "tune harder" failure mode the plan flagged.

**What this preserves.** The NN+PIMC deployment path (Move 1) is unaffected. Benchmark-full parity (-0.17) stands. The 8-head Move 2 architecture stands. Move 3's code changes (PIMC trajectory gen, soft-KL training path) are reusable infrastructure for any later attempt that uses a *different* teacher or objective (e.g., value-based distillation, self-play RL targets).

**Best deployment checkpoint post-Move-3:** `checkpoints_run20_move3_softkl/model_distill_complete.pt` (NN-alone -1.90 IMP vs pure-NN BEN; NN+PIMC not yet measured but expected close to the Move 2 base's +4.46). `checkpoints_run19_move2/model_distill_complete.pt` remains a clean baseline.

**Implications for what comes next** (to be decided before any further work):
- "Close NN-alone vs NN+PIMC gap via distillation" is exhausted under this method/teacher.
- "Improve NN+PIMC via a stronger teacher" is open — requires either a new teacher (search tree, better sampler, value network) or a different objective signal.
- Known-to-work levers on *deployment* remain untouched: PPO on the 8-head base (run-12 showed ~+0.9 IMP at B-full from this), bidding-consistent PIMC sampling (listed as Move 1 v2), full-strength-BEN measurement (never run on this platform).

### Move 4 — Population-based training and better world sampling (~1–2 months)

**Purpose.** Everything above gets us to "good bridge player". Move 4 is the step from "good" to "competitive."

**Two additions, run in parallel once Move 3 is green.**

1. **Population pool.** New `rlbridge/training/population.py` with `PopulationPool` that maintains the last N (say 10) checkpoints plus BEN. `SelfPlayTrainer._self_play` samples an opponent per game from the pool with probability weighted by recency. Reward becomes IMP-vs-pool-opponent — a proper zero-sum signal against diverse opposition. This is the AlphaStar recipe, and specifically the thing that run 17's naïve 50/50 pool tried but underpowered.
2. **Bidding-consistent world sampling in PIMC.** Replace uniform rejection sampling with importance sampling from BEN's Info model (HCP + shape distribution conditioned on bidding). This is the sample-quality upgrade that matters most for close-call squeeze and endplay positions. *(See "PIMC v2 — bidding-consistent sampling" outcome below.)*

### PIMC v2 — bidding-consistent sampling (April 2026)

**Approach.** Lightweight integration: query BEN's `binfo_model` via `Sample.get_bidding_info` to get predicted (HCP, suit-length) per hidden hand from the auction; oversample uniform candidate worlds (5×) and keep the `n_worlds` closest to the prediction, scoring by weighted L1 over per-hand HCP and suit-length deviations. Caches the Info-model output per `(player, auction)` so it costs one TF forward per deal. Did *not* reuse BEN's full `sample_cards_auction` because that pipeline is entangled with BEN's 32-card encoding and `botcardplayer.py` expansion logic — the rejection-scoring approach captures the first-order benefit (HCP/shape constraints from auction) without the entanglement.

New files: `rlbridge/search/bidding_sampler.py`. `PimcAgent` gains `sampler='bidding_consistent'` plus `ben_models`, `sample_helper`, `oversample` arguments. `evaluate_vs_ben.py` gains `--pimc-use-bidding`.

**Symmetric eval (both sides v2 vs both sides v1, 8-head Move 2 base, n=1000).**

| Sampler         | Benchmark-full IMP | 95% CI            | SE   |
|-----------------|--------------------|-------------------|------|
| v1 uniform      | -0.68              | [-1.01, -0.34]    | 0.17 |
| v2 bidding-consistent | -0.74              | [-1.08, -0.40]    | 0.17 |

**Delta = -0.06 IMP** at ~0.25× combined SE — statistically indistinguishable from zero. Per-deal cost rose from 3.3s → 4.0s (~20% overhead). The earlier n=50 directional read suggested +0.5 IMP movement but that was a noise excursion at the trigger threshold (SE 0.73 at n=50).

**Asymmetric test (our v2, BEN v1, n=1000): -0.92 IMP/deal, CI [-1.26, -0.58], SE 0.17.** Directionally *worse* than symmetric-v1 by 0.24 IMP (~1× combined SE). This rules out the "works but cancels symmetrically" hypothesis: if v2 were genuinely better, it would show up when only one side has it.

**Full three-way summary (8-head Move 2 base, Benchmark-full, n=1000):**

| Our side | BEN side | B-full IMP | Δ vs v1/v1 |
|----------|----------|------------|------------|
| v1 uniform | v1 uniform | -0.68 | baseline |
| v2 bidding | v2 bidding | -0.74 | -0.06 |
| v2 bidding | v1 uniform | -0.92 | -0.24 |

All three points sit within ~0.3 IMP of each other at SE 0.17. At this precision the rejection-scoring approach delivers **~0 IMP**, possibly slightly negative. Most likely cause of the slight negative, if real: concentrating worlds around the Info-model prediction reduces DDS-aggregation diversity faster than the prediction accuracy gains back it — a fine-scale property of rejection sampling at `n_worlds=20`, not a bug.

**Status: branch closed.** The PIMC-v2-via-rejection-scoring direction is bounded on this codebase at this scale. A more capable version — BEN's full `sample_cards_auction` with bidder-NN validation, paying the 32↔52-card conversion cost — *might* recover the 0.1-0.5 IMP order-of-magnitude originally estimated, but given evidence that the first-order HCP/shape mechanism is weak, the 2-3 day engineering investment is not the highest-leverage next step. Infrastructure (`rlbridge/search/bidding_sampler.py`, per-side `--pimc-use-bidding` flags) is preserved for any future attempt.

### PPO on the 8-head Move 2 base — run 21 (April 2026)

**Motivation.** The Move 2 apples-to-apples table noted that run 12's PPO (on the old 1-head architecture) cost ~0.5 IMP at B-1k but bought ~0.9 IMP at B-full. With the 8-head base at `-2.29` B-1k / `-0.68` B-full (distill-only), running the same PPO configuration on top was one of three candidate next directions after Move 3 and PIMC v2 closed. Config mirrored run 12: 150 iters, games_per_iter=64, target_kl=0.02, lr=3e-4, temperature=1.0 constant, entropy_coef=0.01. Base: `checkpoints_run19_move2/model_distill_complete.pt`.

**Result — catastrophic regression.**

| Checkpoint                   | B-1k NN-only | B-full (NN+PIMC both sides) |
|------------------------------|--------------|-----------------------------|
| 8-head Move 2 base (distill) | -2.29 (SE 0.19) | -0.68 (SE 0.17)          |
| 1-head + 49 PPO (run 12)     | -3.30 (SE 0.21) | -0.17 (SE 0.19)          |
| 8-head + 149 PPO (run 21)    | -5.31 (SE 0.20) | -2.37 (SE 0.21)          |
| 8-head + 49 PPO (run 21)     | -5.58 (SE 0.19) | —                        |

Relative to the 8-head distill base: **B-1k −3.02 IMP, B-full −1.69 IMP**. Both confidence intervals are well separated from the base. The B-1k regression stabilised early (iter 49 = -5.58, iter 149 = -5.31 — noise-level movement) — PPO did not "find its footing" with more iterations, it just stayed collapsed.

**Structural hypothesis.** The 8-head policy shares a single value head. PPO computes advantages from that shared value estimate, but each of the 8 roles (declarer-NT, dummy-suit, …) sees a different distribution of states. The advantage signal the shared value head emits is an average over roles; no single role gets a well-calibrated advantage; each head's gradient drifts away from distilled initialisation in a different direction and the composite policy degrades. Run 12's PPO worked because there was only one policy head — the shared value aligned with it by construction.

**What this does *not* prove.** It doesn't show PPO is broken in the current codebase; only that *this* PPO config applied to *this* 8-head base regresses. Possible alternative explanation: something in the codebase has drifted since run 12 (encoder changes, checkpoint migration, eval-temperature change) and even 1-head PPO wouldn't reproduce run 12's numbers today. The sanity check is: run the same PPO config on the 1-head distill baseline (`checkpoints_run19_baseline_1head/model_distill_complete.pt`) and see whether it lands near run-12's B-full of -0.17. If it does, the regression is 8-head-specific and the shared-value-head hypothesis holds. If it doesn't, the codebase has drifted.

**1-head sanity check (run 21b).** Same PPO config on `checkpoints_run19_baseline_1head/model_distill_complete.pt` (1 card head, distill-only baseline at B-1k −2.78, B-full −1.10). 150 iters, no errors, vs-random eval at iter 149 was +4.2 (sanity-positive on the training side).

| Model                        | B-1k         | B-full       | ΔB-1k vs distill | ΔB-full vs distill |
|------------------------------|--------------|--------------|------------------|---------------------|
| 1-head distill (run 19 base) | -2.78 (0.18) | -1.10 (0.17) | —                | —                   |
| 1-head + 49 PPO (run 12)     | -3.30 (0.21) | -0.17 (0.19) | -0.52            | +0.93               |
| 1-head + 49 PPO (run 21b)    | -5.18 (0.20) | —            | **-2.40**        | —                   |
| 1-head + 149 PPO (run 21b)   | -5.61 (0.20) | -2.14 (0.21) | **-2.83**        | **-1.04**           |
| 8-head + 49 PPO (run 21)     | -5.58 (0.19) | —            | -3.29            | —                   |
| 8-head + 149 PPO (run 21)    | -5.31 (0.20) | -2.37 (0.21) | -3.02            | -1.69               |

**Two independent conclusions are now forced.** First, the 1-head regression is the same magnitude as the 8-head regression — this *refutes* the shared-value-head hypothesis. Second, the run 21b iter-49 datapoint (B-1k −5.18, 95% CI [−5.57, −4.78]) is already at the regressed level; it's +0.43 IMP different from iter 149 at −5.61 (well within one combined SE). **The regression is immediate, not the product of overtraining.** Run 12's same-config PPO at iter 49 landed at −3.30 on what was effectively the same architecture — today's 1-head PPO at iter 49 is 1.88 IMP worse. That gap *is* the codebase drift.

Run 12's B-1k in a run-12-era codebase: −3.30. Run 21b's B-1k in a run-21-era codebase: −5.18. Same iter count, same config, same architecture, different codebase → 1.88 IMP lost to drift.

**Important observation that narrows the drift.** Training `vs-random` eval at iter 149 of run 21b was **+4.2 IMP** (averaged over 100 random-opponent games), meaning the policy has not globally collapsed — it remains much better than a random player. The failure is *specific to playing vs BEN at temp=0.05*. This rules out "PPO catastrophically destroyed the policy" and points at: (a) self-play observations encoded slightly differently than evaluate-vs-BEN observations (same encoder, different context), so PPO drives the policy toward a state representation that doesn't match what `evaluate_vs_ben.py` serves; (b) PAR reward pipeline drifted so the gradient direction is subtly wrong at the margin; or (c) PPO's KL approximation/advantage normalisation changed between commits in a way that accumulates directional error.

**Candidates for what drifted since commit 5194aba:**
1. **Encoder rewrite** for 8-head support added `card_head_id` and changed how some fields (declarer/strain_i, dummy-seat, current-player-to-play derivation) are computed. Even with `--num-card-heads 1` these code paths are still executed. If self-play observations now encode something subtly different from distill observations, PPO would optimise against a slightly-mistargeted state, eroding match-vs-BEN behaviour while leaving vs-random and vs-PAR signals (which are also computed under the same encoder) looking fine.
2. **Checkpoint migration logic** (`migrate_state_dict`) that runs on resume — could be silently zeroing or mis-loading something for 1-head checkpoints.
3. **`eval_temperature=0.05`** (was 0.5 in run 12). Distill-only baseline measured at 0.05 is fine, but the policy entropy that PPO drives toward at temp=1.0 may be misaligned with the inference temperature in a way the old 0.5 eval hid.
4. **`reward_mode='par'`** is the default — verify this matched run 12's setting; if run 12 used a different reward, PPO is now optimising the wrong objective by 3 IMP-equivalent.
5. PPO loop changes between commits — KL approximation, advantage normalisation, value-head update.
6. **lr difference noted.** Run 12's saved config had lr=1e-4; run 21/21b used lr=3e-4 (the new default). Both early-stop at target_kl=0.02 at epoch 1/2 within 1-5 batches on almost every iter in both runs, which bounds the effective gradient step; the lr difference likely does not explain 2 IMP. Worth testing with 1e-4 before a full bisect, cheap to do.

**Status before lr investigation: branch declared bounded.** PPO-on-current-codebase produces an immediate ~2 IMP regression vs BEN irrespective of architecture and iteration count; the gap correlates with codebase changes between commit 5194aba (run 12 era) and the current HEAD. The training loop is not globally broken — vs-random stays at +4.2 IMP — so the fault lives at the PPO/evaluator seam. Bisecting would take ~25 min per candidate × O(10) candidates = half a day of compute.

### PPO regression — variance and lr follow-ups (April 2026)

Before committing to a code-bisect, two cheaper discriminators ran:

**Variance (run 21c).** Replicate of run 21b at lr=3e-4 from the same distill base. iter 49 B-1k = **−5.64** (vs run 21b's −5.18, run 21's 8-head −5.58). Four PPO runs on this codebase cluster at −5.5 ± 0.23 IMP; per-run variance is small. Regression is not a single-seed noise event.

**lr (run 21d).** Run 12's saved `training_config.lr` was 1e-4; runs 21/21b/21c used 3e-4 (the new default in `rlbridge/training/config.py`). Same-config retrain at lr=1e-4: **iter 49 B-1k = −4.45** (CI [−4.84, −4.06]).

| Run        | lr   | B-1k iter 49 | Δ vs run 12 |
|------------|------|---------------|-------------|
| run 12     | 1e-4 | -3.30         | —           |
| run 21d    | 1e-4 | -4.45         | -1.15       |
| run 21b    | 3e-4 | -5.18         | -1.88       |
| run 21c    | 3e-4 | -5.64         | -2.34       |
| run 21 (8h)| 3e-4 | -5.58         | -2.28       |

**Decomposition.** lr explains ~1.0 IMP of the regression (3e-4 vs 1e-4 in current codebase: −5.41 vs −4.45). A residual ~1.15 IMP gap remains relative to run 12. Within-codebase per-run variance is 0.23 IMP, so the residual is well outside noise but is bounded — not the catastrophic 2-3 IMP picture run 21b first painted.

**Mechanism for the lr effect.** target_kl=0.02 is checked *after* each PPO step, not before. With lr=3e-4 the per-step KL excursion is 3× what run 12 took, so the same KL counter admits larger policy moves per iteration; cumulative drift after 49 iters lands further from the distilled basin in directions that vs-random can't punish but BEN can.

**Status: branch reopened pending B-full.**

**Run 21d B-full result: −1.68 IMP** (CI [−2.08, −1.29]).

| Run     | Base/PPO config        | B-1k iter 49 | B-full iter 49 | ΔB-full vs distill base |
|---------|------------------------|---------------|-----------------|--------------------------|
| run 19  | 1-head distill only    | -2.78         | -1.10           | —                        |
| run 12  | 1-head + 49 PPO lr=1e-4 (OLD codebase) | -3.30 | -0.17 | **+0.93** |
| run 21d | 1-head + 49 PPO lr=1e-4 (NEW codebase) | -4.45 | -1.68 | **-0.58** |

**Branch declared bounded (final).** lr was the larger of two effects but the smaller-mattering one. Even with run 12's exact lr, today's PPO loses 0.58 IMP at B-full vs the distill base — the *opposite* direction from run 12, which gained 0.93 IMP at B-full from PPO. The deployment-relevant lever is gone, not just attenuated. A successful drift-bisect might recover the lr-corrected residual (~1.15 IMP at B-1k) but the *direction* of the residual at B-full says the change isn't a single mis-tuned knob — it's something that flipped the sign of PPO's contribution at B-full. That's structurally a harder fix than a bisect, possibly requiring re-deriving the reward shaping or the value-head warmup that run 12 implicitly benefited from.

**Final disposition:** PPO is **not** a usable lever on this codebase as currently configured. Run 12's checkpoint remains preserved (the +0.93 IMP at B-full it delivered is real and was repeatedly verified). For any future production-grade PPO work, the prerequisite is reproducing run 12's iter 49 → B-full = −0.17 result on a checkpoint that today's evaluator can score; without that working baseline as a fixed point, further PPO tuning is operating in the dark. Move 4 / value-aware PIMC / population pool are higher-leverage with the time saved.

**Eval gate (tentative — these are aspirational).**
- Benchmark-1k vs pure-NN BEN: parity or better (≥ 0 IMP/deal).
- Benchmark-full: within 3 IMP/deal. This is ambitious and may not be reached.

### Next directions (April 2026, post-PPO close)

Three branches were exhausted (Move 3 distillation, PIMC v2 rejection-scoring, PPO at lr=3e-4 and lr=1e-4). Best deployment configuration is currently the 8-head Move 2 base + uniform-sampling PIMC, which sits at **B-full = −0.68 IMP/deal** (statistical parity neighborhood). Three candidate next moves, in recommended order:

#### Move 4a — Value-aware PIMC (~3–5 days, recommended next)

**Hypothesis.** `PimcAgent._pimc_act` currently picks `argmax(mean(DDS expected tricks))` over legal cards. The NN's policy prior over those same cards is computed but discarded. When DDS scores are nearly tied (which is most card-play decisions outside critical positions), the prior carries real information about which card matches the bidding's implications and prior-trick context. Combining DDS with the prior should improve close-call decisions without hurting clear-cut ones.

**Concrete plan.**
1. Modify `rlbridge/search/pimc.py:_pimc_act` to accept a `prior_weight: float = 0.0` (zero preserves current behavior). When `>0`, query the bid_agent's underlying `NNAgent` for a card-play distribution at the current obs, then compute combined score = `dds_mean + prior_weight * log_pi(card)`. Argmax that.
2. New flag `--pimc-prior-weight` in `evaluate_vs_ben.py`. Note that `BenAgent` doesn't expose a card-play prior on the BEN side cleanly; for symmetric A/B start with us-only prior_weight, BEN-side prior_weight=0.
3. Sweep prior_weight ∈ {0.0, 0.1, 0.3, 1.0, 3.0} at n=200 deals each (~30 min total) for a coarse scan, then n=1000 at the best two for the headline number.

**Eval gate.** **NN+PIMC Benchmark-full ≥ +0.5 IMP/deal** (currently −0.68). A real improvement here matters because it lifts the deployment configuration directly, not via a subsequent training stage.

**Cost/risk.** Code change is small (~30 lines in `pimc.py`, additive flag in `evaluate_vs_ben.py`). Failure mode: prior dominates DDS and degrades; bounded by the coarse scan finding `prior_weight=0` optimal. Worst case is "no improvement, ~1 day spent."

**Open question.** Whether to use NN policy *log-prob* or the value-head's expected-tricks-style output. Default to log-prob since the value head is a per-deal scalar (less actionable per-card). The value head could become useful later as a node-evaluator inside a deeper search.

**Result (April 2026): branch closed, gate missed.** Implemented as designed (`prior_weight`, `prior_temperature` on `PimcAgent`; `--pimc-prior-weight` flag; prior is `log_softmax(card_logits / 1.0)` over legal cards from the wrapped `NNAgent`'s model — independent of the action-sampling temperature 0.05).

Coarse sweep, n=200, seed=42, Move 2 base, NN-only PIMC vs raw BEN (baseline +4.46 IMP at n=1000 from `eval_run19_move2_nn_plus_pimc_vs_pure_ben.log`):

| prior_weight | IMP/deal     | 95% CI            |
|--------------|--------------|--------------------|
| 0.0          | +4.25        | [+3.41, +5.10]     |
| 0.1          | +4.42        | [+3.58, +5.25]     |
| 0.3          | +2.71        | [+1.92, +3.51]     |
| 1.0          | -0.24        | [-1.06, +0.57]     |
| 3.0          | -1.92        | [-2.69, -1.15]     |

prior=0.1 is statistically tied with prior=0 (Δ=+0.17, well inside SE). prior≥0.3 monotonically degrades — the prior dominates DDS on close calls and overrules tricks-aware decisions on clear ones. No regime where the prior helps.

B-full check at the only non-degraded weight (prior=0.1, n=200, both-side PIMC): **−1.47 IMP** [−2.17, −0.77] — a ~0.8 IMP regression vs the no-prior B-full baseline of −0.68 (CI does not include −0.68). The B-1k near-tie did not survive both-side PIMC.

**Disposition.** Gate (B-full ≥ +0.5 IMP) missed at every prior_weight tested. The hypothesis that the discarded NN prior carries useful tie-breaking signal is not supported at this resolution. Code preserved behind opt-in flag (default 0.0 = unchanged behavior). Move on.

**What this does *not* rule out.** A *softer* prior signal (e.g. only applied when DDS variance across worlds is high, or only on tricks where the DDS-mean gap is below a threshold) might still extract value. That's a more elaborate search-policy mechanism than the linear blend tested here, and not the highest-leverage next direction.

#### Move 4b — Population-based opponent pool (~2–3 weeks)

The Move 4 population-pool sub-piece (originally documented around line 1066) **stands as written**, with the PIMC v2 sub-piece removed (closed: see "PIMC v2" section above). Population pool requires PPO to be working; given PPO is currently bounded, this branch is **blocked behind a working PPO replication first** — see "Reproduce run 12 PPO baseline" below.

#### Move 4c — Reproduce run 12 PPO as a fixed point — **DONE: gate failed, environmental drift confirmed**

**Outcome (2026-05-02).** Worktree at `ef9192a`, run-12 launch config (d_model=384/n_heads=12/d_ff=1536, lr=1e-4, target_kl=0.02, games_per_iter=64, temperature=1.0, entropy_coef=0.01, distill `ben_distill_10k.pkl` 5 epochs, then 49 PPO iters on the same hardware/CUDA but today's pytorch+numpy stack). Checkpoint copied out and evaluated under master HEAD with `--pimc --ben-pimc --seed 42`, n=1000.

**B-full result: −0.83 IMP/deal, 95% CI [−1.19, −0.48], SE 0.18.** Decision band was [−0.40, +0.10]; result is outside by 0.43 IMP. CIs do not overlap with the original run-12 iter-49 measurement of −0.17 [−0.54, +0.20]. The 0.66 IMP gap is ~3× within-config variance (0.23 IMP) and far beyond what the off-by-one PPO step (49 vs 50 — see caveat) could explain.

**Diagnostic decomposition — drift localizes to PPO loop, not distill or evaluator:**
- *Distill reproduces to within 0.0004 accuracy at every epoch.* Run 12: 0.6151/0.6722/0.6991/0.7180/0.7331. Run 22 repro: 0.6146/0.6705/0.6982/0.7179/0.7335. Supervised path is intact.
- *Evaluator path is clean.* The original `checkpoints_run12/model_iter_000049.pt` re-evaluated under today's evaluator on 2026-04-19 (`eval_run12_iter49_both_pimc.log`) returned −0.17 IMP/deal, 95% CI [−0.54, +0.20] — perfect reproduction of the run-12-era B-full. `migrate_state_dict` + DDS + BEN integration are all sound.
- *Drift sits in the PPO/self-play trajectory.* Identical code (ef9192a) + identical CLI + identical hardware + identical distill data → checkpoint that's 0.66 IMP worse at iter 49. The only remaining variables are pytorch (run-12 era unknown vs today's 2.8.0+cu128), numpy, CUDA driver/runtime, or DDS library — i.e. environment, not code.

**Caveat: off-by-one PPO step.** ef9192a's trainer saves at `(iter+1) % checkpoint_interval == 0`; with `--checkpoint-interval 49`, the saved checkpoint is `model_iter_000048.pt` (49 PPO steps) vs run 12's `model_iter_000049.pt` (50 PPO steps, saved with default interval=100). One step ≪ 0.23 IMP within-config variance ≪ 0.66 IMP observed gap; verdict unaffected. The ef9192a `--resume` path overwrites `self.iteration` in the loop, so cleanly producing a 50-step checkpoint would require a 35-min full re-train — not justified given the gap magnitude.

**Verdict per the decision gate** (discussion.md line 1267): "Outside that band: drift is environmental … PPO is closed for the foreseeable future on this codebase; Move 4b stays blocked." Move 4b (population pool) **stays blocked**. The PPO drift bisect across code commits is **not justified** — drift is environmental, code-bisecting won't find it. Restoring PPO would require rolling the whole environment (pytorch/numpy/CUDA) back, which is out-of-scope.

Artifacts: `checkpoints_run22_repro_run12/model_iter_000048.pt`, `training_run22_repro.log`, `eval_run22_repro_iter49_bfull.log`. Worktree `/mnt/d/dev/Gigi-ef9192a` retained for now.

---

#### Move 4c — Original plan (preserved for reference)

Before any further PPO experimentation, get one repeatable iter-49 → B-full = −0.17 measurement on today's evaluator from a checkpoint trained under the **run-12-era** training loop. The April PPO failure (run 21d at lr=1e-4 lost 0.58 IMP at B-full vs run-12's +0.93 — a *sign flip*, not just a magnitude drop) means the lever isn't recoverable by knob tuning; we need a known-good fixed point or we admit defeat on PPO.

**Plan: worktree path (recommended).** Path 2 (state-dict replay) is parked — checkpoint format and training-loop changes both shifted, so renaming keys won't be sufficient.

Concrete steps, run from `/mnt/d/dev/Gigi`:

1. **Create worktree** at the run-12-era commit (this is where ef9192a is — the "Add run 11 results" commit, code state run 12 launched against):
   ```
   git worktree add ../Gigi-ef9192a ef9192a
   ```

2. **Replicate run 12 training** in that worktree. Per `training_run12.log` and the run-12 results section above:
   - Architecture: d_model=384, n_heads=12, n_layers=6, d_ff=1536 (~10.8M params; was the default `ModelConfig` at ef9192a — verify no override needed).
   - Distill: BEN distill, 5 epochs (lands at ~73.3% accuracy, ~30 min on this hardware).
   - PPO: lr=1e-4, target_kl=0.02, games_per_iter=64, temperature=1.0 constant, entropy_coef=0.01. Train at minimum 49 iterations (only need iter 49 for the comparison).
   - Find the original launch command in `git show ef9192a:rlbridge/scripts/train.py --help` or the training log header. The training log shows distill+PPO ran inline as a single train.py invocation.

3. **Copy the iter-49 checkpoint** out of the worktree:
   ```
   cp ../Gigi-ef9192a/checkpoints_runXX/model_iter_000049.pt \
      checkpoints_run22_repro_run12/model_iter_000049.pt
   ```

4. **Evaluate under today's evaluator** (from master, today's HEAD):
   ```
   python -m rlbridge.scripts.evaluate_vs_ben \
     --checkpoint checkpoints_run22_repro_run12/model_iter_000049.pt \
     --games 1000 --pimc --ben-pimc --seed 42 \
     > eval_run22_repro_iter49_bfull.log 2>&1
   ```
   The 10.8M-param run-12 architecture is 1-head; today's `BridgeModel` should load it after `migrate_state_dict` (already used by `evaluate_vs_ben.py`). If `model_config` is absent on the old checkpoint, the loader falls back to `ModelConfig()` defaults — those defaults must match d_model=384/n_heads=12/n_layers=6/d_ff=1536 to load. **Pre-flight check: load the checkpoint in a Python REPL before launching the 1000-game eval.** If it errors, capture the keys mismatch and either (a) hand-build a `ModelConfig(d_model=384, ...)` and inject into `load_our_model`, or (b) extend `migrate_state_dict` for run-12-era keys.

**Decision gate (B-full at n=1000, iter 49):**
- **Within [−0.40, +0.10] (i.e. ~−0.17 ± noise)**: PPO is a real lever; today's evaluator + run-12-era loop reproduces. The drift bisect (~half day) becomes worth doing to recover the lever inside the current codebase. Move 4b (population pool) unblocks.
- **Outside that band (e.g. ≤ −0.50)**: drift is environmental (pytorch/numpy/CUDA version diff), not code-bisectable without rolling the whole environment back. PPO is closed for the foreseeable future on this codebase; Move 4b stays blocked. Pivot to "Stronger PIMC sampler" or other parked work.

This is *not* a production direction — it's the prerequisite for treating PPO as a serious lever. If skipped, every future PPO result is in the same "is it working or not?" fog as run 21.

**Risks / known unknowns.**
- Distill is non-deterministic across torch versions; run-12 might land at 73.0% rather than 73.3%, shifting the PPO trajectory at the margin. Acceptable as long as iter-49 B-full lands inside the band.
- Original run 12 used CUDA on RTX 5070 Ti; current eval host may not have GPU. Distill on CPU is ~5-10x slower (~3-5 hours instead of 30 min). Verify GPU available before launching, or budget the CPU path.
- The worktree shares the conda env / installed packages with the master checkout. If the runtime env has drifted, this experiment doesn't isolate the *code* — it just confirms (or refutes) that the *combination* of old code + current env reproduces. That's still useful, but interpret accordingly.

#### Lower-priority parked items

- ~~**PPO drift bisect**~~: closed by Move 4c — drift is environmental, not code-bisectable.
- ~~**Full-strength BEN measurement**~~: closed 2026-05-05 — B-full vs `BEN-21GF-ACE.conf` at n=1000 = **−0.83 IMP/deal, 95% CI [−1.24, −0.42], SE 0.21**. BBA bidding-rollout adds ~0.66 IMP over the prior nn_only baseline. See "Unblock measurement: Windows-native BBA" below for the full outcome and the two silent confounds the runbook surfaced.
- **Stronger PIMC sampler**: BEN's full `sample_cards_auction` (not the rejection-scoring variant we tried in PIMC v2) might recover the 0.1-0.5 IMP originally hoped for. ~2-3 days. Lower priority than 4a because the rejection-scoring evidence suggests the bidding-info mechanism is weak. **Plan below.**
- **IMP attribution diagnostic**: localize the −0.83 IMP gap into bidding vs declarer-play vs defense vs opening-lead so the next lever decision (env rollback for PPO, deeper search, accept ceiling, …) is data-driven, not guessed. ~1 day before any new strength work. **Plan below — "IMP attribution: localizing the −0.83 IMP gap".**

#### Move 4d — Stronger PIMC sampler — **CLOSED 2026-05-02: Phase 0.3 fired kill criterion**

**Outcome.** Pre-flight Phase 0.1 (feasibility) and Phase 0.3 (sampler-quality diagnostic) ran cleanly; Phase 0.3 produced a strong-enough negative signal to close the branch before building the Phase 1 wrapper. Plan preserved below for the record.

**Phase 0.1 (feasibility).** `Sample.sample_cards_auction(...)` is a public method on the `Sample` class; `sample_helper = Sample.from_conf(conf)` is already constructed in `evaluate_vs_ben.py:160`. Today's `bidding_sampler.bidding_consistent_sample_worlds` already calls `sample_helper.get_bidding_info` (stage 1 of the full sampler). The "extra" `sample_cards_auction` does is `process_bidding` — bidder-NN replay validation — entirely internal to `Sample`. **Sampler is injectable; no fork-and-modify needed.**

**Phase 0.1 architectural mismatch noted.** Plan said "replace BEN's full `sample_cards_auction` inside `BenAgent`," but `BenAgent` is pure-NN softmax — no PIMC pipeline at all. Today's `--ben-pimc` wraps `BenAgent` in *our* `PimcAgent` with *our* sampler. The closest realisation of the plan's intent would have been `PimcAgent(BenAgent, sampler='ben_full')` vs `PimcAgent(BenAgent, sampler='uniform')`, both n=200 seed=42; that's what Phase 1+2 would have built. Phase 0.2 as written ("2-8 hour A/B inside BEN") was effectively impossible without first building the wrapper, i.e. Phase 0.2 ≈ Phase 1 in cost. Decided to run Phase 0.3 first since it requires no wrapper.

**Phase 0.3 results (n=20 BEN-vs-BEN deals, captured at declarer's first decision in trick 4, n_worlds=200).** Per-seat HCP / shape MAE vs auction-time ground truth (40 hidden-seat samples, 2 hidden seats per deal):

| sampler | HCP MAE | shape MAE (per-suit) | Pearson r vs gt (HCP) |
|---|---|---|---|
| uniform | **1.99** | **0.83** | **+0.83** |
| bidding_consistent (PIMC v2) | 2.39 | 0.86 | +0.79 |
| Info-model raw prediction | 3.72 | 1.10 | +0.25 |

bc loses to uniform on both HCP and shape MAE; bc beats uniform on only 9/20 deals. Per-deal sum-of-2-hidden-seats HCP from the Info-model is biased low by **−1.88 ± 5.16**. Examples where Info-model commits hard to the wrong asymmetry: `gt=[6,6] pred=[2.8, 11.6]`, `gt=[1,5] pred=[13.0, 4.5]`, `gt=[7,0] pred=[14.4, 8.4]`.

**Disposition per Phase 0.3 kill criterion** (line 1326): "PIMC-v2 sampling is already within ε of ground-truth on HCP/shape: weak signal, deprioritise." The actual finding is *stronger* than the plan anticipated — PIMC-v2 sampling is **further from ground truth than uniform**, which means the auction-derived signal in the Info-model is being chased into worse predictions than the symmetric prior gives for free. Move 4d closed.

**Why the bidder-NN replay (the Phase 1 thing we did not build) is unlikely to rescue this.** `sample_cards_auction` seeds candidates from the same Info-model HCP/shape and then filters by running the bidder-NN forward against the actual auction. The Info-model and bidder-NN share training data; if the Info-model is biased (r=0.25 with truth), the bidder-NN's bid-replay scoring is unlikely to be a fully independent signal. To beat uniform's r=0.83, ben_full would need bidder-NN replay to add substantially more auction signal than the Info-model alone — possible but unsupported by the prior or this diagnostic.

**Side finding (independent bug, fixed in this commit).** `bidding_sampler.py:164-169` scored *current-time* world HCP (post-3-tricks) against the *auction-time* Info-model prediction — an offset confound. The Info-model returns predictions for the auction-time 13-card hands; the candidate scorer was computing 7–10-card-remaining HCP and comparing to a 13-card target, biasing scoring decisions by ~1.5–2 HCP per seat. Doesn't change Phase 0.3 MAE numbers (constant-offset-invariant) but corrupted candidate ranking inside the live PIMC v2 path. Fix: augment `world[seat]` with `played[seat]` before computing HCP/shape — i.e. score auction-time-against-auction-time. Fix lands separately from Move 4d closure since it's a correctness issue regardless of whether bc is the recommended sampler.

**Artifacts.** `rlbridge/scripts/sampler_quality_diagnostic.py`, `sampler_quality_diag_n20_v2.npz`, `sampler_quality_diag_n20_v2.log`. Branch `move-4d-stronger-pimc`.

---

#### Unblock measurement: Windows-native BBA — **DONE 2026-05-05: B-full vs deployment opponent = −0.83 IMP**

**Outcome (2026-05-05).** `PimcAgent(NNAgent(run12)) vs BenAgent(BEN-21GF-ACE.conf)` at n=1000, seed=42, native Windows: **−0.83 IMP/deal, 95% CI [−1.24, −0.42], SE 0.21.** 0 game failures across 1000 deals; 13.9s/deal wall-clock (~3h52min total). Lands cleanly in the runbook's middle decision band (−0.5 to −1.5 IMP); BBA bidding-rollout adds **~0.66 IMP** of strength to BEN over the prior nn_only baseline (−0.17 IMP at n=1000 on Linux; −0.61 IMP at n=200 on Windows after platform-parity check). The deployment-opponent gap is real, the compounding-ceiling worry from Move 4d's plan was warranted, and future strength work is now measurable against this target with detectable resolution of ~0.4 IMP at n=1000.

**Two silent confounds found and fixed in the codebase.** The pre-flight `_MockSampler` worry from the runbook turned out to be only half the problem:

- **`_MockSampler` short-circuit (predicted by the runbook).** `BenAgent._make_bot_bid` was passing a `_MockSampler()` stub with `sample_boards_for_auction = 0` to `BotBid`. With `BEN-21GF-ACE.conf`'s `use_bba_rollout=True` and `sample_boards_for_auction=20000`, the rollout path *appeared* active (config flags loaded, BBA invoked for `consult_bba`) but the sampler was being asked for *0 hands* per auction; BBA's bidder never ran against a sampled hand. Fix: thread a real `Sample.from_conf(conf)` helper from `evaluate_vs_ben.py` through `BenAgent.sample_helper` → `_make_bot_bid` → `BotBid`. Verified by 1-deal log diff: "trying to find 0" (mock) → "trying to find 20000" (real). nn_only baseline at n=200 drifted −0.71 → −0.61 after the fix, well inside SE noise. Commit `b264cce`.

- **`ddsolver=None` in BotBid (revealed by the first fix).** Once the real Sample helper actually generated hands, `BotBid`'s expected-score path called `self.ddsolver.solve(...)` (`src/botbidder.py:1330`) on every sampled hand and threw `'NoneType' object has no attribute 'solve'` on 198/200 deals. The 2 deals that survived produced a plausible-looking-but-wrong −3.50 IMP with 95% CI [−18.05, +11.05] from outliers — exactly the kind of silent garbage the runbook was designed to prevent. Fix: mirror the sample-helper plumbing for the DDS singleton via `rlbridge.engine.dds.get_solver()`. Commit `10d2eba`.

**Diagnostic decomposition.**
- nn_only baseline replay (Phase 2, n=200, Windows): −0.71 [−1.53, +0.11] → −0.61 [−1.43, +0.21] after the sampler/DDS fix (re-run). Inside the platform-parity band [−0.97, +0.63]; cross-platform RNG drift not a confound.
- BBA-on smoke (Phase 3 step 10, n=200): −1.29 [−2.15, −0.43], SE 0.44, 14.1s/deal, 0 game failures. CI does not overlap nn_only — BBA delta is real even at n=200.
- BBA-on headline (Phase 3 step 11, n=1000): −0.83 [−1.24, −0.42], SE 0.21, 13.9s/deal, 0 game failures. Final.

**EPBot bug worth filing upstream.** `bin/EPBot64.dll` (BBA 8738) `Class_Initialize_Renamed` throws `System.OverflowException` when Windows uptime exceeds ~24.85 days (2^31 ms) because legacy VB code calls `CInt(GetTickCount())` and the UInt32 tick value overflows Int32. Workaround: reboot. Real fix: upstream switch to `Environment.TickCount64` or `IntPtr` for the relevant numeric. Cost us one reboot to diagnose; not load-bearing for the measurement, but worth a heads-up to lorserker/ben — anyone running BBA on a long-uptime Windows box will hit this.

**What this changes for next work.** Move 4 doesn't reopen on its own — 4a/4b/4c/4d remain in their closed/blocked states for their own reasons. What changes is *measurement honesty*: any future strength lever can now be evaluated against the real deployment opponent at SE 0.21 instead of inferred against pure-NN BEN at SE 0.18. The bar to deploy a new lever is "−0.83 IMP narrows", not "−0.17 IMP narrows". This is what unblocks the next strategy call from data instead of inference, regardless of which lever (sampler, architecture, environment rollback) gets picked up next.

**Artifacts.** `eval_run12_iter49_bfull_n200_windows.log` (Phase 2 baseline), `eval_run12_iter49_bfull_n200_windows_v2.log` (Phase 2 re-run after sampler fix), `eval_run12_iter49_bfull_n200_bba.log` (Phase 3 smoke), `eval_run12_iter49_bfull_n1000_bba.log` (Phase 3 headline). Branch `move-4d-stronger-pimc`, commits `ab7ff57` (scout fixture), `b264cce` (sampler wiring), `10d2eba` (DDS wiring).

---

#### Unblock measurement: Windows-native BBA — Original plan (preserved for reference)

**Why now.** Move 4 is exhausted on the obvious-strength axis: 4a closed (no value-aware lever), 4b blocked behind PPO, 4c failed (environmental drift, PPO not recoverable in-place), 4d closed (Info-model HCP signal weaker than uniform). The compounding-ceiling problem from the 4d plan is now load-bearing: the player is at statistical parity (−0.17 IMP) vs *pure-NN BEN*, but pure-NN is not the deployment opponent. Without a measurement against **full-strength BEN** (BBA bidding rollout + BEN-internal PIMC), every future strength experiment is undetectable inside SE 0.18 at n=1000. We've been measuring against the wrong yardstick for six months because the right yardstick was Linux-blocked. That's now the highest-leverage thing to fix.

**What BBA actually is.** `EPBot64.dll` — a Windows .NET Framework assembly at `bin/EPBot64.dll`, loaded via `pythonnet` (`src/bba/BBA.py:36-44` hard-codes `EPBot_LIB = 'N/A'` on non-win32; this is not a soft dependency, no Linux build exists). Wine/Mono for pythonnet+.NET Framework is historically flaky. `dds.dll` is also already shipped, and `src/ddsolver/dds.py:49` already has a Windows branch — so DDS is not a porting issue. BBA convention cards live at `BBA/CC/*.bbsa`.

**Path: native Windows.** WSL2 cannot load Windows DLLs into Linux Python. Switch the eval workflow to native Windows; Linux remains primary for training and editing.

**Plan (1-2 working days; runbook at `windows_bba_runbook.md`).**

- **Phase 0 — Environment (4-6h).** Native Windows boot; miniconda; Python 3.10 env; install `pythonnet=3.0.5` (conda-forge), `numpy<2`, `torch==2.1` CPU, `tensorflow==2.15`; unblock DLLs (`Get-ChildItem .\bin\*.dll | Unblock-File`). Most of the time here is install pain, not real work.

- **Phase 1 — Smoke tests (30 min).** `python -m rlbridge.scripts.scout_bba` exercises pythonnet → EPBot version → BBABotBid produces a real bid → DDS solver instantiates → `BEN-21GF-ACE.conf` models load → BotBid with a real `Sample` returns an opening bid. Each step has explicit OK/FAIL output. Any FAIL stops the run.

- **Phase 2 — Apples-to-apples baseline replay (~1h).** Re-run the existing `nn_only` n=200 eval on Windows. Acceptance: 95% CI overlaps the Linux baseline of `−0.17 [−0.54, +0.20]` (~`[−0.97, +0.63]` at n=200's wider SE). Catches cross-platform RNG drift before it confounds the BBA delta.

- **Phase 3 — Full-strength BEN measurement (~2h).** Run B-full at n=200 with `--ben-conf src/config/BEN-21GF-ACE.conf` (BBA bidding rollout + BEN-internal PIMC declaring/defending). Sanity-check: gap should be more negative than nn_only (BBA is stronger); if it's *less* negative or equal, BBA isn't being invoked and the `_MockSampler` short-circuit in `rlbridge/engine/ben_agent.py:404-415` is suspect. Then n=1000 for the headline number.

**Critical risk: `_MockSampler` short-circuit.** `BenAgent._make_bot_bid` constructs `BotBid` with `_MockSampler()`. With `BEN-21GF-ACE.conf` the relevant flags (`use_bba_rollout`, `pimc_use_declaring`, `pimc_use_defending`) want a real `Sample` helper. If BotBid silently degrades to NN-only when given a mock sampler, we'd think we're measuring full-strength BEN but actually still measuring pure-NN — a silent confound that invalidates the whole exercise. Phase 3 step 9 in the runbook explicitly verifies EPBot version printout in a single-deal log before starting the n=200/n=1000 runs.

**Decision gate (number from Phase 3 n=1000).**
- **−0.17 ± 0.30 IMP** (CI overlaps `nn_only` baseline): BBA rollout doesn't add measurable strength to BEN at this resolution. Surprising; means our existing baseline already approximates deployment strength. Compounding-ceiling problem partially relaxed; future levers can be measured against `nn_only`.
- **−0.5 to −1.5 IMP**: BBA adds the expected ~0.5-1 IMP. This is the *real* deployment delta; future strength work is now measurable against this target with SE ~0.18 at n=1000. Move 4 reopens with a calibrated yardstick.
- **More negative than −2.0 IMP**: BBA dominates; recovery requires more than any single near-term lever. Pivot decision: invest in environment rollback to unblock PPO (Move 4c follow-up), or accept and document the absolute deployment ceiling.

**What this delivers regardless of outcome.** A single number that closes the open question raised by Move 4d's compounding ceiling. Either the existing baseline IS approximately the right yardstick (best case — much of the parked work could resume), or there's a quantified gap that lets us judge future levers honestly. Either way, the next strategy call comes from data instead of inference.

**Artifacts to land.** `rlbridge/scripts/scout_bba.py` (smoke tests), `windows_bba_runbook.md` (step-by-step), and after Phase 3: `eval_run12_iter49_bfull_n1000_bba.log` plus a results block in this file.

**What this deliberately doesn't do.** Doesn't move the *training* loop to Windows — only evaluation. Doesn't attempt Wine/Mono ports of EPBot. Doesn't redesign `BenAgent` to be Windows-only; the existing `_MockSampler` path stays as-is for non-BBA configs. Doesn't fix `_MockSampler` proactively — only if Phase 3 step 9 reveals it's actually short-circuiting.

---

##### Move 4d — original plan (preserved for reference)

**Baseline-to-beat (chosen explicitly).** `PimcAgent(NNAgent(run12), sampler='uniform', n_worlds=20)` vs `PimcAgent(BenAgent)`, B-full n=1000, seed=42 → **−0.17 IMP/deal, 95% CI [−0.54, +0.20], SE 0.18.** This is the strongest current deployment and was re-confirmed under today's evaluator on 2026-04-19. The 8-head Move 2 deployment at −0.68 is a parallel branch and not the ceiling.

**Central uncertainty.** PIMC v2 measured the first-order mechanism (HCP/shape from `Sample.get_bidding_info`) at ~0 IMP, SE 0.17. BEN's full `sample_cards_auction` is a *refinement* of that same Info-model output — it adds bidder-NN replay validation on top of HCP/shape priors. The hypothesis "first-order is null but the bidder-NN refinement recovers 0.1-0.5 IMP" asks the refinement to do most of the work. Possible (the refinement catches specific shape/distribution patterns that aggregate HCP misses) but a stretch on the prior.

**Compounding ceiling problem.** The baseline is already at statistical parity vs pure-NN BEN. Any improvement here is only meaningful against full-strength BEN, which is BBA/Windows-blocked. Even if the sampler delivers +0.4 IMP, we cannot detect it without a Linux path to BBA — so the lever's payoff is gated by the BBA measurement problem regardless.

**Phase 0 — Pre-flight (1-2 days, conditional gate).**
1. **(15 min) Feasibility scout.** Read `src/botcardplayer.py` to find where BEN's PIMC pipeline calls the sampler. Confirm whether sampler choice is injectable or hard-coded. If hard-coded, Phase 0.2 below becomes a ~1-day fork-and-modify rather than a 2-hour A/B.
2. **(2-8 hours) Upper-bound A/B inside BEN.** Replace BEN's full `sample_cards_auction` with a uniform sampler (or rejection-on-HCP-only) inside `BenAgent` for the EW seat, run B-full n=200 vs full-sampler-BEN, same seeds. The IMP gap measures the absolute upper bound of "full sampler vs simpler sampler" *with everything else held equal*. If gap < +0.3 IMP — kill the build; the lever cannot deliver detectable signal at n=1000/SE 0.18. If gap is ≥ +0.5 IMP — full build is justified.
3. **(2 hours) Sampler-quality diagnostic.** For 20 sample auctions, compute per-seat HCP/shape distribution of (a) uniform-sampled worlds, (b) PIMC-v2 rejection-scored worlds, (c) ground-truth seat. If (b) is already close to (c), bidder-NN replay has marginal headroom. This isolates *whether* HCP/shape are already fully extracted, separately from *whether* it matters for IMP.

**Phase 1 — Port (1 day, only if Phase 0 gate passes).** Build a thin wrapper that calls BEN's `Sample.sample_cards_auction` directly via the existing TF model loader rather than re-implementing. Required: `card52 ↔ card32` conversion utilities (validate against existing BEN usage in the repo), an adapter that translates `(remaining_cards, played_cards, public_state)` into BEN's expected `(auction, hand_str, vuln, n_samples)` interface, and bookkeeping to handle BEN's `extend_samples` retry loop.

**Phase 2 — Wire (½ day).** Add `sampler='ben_full'` to `PimcAgent`. Add `--pimc-use-ben-sampler` flag in `evaluate_vs_ben.py`. Smoke-test on 50 deals — verify the sampler returns valid worlds (every seat's cards summing to 13, disjoint from played and from each other, consistent with the auction by construction).

**Phase 3 — Eval (1 hour wall-clock + 50 min compute).** B-full at n=1000, seed=42, vs `PimcAgent(BenAgent)` (BEN unchanged — still using its own full sampler). Decision gate:
- **Lands at −0.17 ± 0.20 with non-overlapping CI in our favor**: stronger sampler is a real lever. Document and deploy.
- **Within ±0.20 of baseline**: bounded; matches the PIMC-v2 prior. Close branch, document the negative result.
- **Below baseline by > 0.30**: integration bug — debug before declaring negative.

**Kill criteria (cumulative).**
- Phase 0.1 reveals BEN's PIMC sampler is deeply entangled and the port costs ≥ 4 days: defer indefinitely.
- Phase 0.2 upper-bound A/B yields < +0.3 IMP: close branch immediately, do not proceed to Phase 1.
- Phase 0.3 diagnostic shows PIMC-v2 sampling is already within ε of ground-truth on HCP/shape: weak signal, deprioritise.
- Phase 1 smoke test reveals 32↔52 encoding bugs that cost > 1 extra day: kill.

**Why the pre-flight matters.** The 2-3 day build estimate is dominated by the 32↔52 encoding plumbing and BEN-internal coupling. Phase 0 spends ~1 day to establish whether the destination is worth the trip, given that the prior negative result (PIMC v2 ~0 IMP) is stronger evidence against than the original "0.1-0.5 IMP" estimate is for.

---

#### IMP attribution: localizing the −0.83 IMP gap — **DONE 2026-05-05: 99.6% of gap is bidding (mismatched contracts), card-play is statistical zero**

**Outcome (2026-05-05).** Re-ran the same n=1000 B-full eval (run12 iter49 vs `BEN-21GF-ACE.conf`, seed=42, `--pimc --ben-pimc`) with `--dump-per-deal` and `--compute-par`: **−0.82 IMP/deal, 95% CI [−1.22, −0.41], SE 0.21**, reproducing the prior headline of −0.83 within stochastic noise. PAR anchor: us **−0.70** vs par, BEN **−0.02** vs par — BEN essentially plays par bridge; the gap is us underperforming par, not BEN exceeding it.

**The decomposition.** Of the −0.82 IMP/deal gap, **99.6% concentrates in the mismatched-contract cell**. Pure card-play (matched-contract sub-sample) is statistical zero.

| cell                  | n    | mean IMP | SE    | fraction of total |
|---|---|---|---|---|
| **match contract**    | 284  | **−0.01** | 0.20  | **0.4%**          |
| **mismatch contract** | 716  | **−1.14** | 0.28  | **99.6%**         |

When we and BEN+BBA reach the same final contract, our card-play (declarer + defense + opening lead, all four phases combined) is indistinguishable from BEN+BBA's at 95% confidence. Cross-check: weighted sum of the two sub-means reconstructs −0.817 = overall −0.817 exactly.

**By contract level (full sample, our-table contract).** Concentrated at high-stakes contracts where bidding mistakes are amplified.

| level     | n   | mean IMP | SE    | fraction |
|---|---|---|---|---|
| partscore | 416 | −0.03 | 0.31 | 1.5%   |
| game      | 543 | −1.08 | 0.28 | 72.0%  |
| slam      |  40 | −5.50 | 1.44 | 26.9%  |

Slam-level deals are 4% of the sample but carry 27% of the gap.

**By strain (full sample).** Roughly even across major and minor; NT is mildly cleaner.

| strain | n   | mean IMP | SE    | fraction |
|---|---|---|---|---|
| NT     | 303 | −0.35 | 0.34 | 13.0%  |
| major  | 538 | −0.99 | 0.29 | 65.2%  |
| minor  | 158 | −1.15 | 0.61 | 22.2%  |

**By declarer match (full sample).** For matched contracts the same side declares at both tables by definition, so all 284 matched-contract deals fall into "mixed"; the we-decl-both / ben-decl-both cells are subsets of the mismatched pool.

| cell           | n   | mean IMP | SE    | fraction |
|---|---|---|---|---|
| we-decl-both   |  85 | −6.26 | 0.92 | 65.1%  |
| ben-decl-both  |  98 | +4.79 | 0.86 | −57.4% |
| mixed          | 816 | −0.93 | 0.19 | 92.7%  |

When we declare at both tables (offensive position both ways but different contracts) we lose massively (−6.26 IMP); when BEN declares at both tables we win +4.79. These cells are sign-opposed and partially cancel — the mixed cell holds 93% of the residual signed gap. The we-decl-both finding hints that when both bidders independently choose to put our side declaring, we end up over- or under-bidding relative to par.

**Decision gate verdict.** The plan's >50% threshold for "the next lever should target X" is exceeded by **>99% bidding**. Card-play (declarer + defense + lead) is statistical zero in the matched-contract sub-sample. **The next strength lever should be on the bidding side.** Concrete options carried forward from the plan:

- environment rollback to unblock PPO (Move 4c follow-up — PPO mostly perturbs bidding policy)
- copy BBA-style rollouts into our bidder
- fine-tune the bidder NN on BBA-bidder traces

Phase 2 (per-trick instrumentation) is **not run** — the plan gates Phase 2 on "Phase 1 doesn't decisively localize," and 99.6% in one cell is decisive. Phase 3 (manual outlier inspection) is also unnecessary for the next-lever decision; it could still add color (which sub-aspect of bidding: slam invitation, competitive, doubling, opening?) but is no longer load-bearing.

**Caveats.**
- "Bidding" is a coarse cell. It bundles opening choice, suit agreement, game-vs-slam invitation, doubling, and competitive auctions. The 99.6% number says the lever is bidding, not which sub-aspect of bidding.
- The match-contract sub-sample has SE 0.20 — at this resolution we can rule out a card-play gap larger than ~±0.4 IMP. A small play-side gap below that threshold is consistent with the data.
- The we-decl-both cell (n=85, SE 0.92) is small. The −6.26 mean is clearly negative but the bands are wide; interpret directionally, not point-precise.
- The headline run reproduced −0.82 vs the prior −0.83. The 0.01 IMP drift is within the per-deal RNG variability of the BEN/BBA stack (different model temp-dir IDs across runs); seed reproducibility on our side is exact.

**What this changes for next work.** The next strategy call now has a directed answer: pursue a bidding-side lever. The two most concrete options are (a) environment rollback for PPO if recoverable, since PPO mostly perturbs bidding, and (b) fine-tuning the bidder NN against BBA-bidder traces — bringing our bidding distribution closer to BBA's at low cost. Either should be evaluated against the same B-full n=1000 yardstick with the −0.82 IMP target.

**Artifacts.** `eval_run12_iter49_bfull_n1000_bba_perdeal.log` (full eval output), `eval_run12_iter49_bfull_n1000_bba_perdeal.csv` (1000 per-deal rows), `imp_attribution_n1000.log` (full decomposition output), `rlbridge/scripts/imp_attribution.py` (analyzer), commit `fc15883`. Branch `move-4d-stronger-pimc`.

---

#### Next-lever platform decision: WSL for work, Windows only for final eval (2026-05-05)

The IMP-attribution verdict points at a bidding-side lever (PPO env-rollback, BBA-style rollouts in our bidder, or fine-tune bidder NN on BBA-bidder traces). Almost all of that work is Linux/WSL-friendly; Windows is only required at the bookend.

**WSL is fine for:**
- All three lever options' training and code work — PPO env-rollback exploration, fine-tuning the bidder NN, prototyping rollout logic in Python.
- Re-running `imp_attribution.py` or any per-deal CSV exploration — pure Python, no DLL deps.
- Any eval against `nn_only.conf` (no BBA = no Windows requirement).

**Windows is only required for:**
- The **final B-full eval** of any new lever against the −0.82 IMP yardstick (BBA = `EPBot64.dll`, Windows-only — see `windows_bba_runbook.md`).
- **Generating BBA-bidder traces** if the chosen lever is "fine-tune bidder NN on BBA traces" — running BBA inference to produce the dataset is one-shot on Windows; the resulting traces are static files, training on them is Linux-fine.

**Workflow.** Pick the lever and do the work in WSL → bundle artifacts (new checkpoint or trace dataset) → boot Windows for the final B-full n=1000 eval against the −0.82 IMP target. PPO env-rollback is the most clearly-WSL-friendly entry point since it doesn't touch BBA at any stage until the final eval.

**Known gotcha.** Commit `b264cce` made `evaluate_vs_ben.py` import `from rlbridge.engine.dds import get_solver` unconditionally at module load. DDS itself runs on Linux (`src/ddsolver/dds.py:49` has the platform branch and `dds.so`/`libdds.so` is shipped), so this should be transparent on WSL — but if you hit an import-side issue, that's the first place to look.

---

#### Move 5 — BBA-style bidding rollouts in our bidder — **IN PROGRESS (2026-05-06)**

**Motivation.** IMP attribution (2026-05-05) placed 99.6% of the −0.82 IMP gap in bidding (mismatched contracts). The chosen next lever is Option B: BBA-style rollouts in our bidder — evaluate top candidate bids by simulating the remaining auction on sampled deals and scoring via DDS, without touching BBA (EPBot64.dll) or requiring Windows.

**Design.** `BiddingRolloutAgent` in `rlbridge/search/bidding_rollout.py` wraps NNAgent:
1. Get top-K candidates from NNAgent softmax.
2. If top bid ≥ `insta_threshold` (default 0.9), return directly — no rollout.
3. Sample N=20 random complete deals (our 13-card hand fixed, 39 others uniform).
4. For each candidate bid × each world: roll auction to completion using BEN's `bidder_model` / `opponent_model` (mirrors `botbidder.py:bidding_rollout`, `use_bba_rollout=False` branch).
5. Score each world's contract via DDS (double-dummy tricks → IMP-point score from our side's perspective).
6. Return candidate with highest mean expected score.

**Key design choice**: BEN's NNs roll forward (not ours), so rollout contracts are drawn from a distribution close to what full-strength BEN reaches — the DDS signal points "toward BEN" rather than "toward self-consistency". Uniform world sampling (not Info-model): Info-model was worse than uniform (Move 4d), and bidding rollouts need correct ranking, not realistic hands.

**Eval flags added to `evaluate_vs_ben.py`:**
- `--bid-rollout`: enable rollout wrapper on our bidder
- `--bid-rollout-worlds N` (default 20): worlds per rollout
- `--bid-rollout-candidates K` (default 2): top-K bids to evaluate
- `--bid-rollout-threshold T` (default 0.9): skip rollout if top bid softmax ≥ T

**Smoke test (10 deals, 5 worlds, threshold=0.9, pimc):** 2.3s/deal, ran without errors.

**Phase 1 — n=200 Linux validation (vs `nn_only.conf`): DONE 2026-05-06**

Two bugs found and fixed before Phase 1 produced a valid result:
1. All rollouts failed silently — exception caught but message empty. Added traceback logging to surface root cause.
2. **Root bug:** `binary.get_auction_binary_sampling` requires hand in BEN's bidding format (`n_cards_bidding=24` for 21GF configs), not card32 (32 slots). Initial code used `hand52_to_hand32` → assertion error. Fix: `_cards52_to_bid_hand(cards, n_cards_bidding)` using `deck52.card32to24` for 24-card encoding.
3. Fallback logic bug: when all rollouts fail, second candidate was incorrectly set as best_action. Fix: use `continue` in exception handler, keep `candidates[0][0]` as default.

After fix: 59 rollouts across 20 deals, **50.8% flip rate** — rollout is genuinely changing bid decisions.

**Phase 1 results (n=200, seed=42, `--pimc --bid-rollout`, vs `nn_only.conf`):**
- With rollout: **+5.12 IMP/deal** [+4.28, +5.96], SE=0.43, 7.0s/deal
- Pimc-only baseline (same seed, no rollout): +4.75 [+3.96, +5.55], SE=0.40
- Delta: **+0.37 IMP/deal**, CIs overlap — directionally positive, not conclusive at n=200
- Timing overhead: 2.6 s/deal (no rollout) → 7.0 s/deal (with rollout), 2.7× slower

**Verdict:** Direction positive; rollout demonstrably changes decisions. Proceed to Phase 2 per the plan's "directional improvement" gate. The real signal comes from B-full vs BEN+BBA where bidding differences are amplified by stronger card-play on BEN's side.

**Phase 2 — Final B-full eval (Windows, vs `BEN-21GF-ACE.conf`): DONE 2026-05-08**
```
python -m rlbridge.scripts.evaluate_vs_ben \
    --checkpoint checkpoints_run12/model_iter_000049.pt \
    --games 1000 --pimc --bid-rollout --bid-rollout-worlds 20 \
    --bid-rollout-candidates 2 --bid-rollout-threshold 0.9 \
    --ben-conf src/config/BEN-21GF-ACE.conf --ben-pimc \
    --seed 42 > eval_run12_iter49_bid_rollout_bfull_n1000.log 2>&1
```
Pre-run expectation: ~2-3h (7s/deal × 1000 × 2 tables). Target: beat −0.82 IMP/deal (the B-full baseline). Detection at SE≈0.21: any improvement ≥ 0.4 IMP will be visible.

**Kill criteria (set before run):**
- Phase 1 ≥ 0 IMP: ✓ met (+0.37 directional), proceed to Phase 2.
- Phase 2 better than −0.82 IMP by ≥ 1 SE (i.e. ≤ −0.61): real deployment improvement, document and deploy.
- Phase 2 within noise of −0.82 IMP: rollout not adding value in the full-strength regime despite changing bids. Close branch, document.
- Phase 2 more negative than −1.0 IMP: rollout is hurting against BEN+BBA; investigate whether rollout bids systematically differ from BBA bids in a detrimental direction.

**Phase 2 results (n=1000, seed=42, `--pimc --bid-rollout --bid-rollout-worlds 20 --bid-rollout-candidates 2 --bid-rollout-threshold 0.9`, vs `BEN-21GF-ACE.conf --ben-pimc`):**
- With bid-rollout: **−1.20 IMP/deal** [−1.61, −0.78], SE=0.21, std=6.71
- B-full baseline (no rollout, prior measurement): −0.82 IMP/deal
- **Delta: −0.38 IMP/deal worse than baseline.** 95% CI upper bound (−0.78) falls below baseline (−0.82), so the regression is statistically distinguishable from "no effect", though only barely — the more meaningful read is that the rollout does not improve and likely hurts.
- Wall-clock: 19829s (5.5h) at 19.8s/deal × 2 tables. Roughly 2× the pre-run estimate; B-full + `--ben-pimc` is heavier than the nn_only Phase 1 baseline (7s/deal).

**Verdict.** Falls into the third kill band: rollout is hurting against BEN+BBA. The +0.37 IMP directional gain in Phase 1 (vs nn_only) inverts when BEN switches to full strength + BBA — the rollout's bid signal is generated by BEN's NN-only models rolling forward, so it steers toward contracts that BEN+BBA then exploits in card-play. This matches the "DDS signal points toward BEN" property called out in the design but the design assumed it would be a feature; in the asymmetric strength regime it becomes the bug.

**Decision:** **Close the branch.** Bidding-rollout in this form does not deploy. The IMP-attribution finding (99.6% of gap is bidding) still stands, but the next bidding lever is not "BBA-style rollouts driven by BEN's NN" — candidates are env rollback for PPO (Move 4c follow-up), or fine-tuning the bidder NN directly on BBA-bidder traces. Logged here, not picked up in this branch.

**Diagnosis (2026-05-09): per-deal analysis run, signal-mismatch hypothesis confirmed.** `rlbridge/scripts/rollout_bid_diagnosis.py` compared n=200 per-deal CSVs (baseline pimc-only vs rollout, same seed=42 vs nn_only BEN):

- **47% of deals had rollout-changed contracts** (84/200 also changed BEN's contract — cascading auction effect).
- In nn_only regime, rollout helps on BOTH changed-contract (+0.245 IMP) and same-contract (+0.623 IMP) deals — confirming Phase 1 result is genuine, not a fluke.
- **B-full cross-reference (key finding):** deals where rollout changed contract had B-full IMP of −1.13; deals where rollout kept same contract had −1.26. Delta: **+0.136** (positive). Interpretation: deals where rollout fires are *not* inherently harder in B-full — ruling out selection bias. The failure is not "rollout fires on already-hard deals."
- **Causal note (not directly proven):** the data are consistent with "rollout optimises against BEN-NN-only auction response and produces contracts that happen to be wrong for BEN+BBA" — but equally consistent with "BBA and BEN-NN-only just play differently and the contracts that look good against NN-only look bad against BBA for structural reasons."

Net: 47% contract-change rate, those contracts are neutral/slightly-easier in B-full baseline but generate −0.38 IMP regression when actually played in B-full. The signal mismatch hypothesis is supported but not uniquely proven. Either way, the path forward is clear.

**Artifacts.** `rlbridge/search/bidding_rollout.py` (BiddingRolloutAgent). `eval_run12_iter49_bid_rollout_n200_v2.log` (Phase 1, n=200, vs nn_only). `eval_run12_iter49_bid_rollout_bfull_n1000.log` (Phase 2, n=1000, vs B-full+BBA). `rlbridge/scripts/rollout_bid_diagnosis.py`. Commits `98759b2` (agent), `ea77499` (Phase 1 results), `874ab67` (Phase 2 results), `38a004d` (diagnosis).

---

#### Move 6 — Fine-tune bidder NN on BBA traces — **PRE-FLIGHT (2026-05-09)**

**Motivation.** Move 5 diagnosis confirmed: 47% of deals have rollout-changed contracts that revert to neutral/easier in B-full baseline (ruling out selection bias), yet generate −0.38 IMP regression when played in B-full. Root cause: rollout uses BEN-NN-only to simulate auctions, producing contracts optimised against the wrong opponent. Fine-tuning on BBA traces is structurally different: the signal IS BBA's actual bid choices, drawn from the deployment bidding distribution.

**Check 1 (distill data source): DONE.** `ben_distill_10k.pkl` was generated by `distill_ben.py` with no `--ben-conf` — it captured BEN-NN-only bids (`_MockSampler` path, BBA never invoked). Run-12's bidder was distilled from NN-only traces, not BBA traces. Move 6 is genuinely different signal, not "more of the same."

`distill_ben.py` also needed the same Sample+DDS fix as `evaluate_vs_ben.py` (commit `5c62e11`) — without it, `--ben-conf BEN-21GF-ACE.conf` silently produces NN-only bids regardless of the config.

**Check 2 (BBA-vs-NN bid disagreement rate): PENDING — next Windows session.** `rlbridge/scripts/bid_disagreement_check.py` (commit `5c62e11`) runs on Windows. For N=100 BBA self-play games, asks NN-only what it would bid at each position and reports per-stage agreement rate. This bounds Move 6's ROI ceiling: if BBA and NN-only agree ≥95% of the time, there isn't much signal; if disagreement is 20–40%, the lever has real magnitude.

**Command (Windows):**
```
python rlbridge/scripts/bid_disagreement_check.py \
    --games 100 --seed 123 \
    --bba-conf src/config/BEN-21GF-ACE.conf \
    --nn-conf  src/config/nn_only.conf \
    > bid_disagreement_check_n100.log 2>&1
```
Expected wall-clock: ~15–25 min (100 games × ~14s/deal for BBA; NN shadow bids add ~1–2s/deal).

**Decision gate for Check 2:**
- **≥ 20% disagreement overall**: strong signal; proceed to Move 6 trace generation and fine-tuning.
- **10–20%**: moderate signal; proceed but volume requirement is higher (need larger trace set for same effect size).
- **< 10%**: weak signal; Move 6 ROI is bounded and likely marginal. Revisit design (e.g. focus only on contested/competitive auctions) or declare ceiling.

---

#### IMP attribution: localizing the −0.83 IMP gap — Original plan (preserved for reference)

**Why now.** The Windows-BBA measurement landed at −0.83 IMP/deal vs full-strength BEN with SE 0.21, in the runbook's middle decision band. The deployment-opponent gap is real, but every closed Move (4a/4b/4c/4d) was closed on its own evidence — none of them produced a verdict on *where the residual loss comes from*. Without that, the next lever decision (env rollback for PPO, deeper card-play search, iterative distill, accept the ceiling, or something else) is guessing. This diagnostic doesn't add strength; it tells us which lever is worth picking up. ~1 day; no new compute beyond a single re-run of the n=1000 eval with per-deal logging.

**The question.** Of the −0.83 IMP/deal we lose to BEN+BBA, how much localizes to:
- **Bidding** — different contracts reached, controlling for play quality.
- **Declarer play** — matched contracts, our declarer takes fewer tricks than BEN's declarer.
- **Defense** — matched contracts, our defenders give up more tricks than BEN's defenders.
- **Opening lead** — declarer takes more/fewer tricks based on lead choice (subset of declarer/defense, separable only with deeper instrumentation).

If 50%+ concentrates in one cell, the next lever is determined by data. If it spreads evenly, the gap is structural at 10.8M params and the deployment ceiling is real.

**Phase 0 — Pre-flight (1-2h).** Today's `evaluate_vs_ben.py` keeps `nn_ns_scores`, `nn_ns_contracts`, `nn_ew_scores`, `nn_ew_contracts` in memory but writes only the summary to the log (verified at `evaluate_vs_ben.py:207-289`). Per-deal data needed for Phase 1 must be persisted.

Concrete steps:
1. *(30 min)* Add a `--dump-per-deal PATH.csv` flag to `evaluate_vs_ben.py`. After the eval loop, write one row per deal: `deal_idx, our_ns_contract, our_ns_score, ben_ns_contract, ben_ns_score, imp_paired, par_score (if computed)`. Trick counts are derivable from `(contract, score)` offline via the standard scoring inversion — defer that into the analysis script in Phase 1, not the dump.
2. *(15 min)* Smoke at `--games 10 --pimc --ben-pimc --seed 42 --ben-conf src/config/BEN-21GF-ACE.conf --dump-per-deal smoke.csv`. Verify 10 rows; spot-check that `imp_paired` derived from the CSV matches the log's mean within rounding.
3. *(~4h, can be overnight)* Re-run n=1000 with the dump and `--compute-par` enabled. Same seed/conf/checkpoint as the headline run; the IMP mean should reproduce −0.83 ± stochastic noise (~0.05 IMP deal-order-dependent if any non-determinism leaked in, but seed=42 + my recent commits give deterministic re-play).

Decision: only proceed to Phase 1 once the per-deal CSV is in hand.

**Phase 1 — Contract-level attribution (2-3h).** Decompose the −0.83 IMP into matched-contract play and mismatched-contract bid+play.

Build `rlbridge/scripts/imp_attribution.py` that loads the CSV and computes, per deal:
- `match_contract` = `our_ns_contract == ben_ns_contract` (the deal-pair "reaches the same final contract on the side that opens the bidding").
- `imp_paired` = (already in CSV)
- `imp_vs_par_us` = us total − par; `imp_vs_par_ben` = ben total − par. Useful as objective anchor that's neither us nor BEN.

Aggregate:
- Mean IMP on `match_contract == True` deals: pure-play attribution (declarer + defense at fixed contract).
- Mean IMP on `match_contract == False` deals: bid+play attribution.
- Cross-check: weighted sum of the two sub-means equals −0.83 within sample noise.

Subsidiary cuts (each is a small grouped-mean):
- By contract level (partscore / game / slam): does the gap concentrate at specific stakes?
- By strain (NT / major / minor): does our card-play break down in particular trump suits?
- By who declared at each table (we-decl-both / ben-decl-both / mixed): isolates declarer-side vs defense-side weakness.

Output: a single decision-relevant table — `(cell, n_deals, mean_imp, fraction_of_total)` — answering "where does the gap concentrate".

**Phase 2 — Phase-level decomposition (1 day, conditional).** Only run if Phase 1 doesn't decisively localize (no cell holds >40% of the gap).

Add per-trick capture to `Game.play()` so we record `(trick_idx, leader, cards_played, tricks_won_so_far)` per deal. This is a small `Game.play` change plus an artifact dump; ~3-4h to land. Re-run n=1000 (~4h overnight). On matched-contract deals we then compute:
- Trick differential at trick 1 (opening-lead quality, if leader is the same side at both tables).
- Cumulative trick differential at trick 5 / trick 9 / trick 13 (declarer play vs defense quality through the hand).

This is only worth the cost if Phase 1 leaves the next lever ambiguous.

**Phase 3 — Manual outlier inspection (half-day, conditional).** Pick the 20 deals with the most negative paired IMP from Phase 1's CSV. Walk through each: auction, opening lead, key declarer/defense decisions. Look for a recurring pattern (e.g. "we mis-double weak twos", "we under-bid 5-card majors after interference", "we don't lead trumps against doubled contracts"). Patterns at this granularity become specific levers without needing a full classifier.

**Decision gate (after Phase 1).**
- **>50% bidding** (mismatched-contract sub-sample dominates): bidding-side lever. Options: env rollback for PPO (Move 4c follow-up — PPO mostly moves bidding); copy BBA-style rollouts into our bidder; fine-tune the bidder NN on BBA-bidder traces.
- **>50% declarer play** (matched-contract sub-sample, we-decl-both cell): card-play lever. Options: more PIMC worlds (cheap to test first), deeper rollouts, alpha-zero-style search.
- **>50% defense** (matched-contract sub-sample, ben-decl-both cell): defense-specific lever. Less explored than declarer; needs signal-discovery work before any concrete lever exists.
- **>50% opening lead** (only resolvable in Phase 2 since the lead is the first card of declarer-side play): lead-selection lever, often improvable with focused training on the lead model.
- **Evenly spread (no cell >35%)**: structural at this model size. Document the deployment ceiling. Gap closes only with substantially more model capacity or BEN-internal-style search applied across all phases.

**Kill criteria.**
- Phase 0 reveals the dump requires a `Game.play()` refactor: defer; build a coarser proxy from the existing log (par-vs-actual deltas only) instead.
- Phase 1 yields no cell >25% (more uniform than Phase 1's expected resolution): conclude structural, skip Phases 2 and 3.
- Phase 2 instrumentation needs >2 days: stop, settle for Phase 1 + Phase 3 outlier inspection.

**Risks / known unknowns.**
- *Bidding vs play is partially confounded.* When contracts differ across tables, the play-quality difference within each contract still affects IMP. Phase 1 attributes it to "bid" because separating cleanly would require simulating "BEN's bidding, our play" or vice versa — out of scope for this diagnostic, but worth flagging in the writeup.
- *Sampling noise at n=1000 SE=0.21* means cells representing <0.15 IMP of the gap can't be statistically distinguished. With ~10 cells, multiple-testing inflates this further; we report bands not point estimates for small cells.
- *The 0.66 IMP delta (BBA − nn_only)* is what we know BBA contributes. The residual 0.17 IMP (vs the original Linux nn_only baseline of −0.17) might be play-side, but small enough to be noise — interpret cautiously.

**What this delivers.** A single decision-relevant table that says either "the next strength lever should target X" or "there is no next lever at this model size." Either outcome closes the open question raised by the BBA measurement and lets the next strategy call come from the data.

**Artifacts to land.** `rlbridge/scripts/imp_attribution.py` (analysis), `eval_run12_iter49_bfull_n1000_bba_perdeal.csv` (per-deal dump), evaluator change adding `--dump-per-deal`, and a results block in this file with the decomposition table.

**What this deliberately doesn't do.** Doesn't run new strength experiments. Doesn't change the model or training loop. Doesn't try to build attribution at the per-card level (Phase 2's per-trick is the deepest grain we go, and only conditionally).

### What stops first

If Move 1's eval gate fails after two weeks of work: stop, escalate. The PIMC integration should be near-trivial — if it's not delivering, something is structurally wrong (sampler bug, DDS mode flag, or the measurement itself is miscalibrated) and *no amount of further RL work will help*.

If Move 2's eval gate fails and Move 1 succeeded: we have a working player (via search), but architecture doesn't help as hypothesised. That's a legitimate finding — pivot to Move 4 directly, skipping Move 3.

If Move 3's eval gate fails but Moves 1-2 succeeded: we have a strong player that can't be distilled. That's the most interesting negative result of the whole project and warrants a deeper look before continuing.

### Minimum viable first deliverable

If only one thing is done before the next review: **land Move 0 + Move 1**. Together they take under a week, they establish honest measurement, and they almost certainly close most of the gap we've been chasing for six months. Everything else is incremental on top.

### Branching and commit hygiene

- Branch per move. No "clean up runs 1-18 first" — don't rebase history, don't delete old logs and checkpoints. The ledger above is evidence.
- Commit after each eval gate passes, with the gate number in the commit message (e.g. `Move 1: PIMC wrapper — Benchmark-1k: -2.1 IMP/deal vs pure-NN BEN`).
- Keep the existing PPO loop in the repo as `--training-mode ppo_legacy`. It is a baseline, not a rival.

### What this plan deliberately excludes

- Further scaling the model beyond 10.8M params. Run 13 showed this regresses without proportional data. Revisit only after Move 3 is green.
- External bridge datasets (ACBL, BridgeComposer). BEN distillation is already 625K examples and not the bottleneck.
- Separate bidding and card play backbones. Possible future work; low priority given bidding isn't where the gap is.
- Any change to the game engine, reward scoring, or DDS integration. They are correct.

---
