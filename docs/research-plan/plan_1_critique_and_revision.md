# Plan 1 — Consolidated critique & the revised best plan

**Status:** this document is the reconciliation of three independent adversarial reviews of the
weight-free pipeline (`boneshwar-vk/epistemic-geometry`) and `plan_1_complete.md`, plus my own read.
It **supersedes the depth-law *framing*** of `plan_1_complete.md §2` and defines the thesis the
project should actually defend. `ICML2027_CORE.md` is kept intact and is, in fact, where the
correct headline already lives.

**Reviewers (independent, parallel):** (A) statistics / causal-inference; (B) silent-failure code
audit, with reproduction authority; (C) protein-bio + mech-interp Reviewer-2. All three, plus the
plan's own `§15` NO-GO rule, converge on the same conclusion.

---

## 0. One-paragraph verdict

The engineering discipline is above the median mech-interp submission (train-only fits, split
scorers, provenance-stamped scores, a circularity guard, matched-*bits* dictionary accounting,
cluster bootstrap, honest NO-GO fallbacks). **But the build drifted into treating the cross-model
"normalized-depth law" (Δℓ<0, C7) as the headline, and that leg is undefensible as framed** — the
depth axis is not commensurable across architectures, the `depth*` statistic manufactures the
claimed sign, the p-values were invalid, and for structure models the "physical truth" *is* the
model's own prediction. The good news: **the defensible, non-trivial paper is the one the
pre-registered title already names** — *identity up to isometry (C1) + causal wrap-around (C2) +
the trust axis / confidently-wrong test (C3)* — and the code is ~80% built to show it. The move is
to **re-center on the causal/identifiability triad and demote the depth law to a within-architecture
supporting analysis.** The reproduced statistical landmines are now fixed; the design changes need
your go-ahead.

---

## 1. What all three reviewers agree on (the convergent core)

1. **`depth*` does not measure what the plan promises.** It is a smoothed-argmax peak, not a
   commitment/saturation-onset depth. For any monotone-saturating score curve it returns ≈ the last
   layer, and the "flat→0.5 / plateau→mean-index" conventions put a thumb on the scale toward Δℓ<0
   for broadly-decodable truths. **The reported sign is largely an artifact of the estimator**, not
   of anything epistemic. (A#1, C-R4; this is the single most important finding.)
2. **Claim-vs-statistic mismatch.** C7 is worded "a different depth than the model's **own**
   confidence," but the only non-circular statistic the code reports is truth-vs-**another model's**
   confidence (`sweep.py` excludes the own-score leg). Both stats and bio reviewers agree excluding
   the own-score is the *correct* anti-triviality call — but then the headline as worded is false and
   must be reworded to a *borrowed* confidence signal. (A#3, C-R3.)
3. **No null constrains the depth *sign*.** Every control (random-init, nuisance, size-negative)
   tests *decodability*, not *peak location*; there is no equal-depth calibration test, so the
   false-positive rate of Δℓ<0 is unmeasured. (A#7/#8, C-R8.)
4. **The plan's own stronger multiplicity defense (hierarchical partial-pooling, M-S7) is not
   implemented** — the shipped Holm/BH on independent cells is the weaker design the plan explicitly
   rejected. Fine to use Holm, but don't *claim* the hierarchical defense. (A#4, C-R8.)

**And both the plan (`§15`) and reviewer C independently reach the same remedy:** if the depth law
isn't clean, the paper stands on **C1 + C3**. That is the plan.

---

## 2. Findings ledger (ranked; status marked)

Legend: **[FIXED]** landed in commit `867ab52` (framing-independent correctness); **[BUILD]**
needs the reframe greenlit then implemented; **[PREREG]** a pre-registration/threshold decision.

### Blockers
| # | Finding | Source | Status |
|---|---|---|---|
| B1 | Failed Δℓ bootstrap → `significant=True` with NaN CI (`boot=None` fell back to p=0). Reproduced: truth finite on disjoint rows from score ⇒ joint-finite=0 ⇒ was reported significant. | B#1 | **[FIXED]** boot-None now forced underpowered; significance requires CI-excludes-0. |
| B2 | p-values invalid: normal-approx Wald on a bounded/discrete statistic from tiny-B bootstrap; `se≤0 → p=0`; p≈1e-236 printed. | A#2, B#3 | **[FIXED]** bad SE → NaN; p floored at 1/(B+1); significance driven by CI, not the Wald tail. *(Full switch to a cluster-permutation null is **[BUILD]**.)* |
| B3 | `depth*` = argmax, not commitment depth → sign artifact. | A#1, C-R4 | **[BUILD]** redefine as saturation-onset; validate on synthetic under sharp-peak AND plateau. |
| B4 | **Fractional depth not commensurable** across ESM3 (homogeneous transformer) and Boltz-2 (recycled triangle-attention trunk cached at final recycle). The cross-architecture axis — the entire novelty of C7 — is ill-defined. | C-R1 | **[BUILD]** report within-architecture; cross-model only qualitative + borrowed-confidence robustness. |
| B5 | **For structure models, "physical truth" is the model's own prediction** (φ/ψ, SASA, SS, BSA are deterministic functions of 3-D structure). Clean only for ESM3-seq-only and exogenous thermodynamics (Tsuboyama ΔG). | C-R2 | **[BUILD]** make the model-is-wrong slice the centerpiece; relabel Boltz-2 structural legs as "decodability," not "truth." |

### Majors
| # | Finding | Source | Status |
|---|---|---|---|
| M1 | **Split-hash gate is decorative:** no analysis verb passes `expected_split_hash`; the sweep uses whatever `split_tag` was baked into the cache, never cross-checking the frozen split's hash. Leakage safety unenforced at fit time — affects **every** claim, not just Δℓ. | B#2 | **[BUILD]** #1 priority: verbs load cache-manifest `split_hash`, hard-stop on disagreement before any fit. |
| M2 | Holm family filtered on `sign_stable` (a function of the effect) → drops null-like cells → inflates survivors. | A#5 | **[FIXED]** family is now powered∧finite-p cells; `sign_stable` is a reported flag only. |
| M3 | "Underpowered" counts **residues @40**, not non-redundant **clusters @~100–150** (plan's own minimum). 50 residues from 2 clusters passed. | A#6 | **[PARTIAL/FIXED]** gate now uses the *joint* co-finite test N; cluster-count threshold is **[PREREG]**. |
| M4 | BH/heatmap pooled distinct targets sharing a name (`plddt@esm3` vs `plddt@boltz2`). Reproduced. | B#4 | **[FIXED]** BH keys on `target_key`; heatmap row-key fix tracked as **[BUILD]** (display). |
| M5 | Dictionary comparison (`matched_bits`) returns reconstruction (bits/MSE/r²), **not identity-up-to-isometry**, and a single matched-bits point from one under-resourced SAE fit — invites "you measured reconstruction, not identity." | C-R6 | **[BUILD]** report the identity metric across a rate–distortion *frontier* (width,k × ≥5 seeds, mean−2SD). |
| M6 | **Silent join mis-alignment:** `align()` uses Jaccard on `(chain,resi,icode)` keys — a constant residue offset (e.g. His-tag, auth≠label numbering) reads as *high coverage* while being wrong. ESM3 emits `TokenMap.trivial` (1..n), no structure numbering. | C-R7 | **[BUILD]** assert amino-acid **sequence identity** at the join; give ESM3 a real structure-numbered token map. |
| M7 | Confidently-wrong slice (the C3 payload) is power-limited (MPU-0: ~27 cases at ρ=0.7, 0 at ρ≥0.9) and the causal backing (C2) is behind the G2 persistence gate ("most likely death"). | C-R5 | **[PREREG]** power the slice at split-freeze (Tsuboyama is the best source); pre-register the correlational+negative fallback. |

### Minors (all **[BUILD]**/noted)
- `struct_entropy` (ESM3's "second, more distributed" confidence) is the softmax entropy of the
  *same late structure head* — it does not rebut "the head is at the end." (C-R8)
- Point estimate uses `fit_seed=seeds[0]` while sign-stability uses all seeds — they can disagree;
  pick one estimand. (A-minor, B-minor)
- Experiments (`phase0`, `mpu0`) use a module-global RNG, violating the per-call `rng_for` contract;
  reproduction only survives because the smoke replays exact call order. (B#5)
- `align()` doesn't verify the two caches describe the same structure (fine for the intended
  same-input/two-model use, but undocumented). (B-minor)

### Confirmed SOUND (do not touch)
- The token→residue join in `rows_from_run` (symmetric special-stripping; reachable 1:1 assertion)
  — the reviewer's expected #1 hazard was the soundest part. (B)
- The synthetic adapter has **teeth**: it plants truth shallow / score deep in orthogonal subspaces,
  and a constant `depth*` gives Δℓ=0, not <0 — the smoke genuinely fails if `depth*` breaks. (B)
- `matched_bits` residual-bits fairness fix; `NuisanceBaseline` with own-score columns as nuisance
  covariates; leakage discipline; honest NO-GO fallbacks. (C)

---

## 3. The revised best plan (the thesis to defend)

### 3.1 Spine — lead with the pre-registered title, not the depth law
> **"Gauge-Free Recovery of Physical Coordinates in Protein Foundation Models: Identity up to
> Isometry, Causal Wrap-Around, and a Trust Axis."**

Three claims in dependency order, each with a pre-registered NO-GO that *converts* to a weaker-but-
true result rather than dying:

- **A — Identity (C1).** A low-dimensional block of the activations carries the physical coordinate
  *up to the appropriate gauge* (O(2) for an angle, product-O(2) for the φ/ψ torus), recovered on
  held-out data the alignment never saw, beating random-init / nuisance / scalar by the pre-registered
  **≥0.15** margin. **Report the identity metric** (`circular_corr_up_to_isometry_split`), *not* FVU.
  Dictionary comparison (SAE vs circular/torus) is judged on this identity axis across a **frontier**,
  not one matched-bits MSE point (fixes M5).
- **B — Causal use (C2).** Steer the recovered coordinate; the model's output dihedral traces a
  closed loop returning to baseline at 2π, above the matched-random band. This is the "uses it, not
  just decodes it" evidence that answers *decodability ≠ meaning*. NO-GO (G4): no closure ⇒ report
  the decodable-but-not-cyclically-used negative; A stands alone. (Gated on G2 persistence.)
- **C — Trust axis (C3), the money figure and the centerpiece.** Estimate `U_truth` (from A) and
  `U_conf` (predicts held-out pLDDT/entropy); show (i) principal angle vs random **and**
  two-heads-on-one-latent nulls; (ii) the 2×2 causal double dissociation; (iii) separation on
  confidence-matched pairs; (iv) **the trust residual flags confidently-wrong cases with higher
  AUROC than the confidence head alone.** Reviewer C's key insight makes this the spine: *truth and
  the model's belief coincide except where the model is wrong* — so the confidently-wrong slice is
  not a niche add-on, it is the only place the thesis has teeth, and where "truth ≠ prediction"
  holds by construction (fixes B5). Power it at freeze (fixes M7).

**Depth law (former C7/Δℓ) → supporting, within-architecture, + robustness.** Report ESM3's law and
Boltz-2's law *separately* (fixes B4) with `depth*` redefined as a commitment-onset estimator
(fixes B3), each tested against an **equal-depth null** (Δℓ≈0, p>0.05 — fixes A#7) and a
**late-saturating difficulty-surrogate null** (fixes A#8/C-R8). Cross-architecture comparison is
**qualitative only** ("both put truth upstream of confidence") plus the borrowed-confidence leg,
explicitly labelled as a borrowed difficulty signal (fixes B2/C-R3). If even the within-architecture
law isn't clean → appendix atlas; paper stands on A+C.

### 3.2 Scope discipline (narrow to win)
- **Activation-probed:** ESM3-seq-only (clean exogenous truth) + Boltz-2 (confounded truth ⇒ used
  via the model-is-wrong slice only).
- **Clean-truth targets for A/B/C:** φ/ψ (ESM3) and Tsuboyama ΔG (exogenous thermodynamics).
  Structure-derived targets (SASA, SS, BSA) in Boltz-2 are relabelled "decodability of structural
  quantities," or restricted to the model-is-wrong slice — never called "physical truth."
- **Score-only AF3/Protenix:** cross-model robustness leg only.
- The full `category × target × layer × model` atlas is demoted from headline to an FDR-controlled
  **appendix instrument**. ICML wins on one crisp causal claim with airtight controls, not a
  correlational atlas.

---

## 4. Sequenced action list

### Done this session
- ✅ Weight-free pipeline built, **103 tests + ext-smoke GO**, pushed (`decf6a1`).
- ✅ **[FIXED]** B1, B2 (landmine portion), M2, M3 (partial), M4 — the reproduced false-significance
  and provenance-pooling silent killers (`867ab52`), with 7 regression tests.

### Built after the re-centering was greenlit (all pushed to `epistemic-geometry` main)
The reframe in §3 was approved; the weight-free build list executed in order, each track its own
commit, full suite green (now **123 tests + ext-smoke GO**) at every step:

1. ✅ **M1 — split hash bound at fit time** (`b949657`). Verbs load the cache manifest's split_hash,
   hard-stop before any fit on disagreement, refuse an unverifiable split. Leakage safety enforced.
2. ✅ **B3 — `depth*` is now commitment/saturation-onset** (`7782e44`), not peak-argmax. Validated on
   synthetic that onset ≠ plateau-end; `frac` exposed for sign-robustness. The sign artifact is gone.
3. ✅ **B4/C-R3 — within-architecture reporting** (`a8b2572`). Both Δℓ legs decoded from the same
   stack; per-model rows; cross-model = sign-consistency, never a cross-architecture subtraction;
   score leg explicitly labelled external/borrowed; heatmap keyed on provenance.
4. ✅ **A#7/A#8 — depth-sign null** (`0b1123c`). Equal-depth plant ⇒ Δℓ≈0, CI includes zero, NOT
   significant (observed −0.004, CI [−0.014,+0.008]) — the type-I control the depth claim lacked,
   alongside the planted-separation positive control.
5. ✅ **M6 — sequence-identity assertion at the join** (`b949657`). Constant-offset mis-joins (which
   passed Jaccard) now raise; ESM3 carries its input sequence as AA identity (real author numbering
   left as an explicit TODO(weights)).
6. ✅ **M5 — dictionary comparison on the identity frontier** (`7417c0f`). Judged on
   identity-up-to-isometry across a rate–distortion frontier (width,k × ≥5 seeds, mean−2SD), not one
   reconstruction point. Honest finding: a resourced SAE nearly matches the block's identity but only
   by spending 20–80 % more bits → rate-distortion dominance ("geometry wins per bit").
7. ✅ **M3 — cluster-count power threshold** (`fd47dbb`). Underpowered now gates on non-redundant
   held-out clusters; real config pre-registers min_clusters=120 (~100–150 band).
   Also, the earlier correctness pass (`867ab52`): B1/B2 false-significance landmines, M2 Holm
   double-dip, M4 provenance pooling — with 7 regression tests.

**B5/M7 — confidently-wrong slice as the centerpiece — is WEIGHT-DEPENDENT** (needs real activations
+ the DeLong-powered slice at split-freeze); the weight-free scaffold (MPU-0 trust-residual
reproduction) is in place and exercised by the gate. It runs when weights land.

### Remaining minors (low-risk; tracked, not yet done)
- Experiment-script module-global RNG → thread `rng_for` (cosmetic; reproduction already guarded by
  exact-order replay).
- `struct_entropy` is the softmax of the same late head — add the caveat in the paper (it is not an
  independently-early confidence), not a code change.
- Single Δℓ estimand: `est` is the fit_seed[0] point + cluster-bootstrap CI (one estimand);
  `sign_stable` is a reported diagnostic over seeds — judged adequate, left as-is.

### At weights-time (unchanged, boundary facts still `[U]`)
Confirm the `# TODO(weights)` constants (ESM3 d_model/n_layers/seq-only pLDDT; Boltz-2 layer
count/affinity source/hook points; AF3/Protenix output schemas), then run the real experiment.

---

## 5. Decision (made) & current state

**Decision:** re-center on the causal/identifiability triad (C1 identity + C2 wrap-around + C3 trust
axis / confidently-wrong), demote the cross-architecture depth law to a within-architecture
supporting analysis, make the confidently-wrong slice the centerpiece. ✅ *Approved and executed.*

**State of the weight-free pipeline:** all design-coupled fixes in §4 are built, tested, and pushed
to `epistemic-geometry` main (123 tests + ext-smoke GO). The depth-law instrument is now sound
(commitment-onset depth*, type-I-controlled significance, within-architecture framing, cluster-level
power, leakage bound at fit time, sequence-safe joins); the identity comparison is on the
rate-distortion frontier; the causal triad's scaffold is in place.

**What's left is weights-gated**, not design-open: confirm the `# TODO(weights)` boundary facts as
each real adapter lands (ESM3 d_model/n_layers/seq-only pLDDT; Boltz-2 layer count/affinity
source/hook points; AF3/Protenix output schemas), then run C1/C2/C3 on real activations with the
confidently-wrong slice powered at split-freeze. The three remaining code *minors* (above) are
low-risk and do not gate the real run.
