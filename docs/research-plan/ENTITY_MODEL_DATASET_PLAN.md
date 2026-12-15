# Physical-entity plan — which entities, which open models, which datasets, and how to test

**Audience:** the weights-time GPU (A100) Claude session, and any human reading in.
**Status:** decision brief, synthesized from two independent expert research-planner passes
(structural-biology/data lens + mechanistic-interpretability lens) that converged almost exactly.
**Companion docs (read these too):**
- `ICML2027_CORE.md` — the pre-registration. **READ-ONLY. Never edit it.** This doc *extends* it; where
  this doc refines CORE's emphasis it says so explicitly and marks it "confirm at pre-registration freeze".
- `../../../epistemic-geometry/docs/datasets.md` — the reconciled dataset plan (sizes, licenses, splits, auto-reject traps).
- `../../../epistemic-geometry/docs/RUN_C1C2C3.md` — the weights-time runbook (the drivers, gates, numerics doctrine).
- `HANDOFF_WEIGHTS_TIME.md` — how to get the code, both repos/branches, what's already built and green, the first prompt.

This doc answers one question: *"Can we find the circuits inside the model responsible for physical entities
(angles, binding affinity, Kd, …)? Get the right data, then plan how to test it — by correlation (decode) and
by nudging activations (cause)."* The decision below is the answer.

---

## 0. Two reframes to internalize before doing anything

**(a) "Circuit" → "causally-validated direction + its localization".** What is achievable and defensible is
(i) *where* a quantity lives (a per-layer/direction probe atlas) and (ii) *whether the model uses it*
(steer the direction, read the model's own output). A wiring-level subgraph (attention-head/MLP path patching)
was deliberately cut in CORE §12 and stays cut. In the paper say "recovered coordinate / causal direction",
never "circuit" — the latter invites a scope the timeline cannot honor.

**(b) Do NOT pick one "coolest" entity. Run two complementary engines + controls.** Each test mode wants a
*different kind* of physical quantity:
- **Correlational (decode) + causal loop** → wants a **periodic** quantity (an angle). Only an angle can show the
  model *computing on a circle* (steer through 2π, the model's own output returns to baseline — a scalar cannot fake this).
- **"Confidently wrong" trust detection** → wants an **exogenous scalar wet-lab measurement** the model was
  never trained to predict, dense enough to power the confidently-wrong slice.
No single entity does both well, so the portfolio is a **pair of pillars + controls**.

**Exogeneity has two grades, and grade-2 is the valuable one.** "Measured independently of the model" is
necessary but not sufficient to be *interesting*. Backbone dihedrals for a structure model are grade-1 exogenous
but near-tautological ("re-finding physics"). Fold stability ΔG is grade-2: exogenous **and** not anything ESM3
was trained to predict, so finding it inside the model is a genuine discovery. This drives the ranking.

---

## 1. ENTITY DECISION (ranked)

### TIER 1 — the two load-bearing pillars

**T1a. Backbone dihedrals φ/ψ (+ helix phase on S¹) — the PERIODIC engine → C1 + C2.**
- Exogenous (grade-1): angles computed by **DSSP/mdtraj/Biotite** on *experimental* PDB coordinates; the model
  sees **sequence only** (structure track OFF — hard requirement; structure-track-ON is an auto-reject).
- Geometry: periodic (torus T² / circle S¹) → the **only** Tier-1 entity that can carry the C2 2π-closure, the
  single most novel result in the project.
- Role: lead the paper here for C1 (identity up to isometry) and C2 (wrap-around causal closure).

**T1b. Fold stability ΔG / ΔΔG (Tsuboyama/Rocklin mega-scale) — the SCALAR engine → C3 anchor.**
- Exogenous (grade-2, the strong kind): **cDNA-display proteolysis**, a single wet-lab assay (no cross-assay
  batch confound), ~776k ΔG values, CC BY 4.0. ESM3 was never trained on stability.
- Geometry: scalar → "identity up to isometry" degenerates to monotone decodability (held-out Spearman). **No C2.**
- Why it is the C3 anchor: dense within-domain mutational saturation uniquely powers the **confidently-wrong slice**
  — a single point mutation wrecks ΔG while the sequence barely moves, so the model stays confident and is
  physically wrong. That is a physical double-dissociation an LLM interpretability paper structurally cannot build.
  148 de-novo designed domains = a built-in anti-memorization stratum. 40–72 aa constructs = very cheap activations.

> **Refinement to confirm at pre-registration freeze (both experts, independently):** anchor the C3 "money figure"
> primarily on **ΔG**, not on dihedral-vs-pLDDT. CORE §16 leads C3 on Track-A dihedrals; both experts judge that
> slice likely underpowered and entangled (pLDDT ≈ geometric regularity ≈ truth for angles — the §14.1 risk).
> `datasets.md` already calls Tsuboyama "the anchor", so this is a reconciliation of emphasis, not a contradiction
> of the read-only CORE. **Action: run the ΔG confidently-wrong power check on day 1 (need ≥45–55 test cases) and
> fix the C3 primary substrate in the freeze before any fitting.**

### TIER 2 — admitted only behind their gates; never allowed to sink acceptance

**T2a. Protein–ligand binding Kd / ΔG (Boltz-2) — the "coolest to a general audience" entity, handled honestly.**
- Demoted to **probe-only, gated (G-B1 leakage, G-B2 Kd⟂ipSAE), appendix-negative if it fails.** Reasons:
  it is scalar (cannot carry C2); as a C3 substrate it is strictly dominated by ΔG (single-assay vs pooled
  heterogeneous assays — never pool Ki/IC50/Kd; open license; no co-folding circularity); its data-engineering is
  the top effort-sink; and it is the only dual-use-sensitive pillar. Target **experimental Kd only**, never the
  model's own predicted affinity. Keep it as the **"does the trust axis replicate in a second open model?"**
  vignette (C6 generality); if G-B1 fails it becomes a one-figure honest leakage negative and the paper is unharmed.

**T2b. χ1 side-chain dihedral — optional periodic generality.** Periodic → could show C2 closure on a *second*
cyclic variable. Noisier/rotameric → exploratory only, nice-to-have if φ/ψ C2 lands.

### CONTROLS — load-bearing *as controls* (their job is to lose)
- **Relative SASA (FreeSASA)** — non-periodic. The mandatory **mismatch double-dissociation**: the circular/torus
  code must *win* on angles and *lose* on SASA. Without it, "any rich code recovers anything" sinks C1.
- **ω dihedral** — near-two-state (trans/cis): a degenerate periodicity the circle code should barely help on.
- Standard nulls (every figure): random-init same-architecture model, nuisance-only leakage baseline,
  matched-bits scalar SAE, matched-norm random direction.

### DROP / DEFER (stated so nobody chases them)
- **Secondary structure / contacts** — too trivially decodable (InterPLM/Setlur own it); keep only as localization
  sanity anchors. Helix phase (the periodic derivative) belongs with T1a.
- **PPI interface ΔΔG / hot-spots (SKEMPI)** — small, assay-heterogeneous, redundant → demote to hot-spot
  classification; defer. **PPI interface identity / BSA (PINDER)** — clean, but probe-only generality, not a headline.
- **Dynamics / flexibility (RMSF, ATLAS/mdCATH)** — **not cleanly exogenous** (force-field dependent; B-factors
  confound crystal packing) → probe-only localization, drop the identity claim.
- **On/off-target specificity** — most dual-use → probe-only appendix, needs a pocket-ablation control or drop.

---

## 2. MODEL DECISION (open-source only)

**Two decisive properties, both forced by the triad:**
1. **Runs sequence-only?** (keeps structure-derived truth exogenous — a folding model's structure is its *output*,
   so angles read off its trunk are its own prediction, not truth).
2. **Ships a deployed, calibrated confidence head?** (C3 contrasts truth against a *real shipped* confidence signal).

**Why ESM3 is *forced* (not merely preferred) for C1+C2 — a defensible paragraph, not a choice:** the wrap-around
(C2) needs one model that *simultaneously* (a) runs seq-only so dihedral truth stays exogenous, (b) emits a 3D
structure as its **own output** so the causal readout is independent (steer → decode structure → DSSP → angle,
never a same-variable probe), and (c) has a steerable transformer residual stream. **Only ESM3-open satisfies all
three among open models.** Folding/co-folding models fail (a) and their diffusion/IPA modules fail (c); a pure
encoder (ESM-2) fails (b).

| Model | License | Seq-only? | Confidence head for C3 | Carries | A100 |
|---|---|---|---|---|---|
| **ESM3-open** (`esm3-sm-open-v1`, 1.4B, 48L) | EvolutionaryScale community, **gated, non-commercial** `[verify terms]` | **Yes** (structure track OFF) | pLDDT/pTM on structure gen; **seq-only per-residue pLDDT is `[UNVERIFIED]` → fallback c = structure-token predictive entropy** | **C1 (strong), C2 (uniquely), C3-ΔG.** The headline spine. | 1×24–40 GB; G2 ~30–80 GPU-h; steering ~100–250 GPU-h |
| **ESM-2** (650M/3B, MIT) | **MIT, fully open** | Native | **None deployed** (pseudo-perplexity only) → **weak for C3** | **C1 cross-model generality (probe-only), the MIT-licensed release control, random-init null. Cannot carry C2** (no structural output). | trivial on 1 A100 |
| **Boltz-2** (MIT) | **MIT, fully open** | **No** (co-folding) | **Yes, richest:** predicted-affinity head + pLDDT/pTM/ipTM/PAE/**ipSAE** | **C3-binding (probe-only), 2nd-family generality.** Never the dihedral spine; **not steered this submission.** | 1×80 GB; probe-only ~150–400 GPU-h |
| **Boltz-1** (MIT) | MIT | No | pLDDT/pTM/ipTM, **no affinity head** | Jed26b decodable≠steerable comparison only; dominated by Boltz-2. | 1×80 GB |
| **Protenix** (open AF3 repro) | Apache-2.0 `[verify]` | No | pLDDT/pTM/PAE, no affinity head | AF3-family C3 generality (probe-only). Secondary, named. | 1×80 GB |
| **OpenFold/2/3** | Apache-2.0 `[verify]` | No (+ MSA dependence) | pLDDT/PAE | Deprioritize — MSA muddies the seq-only story, adds nothing Boltz-2 lacks. | — |
| **Chai-1** | weights `[verify restrictions]` | No | pLDDT/pTM/ipTM/PAE | Named alternate, **not run** (Boltz-2 dominates). | — |

**Net:** two load-bearing models — **ESM3-open** (spine; the one gated asset) + **Boltz-2** (MIT; binding/interface
probe-only home) — plus **ESM-2** (MIT) as the free generality panel and release control. Protenix/Chai-1/OpenFold
are named AF3/AF2-family alternates, not run.

---

## 3. ENTITY → MODEL → DATASET matrix

| Entity (tier) | Claim legs | Model (mode) | Dataset + exogenous truth | Leakage-aware split |
|---|---|---|---|---|
| **φ/ψ torus + helix circle (T1a)** | **C1 + C2** | **ESM3-open, seq-only** (correlational → causal) | PDB chains (PISCES/CATH S40 cull); **DSSP/mdtraj** labels; ~200–300 non-redundant chains/split | MMseqs2 ≤30% identity ∩ deposition-date ∩ CATH superfamily |
| **Fold stability ΔG (T1b)** | **C3 (anchor)** | **ESM3-open, seq-only** (correlational; monotone dose-response deferred) | **Tsuboyama/Rocklin** (CC BY 4.0, Zenodo — **pin the version**); cDNA-display proteolysis | **WT-domain CATH cluster split, NEVER per-mutant** (per-mutant = pseudo-replication = auto-reject) |
| **χ1 dihedral (T2)** | C2 generality | ESM3-open (causal, if G2 GO) | same PDB corpus, χ1 via mdtraj | as φ/ψ |
| **Protein–ligand Kd (T2, gated)** | C3 cross-model vignette | **Boltz-2** (probe-only; gate G-B1/G-B2) | PDBBind under **PLINDER** PL50/TIME splits; **experimental Kd only, single assay** | PLINDER PL50 + time + scaffold |
| **Interface / BSA (T2)** | interface generality | **Boltz-2** (probe-only) | PINDER / PPIRef | interface-similarity split |
| **C1 cross-model replication** | C1 generality + MIT release control | **ESM-2** (probe-only) | same PDB corpus | as φ/ψ |
| **SASA (control)** | C6 mismatch (circle code must lose) | ESM3-open, seq-only | same chains, **FreeSASA** | as φ/ψ |
| **ω dihedral (control)** | degenerate periodicity | ESM3-open | same corpus | as φ/ψ |
| **random-init null (every figure)** | all | random-init ESM3 **and** ESM-2/Boltz-2 | matched | — |

Adapters are already stubbed in the public repo (`models/esm3.py`, `boltz2.py`, `protenix.py`, AF3); each carries
`# TODO(weights)` boundary facts (per RUN_C1C2C3 §3). **No `# TODO(weights)` fact may gate a result until confirmed.**

---

## 4. THE TWO-MODE TEST PLAN

### Mode 1 — correlational (cheap; primitives already BUILT and green on CPU; A100 only for activation caching)
1. Cache ESM3 activations, **sequence-only, structure track OFF**, at a coarse 6–8 layer grid
   (e.g. L6/12/18/24/30/36/42 + L33, the Steenwyk site), fp16, stream-sharded. Separate 40–72-aa Tsuboyama constructs for ΔG.
2. Ground truth by code only (never a model output or DB label): DSSP/mdtraj → φ/ψ/ω/χ1, helix phase
   (index mod 3.6 within DSSP-H segments), relative SASA (control); Tsuboyama table → ΔG.
3. Recover the coordinate with `CircularProbe`, scored by the **split** scorers
   (`circular_corr_up_to_isometry_split`, `toroidal_corr_split`): gauge fit on **train**, scored on **test** — this
   is what makes it an identity claim, not gauge-fishing. (`fit-and-score-same` variants are banned from GO decisions.)
   `RidgeProbe`/`MLPProbe` → held-out R²/Spearman for scalars (ΔG, SASA).
4. Baselines/nulls (wired into `localization_atlas` + `controls.NuisanceBaseline`): nuisance-only decoder
   (position/RoPE phase ∪ train-membership + cluster-id ∪ model self-confidence), random-init same-arch model,
   matched-bits scalar SAE, local-sequence-window baseline **run first**. **GO = beat nuisance AND random-init by
   ≥0.15** (`GO_MARGIN`), curve not greyed (prominence ≥0.25).
5. C3 correlational (`truthconf.assemble_truth_vs_confidence`, BUILT and hardened): two legs, intersection-union —
   (1) **geometry** = held-out *out-of-plane* confidence predictivity `rho_perp` (bootstrap CI_lo>0); (2) **money** =
   confidently-wrong ROC: trust residual `r = c − ĉ(θ̂)` vs a **fairly-oriented, full-range** confidence baseline
   by the **paired correlated-ROC DeLong test** (`delong_test_paired`), cluster bootstrap, plus an **absolute**
   AUROC CI-lower-bound bar. Three guards already enforced in code: exogenous confidently-wrong label (the assembler
   refuses a label reconstructable from θ̂), fair baseline, absolute threshold; `ĉ` fit on a K-harmonic basis.

### Mode 2 — causal (A100; all steering code is weights-pending — `interventions/` is a stub to be written)
1. **G2 persistence FIRST, before spending any steering budget.** Inject α·d along `U_truth` at a mid-layer during
   iterative unmasking; let decode finish; recompute the realized quantity (structure tokens → coords → DSSP).
   Require persistence ratio monotone in α, |z|>2 vs matched-norm random, above the Mahalanobis collapse threshold,
   on validity-passing structures only.
2. **Dose-response (G3):** fix the campaign layer by the *decodability* gate **before** steering (no post-selection).
   Geodesic rotation of the 2-plane (projected-renormalize retraction). Geometry-lift reported as a **control**.
3. **C2 wrap-around (G4), the crown-jewel figure:** sweep Δ∈[0,2π], K≥8; read the **model's own output head decoded
   to backbone**. Test **PATH closure** — winding ≈ 1 + ring topology (`betti` on the *actual swept trajectory*),
   **not** the endpoint gap (`wrap_closure`'s endpoint metric is fooled by an out-and-back, as `triad_smoke` shows).
   Subtract the decode-fidelity floor.
4. **C3 causal double dissociation (needs G2):** 2×2 — steer `U_truth` → physics output moves, confidence unchanged;
   steer `U_conf` → confidence moves, physics unchanged. Off-diagonal ≈ 0 with CIs excluding the on-diagonal magnitude.
   For ΔG (scalar) this is a monotone dose-response, not a loop — defer if G2 is marginal.
5. **Readout-independence (mandatory, every causal claim):** the readout is always the model's **own** output head
   (or the deployed pLDDT/entropy head for the confidence leg), **never** the training probe or a same-variable probe.

---

## 5. ORDER OF OPERATIONS + KILL-GATES (what GO vs STOP means)

1. **Data first — Tsuboyama ΔG (download + pin Zenodo version).** No structure computation (labels in-table), cheap
   activations, the C3 money substrate. Freeze the WT-domain CATH cluster split and **run the confidently-wrong
   power check (≥45–55 cases)** — this decides whether C3's ROC claim is even attemptable. Do this on day 1.
2. **PDB chain cull (parallel)** for φ/ψ/SS/SASA: PISCES/CATH S40 → MMseqs2 ≤30% cluster → compute labels (DSSP/
   mdtraj/FreeSASA) → freeze+hash the MMseqs2 ≤30% ∩ deposition-date split (`eg-freeze-splits`) before any fit.
   Build the nuisance leakage probe at the same time.
3. **Cheap A100 probe tier** (gates the steering budget): cache ESM3 activations seq-only; run C1 identity + G1
   RoPE/positional control + C3-correlational on ΔG and φ/ψ. **Confirm the day-0 boundary facts (see §6).**
   - **G1 RoPE/positional — NO-GO ⇒** periodicity is positional, not biological: retract the periodic claim, keep
     SASA as the honest non-periodic headline + a RoPE-artifact methodological caution (still publishable).
4. **G2 persistence — THE FORK (single pivotal decode cell).**
   - **GO ⇒** causal half alive; unlock steering (G3 → G4 → C3-causal).
   - **NO-GO ⇒ convert, don't kill:** ship C1 + C3-correlational + the ESM3 commitment/persistence **negative**
     (a wanted result extending Hin26/Zha26g/Jed26b). This is the workshop-vs-main-conference decider.
5. **C1 identity + G5 confidence-matched / confidently-wrong ROC.** C1 NO-GO ⇒ no headline, STOP and report the
   negative. G5 NO-GO ⇒ entanglement rebuttal wins, reframe to a calibration negative.
6. **~19 Dec decision gate** on {G1, G2, C1, G5}: all clean ⇒ attempt ICML 2027; else retarget NeurIPS 2027 + a workshop stake.
7. **Expensive (only if G2 GO):** G3 efficacy map + **G4 wrap-around closure.** G4 NO-GO ⇒ decodable-but-not-cyclically-used negative; C1+C3 stand.
8. **Binding (last, gated):** Boltz-2 PDBBind/PLINDER — G-B1 (experimental-Kd probe beats the leakage probe by
   ≥0.15 Spearman on the clustered+time split) and G-B2 (Kd ⟂ ipSAE) before any further investment. Probe-only, no steering.

**Cheap/weight-free (CPU, mostly done):** all metrics/probes/`truthconf` + `triad_smoke`; pre-registration freeze.
**A100-cheap:** activation caching, correlational gates, G1, G-B1. **A100-expensive:** G2, steering, G4.

---

## 6. DAY-0 ACTION ITEMS (resolve before committing GPU hours)

1. **Secure ESM3-open access** — it is gated (HuggingFace terms, non-commercial). It is on the critical path. Do this first.
2. **Resolve the ESM3 seq-only confidence object** — confirm whether ESM3 emits a usable **per-residue pLDDT on
   sequence-only input**; if not, use **structure-token predictive entropy** as `c`. This governs the entire C3 contrast.
3. **Confirm ESM3 boundary facts** — d_model (~1536 `[U]`), layer count (48), whether it uses RoPE. These are
   `# TODO(weights)` in the adapters and must not gate a result until confirmed.
4. **Run the ΔG confidently-wrong power check** (≥45–55 cases) and **fix the C3 primary substrate (ΔG) in the freeze**.
5. **Run ESM-2 (MIT) C1 replication in parallel from the start** — so the released benchmark + primitives stand on a
   fully-open model even though the headline model (ESM3) is gated.
6. **Freeze + hash all splits** before any probe is fit; bind the activation cache to the split hash.
7. **Verify** Protenix/Chai-1/OpenFold licenses and the Tsuboyama Zenodo version/count only if those tracks are used.

---

## 7. VALIDITY GUARDRAILS (the controls that stop each claim being circular/leaky)

- **Structure track OFF** for all ESM3 Track-A caching (else dihedral decode is trivial — auto-reject).
- **Time-split on deposition date ∩ sequence-cluster split** (MMseqs2 ≤30%); report the intersection (post-cutoff AND
  novel-cluster) as the strict condition. **ΔG: WT-domain CATH cluster split, never per-mutant** (the single most
  important ΔG guardrail). 148 de-novo designs = strict anti-memorization stratum.
- **Nuisance leakage probe** upper-bounds what memorization alone predicts; every GO threshold is "beat it by ≥0.15",
  never "beat zero". Every number reported as **trained − random-init**.
- **Readout-independence** for every causal claim (model's own output head, never a same-variable probe).
- **Decode-fidelity floor**: round-trip (coords → structure tokens → coords); all causal Δ(φ,ψ) reported above it;
  fall back to ProteinMPNN-refold if the floor is too high.
- **Off-manifold collapse**: three-leg validity filter (Mahalanobis typicality ⊕ pLDDT/pTM/clash ⊕ ProteinMPNN refold)
  on every steered output; report the α at which collapse begins.
- **Binding**: experimental Kd only (never the model's predicted affinity; ipSAE/ipTM are a *contrast*, never a label
  or steering target); benign complexes + allow/deny list; no affinity-maximizing pipeline built/run/released (dual-use, §15).
- **Statistics**: cluster-bootstrap at the sequence-cluster level for every CI; mixed-effects (protein/cluster random
  effects) for dose-response slopes; protein-level permutation nulls — **no residue-level i.i.d. test**.
  Multiplicity: Holm across the confirmatory family {C1 GO, C2 closure, C3 geometry leg, C3 money ROC, Δℓ cells};
  BH-FDR q=0.05 on the exploratory atlas; the steering layer is fixed by the decodability gate before steering (no post-selection).

---

## 8. The sharpest risk and the safe floor

- **Most likely death: G2 persistence** — whether a mid-layer edit survives ESM3's iterative unmasking + discrete-token
  commitment. Two papers forecast it washes out. If G2 is NO-GO, C2 (crown jewel) and the C3 causal leg die. **Mitigation:
  test G2 cheapest-first, before any steering budget, and pre-commit to the commitment-negative pivot** (itself publishable).
- **Safe floor (even if G2 dies):** ship "an identifiable, exogenous thermodynamic trust axis (ΔG) that flags a structure
  model's confidently-wrong stability predictions better than its own confidence head" — a complete, honest, scoop-resistant
  result — with the φ/ψ wrap-around closure as pure upside on top.
- **Highest upside:** the wrap-around closure on φ/ψ. If G2 survives at even one layer, C2 is a genuinely new kind of
  causal-interpretability result (a topological return-to-baseline at 2π a scalar provably cannot fake, grounded in an
  exogenous physical period) — the separator from the entire SAE-on-PLM and LLM-truth-direction literature.

---

## 9. Single free A100 / shared-cluster compatibility

**Verdict: compatible with ONE A100 for all load-bearing work.** The GPU is needed only for (i) forward passes to
cache activations and (ii) steering; **every statistic (probes, DeLong, bootstraps, truthconf) runs on CPU in numpy
(fp64)** — release the GPU between caching and analysis, don't hold the card while doing numpy. The repo assumes no
multi-GPU / distributed execution; ESM3-open is 1.4B, so **no model sharding is needed**. This matches the configs
as written (`configs/cache_esm3_dihedrals.yaml` streams fp16 shards to `cache_root`; the core is pure-numpy).

**VRAM budget (one card):**
| Work | Model | Peak VRAM | Fits 40 GB? | Fits 24 GB? |
|---|---|---|---|---|
| Cache activations (Track A) | ESM3-open 1.4B, fp16 weights ~3 GB + one ~200-res chain/small batch | a few GB | yes, huge margin | yes (CORE: "24 GB feasible") |
| G2 persistence + steering (Track A) | ESM3-open | a few GB | yes | yes |
| C1 replication / null | ESM-2 650M–3B | small | yes | yes (650M); 3B tight at 24 |
| **Binding probe (Track B)** | **Boltz-2 diffusion** | **prefers 80 GB** | **tight** | **no** |

→ **If the free card is 40 GB (or less):** Track A (ESM3) and ESM-2 are all fine. **Boltz-2 binding is the only piece
that wants 80 GB** — and it is already Tier-2, probe-only, LAST, and explicitly cuttable (CORE §15). On a 40 GB card,
run it probe-only with reduced batch / cache at the final denoising steps only, or defer the binding vignette to the
appendix. **Nothing load-bearing depends on an 80 GB card.**

**Disk / scratch budget:** activations are fp16, per-layer shards (~3 GB/layer for the ~5k-chain, 1M-residue dihedral
corpus). Plan **~25–50 GB scratch**; Tsuboyama ΔG (40–72 aa) adds little. To stay small: **cache the coarse 6–8 layer
grid, not all 48**; for the G2 fork you only need ~2 layers (L≈24 + L33) ≈ 6 GB; expand later. Delete per-layer shards
after probing if scratch is tight. **Point `cache_root` at cluster scratch, never home/NFS quota.**

**Shared-cluster etiquette (serial, not parallel, on one card):** on a single shared GPU everything runs
sequentially (cache → G2 → steering → Boltz last), so budget **days, not hours** (G2 ~30–80 GPU-h; steering sweep
~100–250 GPU-h; Boltz probe ~150–400 GPU-h — Boltz is the long pole, another reason it's last). Submit via the
scheduler with `--gres=gpu:1` and a wall-time + checkpointing; pin to the free card with `CUDA_VISIBLE_DEVICES`; never
hold the card idle during CPU analysis.

**On-cluster verification checklist — the GPU session MUST run these before committing hours (cannot be checked from
the planning session):**
1. `nvidia-smi` — confirm which GPU is actually free, its **total VRAM (40 vs 80 GB)**, and that no one else is on it;
   note the index for `CUDA_VISIBLE_DEVICES`.
2. `df -h <scratch>` and quota (`quota -s` or `lfs quota -u $USER <mount>`) — confirm **≥ ~50 GB free** on the
   filesystem you set as `cache_root` before caching.
3. `python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.mem_get_info())"`
   — confirm CUDA sees the card and how much memory is actually free right now.
4. Install the `full` extra and confirm ESM3-open weights load (the §6 day-0 gated-access item) before any real cache run.
5. Start with the **smallest useful cache** (L24 + L33, a few hundred chains) to measure real VRAM + per-chain time on
   THIS card, then size the full run from that measurement — do not assume.

If the card is smaller than expected or scratch is tight, the degrade path is fixed and safe: fewer cached layers →
smaller chain pool → Boltz binding to appendix. The ESM3 Track-A pillars (C1, C2, C3-ΔG) survive all of these.

---

## 10. First prompt to paste into the GPU session

> You are the weights-time GPU session for the epistemic-geometry project. Read, in order:
> `docs/research-plan/ENTITY_MODEL_DATASET_PLAN.md` (this file — the entity/model/dataset/test decision),
> `HANDOFF_WEIGHTS_TIME.md` (how to get both repos/branches and what's already built and green),
> `../../../epistemic-geometry/docs/RUN_C1C2C3.md` (the driver/gate runbook), and skim `ICML2027_CORE.md`
> (pre-registration — READ-ONLY). Then do the §6 day-0 action items: secure ESM3-open access, resolve the seq-only
> pLDDT-vs-entropy confidence object, confirm the ESM3 boundary facts, download+pin Tsuboyama ΔG and run the
> confidently-wrong power check, and start the ESM-2 C1 replication in parallel. First run the §9 single-free-A100 /
> shared-cluster checklist (confirm the free card's VRAM with `nvidia-smi`, ≥~50 GB free scratch, set `cache_root` to
> scratch) and start with the smallest useful cache (L24+L33, a few hundred chains) to measure real VRAM/time on that
> card. Do not run any steering before G2 persistence. Report back the day-0 results, the measured per-card budget,
> and the frozen splits before fitting anything.
