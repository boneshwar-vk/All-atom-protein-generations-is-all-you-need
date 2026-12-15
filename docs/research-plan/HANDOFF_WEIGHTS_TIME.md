# HANDOFF — weights-time execution brief (read me first)

**Purpose.** You are a fresh Claude Code session on a GPU server (A100s). The weight-free pipeline is
built, reviewed, and green; your job is to take it to **weights-time** — run the real models and
execute the C1/C2/C3 claims on real activations. This file is the context that does NOT travel with a
new session (the prior conversation history is gone); everything else lives in git. Read this, then
the docs it points to.

---

## 0. The two repositories (both already pushed; clone both)

| role | repo | branch | auth |
|---|---|---|---|
| **code** (public) | `github.com/boneshwar-vk/epistemic-geometry` | `main` | none needed |
| **plan + this handoff** (private) | `github.com/boneshwar-vk/All-atom-protein-generations-is-all-you-need` | `claude/sharp-bell-3hmd24` | needs your GitHub auth |

```bash
git clone https://github.com/boneshwar-vk/epistemic-geometry.git
git clone -b claude/sharp-bell-3hmd24 https://github.com/boneshwar-vk/All-atom-protein-generations-is-all-you-need.git
```
The private repo needs GitHub auth on this box (`gh auth login`, an SSH key, or a PAT in the URL).
**Never commit the private repo's contents into the public one.** Develop the code on `main` (public)
and the plan on `claude/sharp-bell-3hmd24` (private); commit+push when a step is done and verified.

**Standing constraint:** `docs/research-plan/ICML2027_CORE.md` is the pre-registration — treat it as
read-only (do not edit it).

---

## 1. Confirm the pipeline is green before touching weights
```bash
cd epistemic-geometry
python -m pytest tests/ -q                      # expect: 148 passed
python experiments/ext_smoke/run_ext_smoke.py   # expect: GATE ext-smoke: GO
python experiments/triad_smoke/run_triad_smoke.py  # expect: GATE triad-smoke: GO
```
The core is **pure-numpy** (no torch/scipy/sklearn/matplotlib as hard deps). Those are lazy-imported
ONLY inside the real model adapters — keep it that way so the weight-free gates stay CPU-only.

## 2. Read these, in order
1. `epistemic-geometry/docs/RUN_C1C2C3.md` — the weights-time runbook: the gated, cheapest-first
   decision tree for C1/C2/C3, GO/NO-GO branches, and the hardened C3 doctrine. **Start here.**
2. `epistemic-geometry/RUN.md` — the general runbook: verb sequence, go/no-go gates, and §3 the
   **`# TODO(weights)` boundary facts** you must confirm per adapter before any result counts.
3. `All-atom.../docs/research-plan/plan_1_critique_and_revision.md` — why the thesis was re-centered.
4. `All-atom.../docs/research-plan/ICML2027_CORE.md` — the pre-registration (read-only).

---

## 3. The thesis (one paragraph)
A protein foundation model stores a **physical truth coordinate** (a backbone dihedral / ΔG) as an
identifiable **gauge-free** coordinate (**C1**, identity up to O(2)/product-O(2) isometry), it
**causally uses** it — steering the recovered coordinate through 2π makes the output dihedral trace a
**closed loop** (**C2**) — and a **trust axis** read off it (the trust residual = confidence not
explained by the truth coordinate) flags the model's **confidently-wrong** outputs better than its own
confidence head (**C3**). The layer-depth law (Δℓ) is **demoted** to within-architecture support, not
a headline.

**Novelty ranking (two-reviewer verdict — LEAD WITH C2):** `C2 (periodic causal closure) > C1
(gauge-free identity) > C3-correlational`. C3-correlational (trust residual beats confidence) is a
*transfer of a known LLM result* and is the most scoopable leg. The genuine differentiators are the
**exogenous physical coordinate identifiable up to isometry** and **continuous periodic-closure
steering in a structure model** (no prior art). **Honest call:** strong *workshop* paper on the
correlational branch alone; *main-conference* only if C2 closure + the C3 2×2 dissociation land on a
real model — i.e. only if **G2 persistence survives**.

---

## 4. What is already built and VERIFIED (do not rebuild or re-litigate)
Public repo `epistemic-geometry`, recent commits (newest first): `88c0678` (C3/C2 hardening),
`ce222d3` (C3 assembler + triad smoke), `17ab5a2` (paired DeLong), `6e6f894` (runbook).

- **Metrics** (`src/epistemic_geometry/metrics/__init__.py`): identity-up-to-isometry (circular /
  toroidal, split form), `trust_residual`, `delong_ci`, **`delong_test_paired`** (correlated-ROC test
  — covariance cross-term independently Monte-Carlo-verified correct, FP rate 0.009 < 0.025 nominal),
  `wrap_closure`, `betti`, `depth_star` (commitment-onset), `delta_ell`.
- **C3 assembler** (`src/epistemic_geometry/truthconf.py`) — `assemble_truth_vs_confidence(...)` and
  `assemble_truth_vs_confidence_from_cache(...)`. Two expert methods reviews hardened it; these guards
  are LOAD-BEARING, keep them:
  - GEOMETRY is **held-out out-of-plane predictivity** (`rho_perp`): the confidence direction's
    component orthogonal to the truth plane, frozen on TRAIN, tested on HELD-OUT TEST. Point and CI
    both on test (point lies inside its CI); raw orthogonality is NOT evidence.
  - MONEY has three guards: (a) **EXOGENEITY** — refuse a confidently-wrong label reconstructable from
    the recovered angle (else `r`, living in the truth basis, predicts it tautologically); (b) **FAIR
    BASELINE** — compare against fairly-oriented, full-range confidence, not the slice-crippled raw
    `c`; (c) **ABSOLUTE AUROC(r) threshold** (DeLong CI). `c_hat` uses a **K-harmonic** basis so a
    one-latent-read-nonlinearly confidence can't masquerade as a second axis. Fails closed on
    non-exogenous / empty-slice / NaN.
- **Gates (weight-free, green):** 148 tests; `ext_smoke` (the Δℓ pipeline) GO; `triad_smoke` (the C2
  closure + C3 GO/NO-GO matrix) GO. The triad matrix fires GO only for a genuine exogenous second
  axis and NO-GO for two-heads-on-one-latent / non-exogenous-label / unrelated-label / well-calibrated.

## 5. What is WEIGHTS-PENDING (your job on the A100s)
The model adapters are scaffolded with `# TODO(weights)` boundary facts; confirm each against
`RUN.md §3` before any number counts.
- **Environment:** install torch + the model packages (ESM3-open ~1.4B, 48L, **structure track OFF**
  for the truth legs; Boltz-2, MIT). Lazy-import them only inside the adapters
  (`src/epistemic_geometry/models/esm3.py`, `boltz2.py`). ESM3 is the cleanest first target.
- **Order (cheapest-first, per `RUN_C1C2C3.md`):** freeze split + cache real activations → **C1
  identity** (probe-only; the foundation; GO = beats nuisance/random-init/scalar by ≥0.15) → then the
  decisive fork:
- **➤ FIRST REAL EXPERIMENT — de-risk G2 persistence early.** G2 (does a mid-layer edit along the
  truth coordinate survive to the output?) gates ALL the causal work (C2 closure, C3 2×2
  dissociation), and the plan names it the **most likely death**. Run the smallest G2 test on ONE
  clean target (ESM3-seq-only φ/ψ) before spending the rest of the GPU budget. If G2 dies, the paper
  converts to C1 + C3-correlational + the commitment negative (a workshop paper) — know that early.
- **If G2 GO:** C2 wrap-around closure (test **PATH** closure — winding + `betti` on the *actual swept
  trajectory* — not the endpoint gap, which an out-and-back fools) and the C3 2×2 causal dissociation.
- **C3 real data:** the confidently-wrong label MUST be **exogenous** (predicted≠deposited φ/ψ, or
  held-out ΔG error from Tsuboyama), never derived from the recovered angle; power the slice to
  **~45–55 cases** at the cluster level; benchmark the trust residual against a **STRONG** baseline (a
  trained correctness/linear probe and model entropy), not only the confidence head.
- `eg-persistence` and `eg-wraparound` are currently honest **GATED stubs** — you implement their
  bodies (steering / residual-stream writes) here, using the `interventions` module + weights.

## 6. Numerics / hygiene doctrine (keep)
Per-call seeded RNG (`rng_for`); fp16 storage / fp64 math; leakage-aware frozen+hashed splits (every
analysis verb hard-stops unless the cache was built under the frozen split); cluster bootstrap;
Holm on the confirmatory family (C1 identity, C3 money ROC, C3 geometry, C2 closure, Δℓ cells — the
geometry leg is a CI, so convert to a p-value or pre-register α-spending) + BH on the exploratory
atlas; every reported number is `trained − random-init`; the model's own score is `self_score_trivial`
(localizer only, never reported).

---

## 7. First prompt to paste into the new session
> Read `docs/research-plan/HANDOFF_WEIGHTS_TIME.md` in the private repo, then
> `epistemic-geometry/docs/RUN_C1C2C3.md` and `RUN.md §3`. Confirm the weight-free gates are green
> (`pytest tests/ -q`, `ext_smoke`, `triad_smoke`). Then set up the ESM3-open environment on the
> A100s (structure track OFF), confirm the `# TODO(weights)` boundary facts, and propose the smallest
> **G2 persistence** de-risk experiment on ESM3-seq-only φ/ψ as the first real run. Do not edit
> `ICML2027_CORE.md`. Keep the pure-numpy core free of hard torch deps (lazy-import in adapters only).
