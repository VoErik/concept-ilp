# Handoff & Next Steps (`concept-ilp`)

*Last updated: 2026-12-22*

## 1. Project Vision & Core Constraints
- **Goal:** Actionable, faithful post-hoc interpretability for arbitrary black-box vision models (inspired by Kristian Kersting's XIL, but working on *any* black-box classifier rather than requiring an inherently interpretable architecture from the start).
  - **Phase 1:** Learn logic rules (via Popper ILP) over unsupervised SAE concepts that faithfully describe what the *model* actually learned — including Clever Hans confounders.
  - **Phase 2:** Human inspects concepts & rules and edits the logic rule (e.g. broadening a confounded concept or deleting a spurious one).
  - **Phase 3:** Align the black-box classifier to the edited rule while defeating duplicate concepts / the Hydra effect and keeping the SAE drift-free, then re-run Phase 1 on the same frozen SAE to verify closed-loop alignment.
- **Domain-agnostic constraint:** Everything must generalize beyond CLEVR to natural images (ImageNet, Waterbirds) and medical images (dermoscopic images, X-rays). Avoid dataset-specific hacks (e.g. border-is-background assumptions or color-jitter-only edits).
- **Environment note:** Datasets (`CLEVR-Hans3`, etc.) and checkpoints (`runs/hans3`, `runs/hans3/concepts_e2e`, `runs/hans3/concepts_e2e_b10`) live on the user's local machine, not in the remote VM. Keep dependencies within `pyproject.toml` (`torch`, `numpy`, `scipy`, `matplotlib`, `tqdm`, `pyyaml`, `timm`, `toolbox`, `popper`).

---

## 2. Current State & Verified Results

### Baseline Classifier (`runs/hans3`, DINOv2 ViT-S/14 reg4, `grid=(37, 37)`)
- **Train acc:** `100.0%`
- **Test acc:** `85.1%` (**class 0: `56.3%`**, class 1: `99.1%`, class 2: `100.0%`).
  - CLEVR-Hans3 ground-truth rules / training confounders:
    - Class 0: *large cube + large cylinder* (confounder: *large cube is gray*)
    - Class 1: *small metal cube + small sphere* (confounder: *small sphere is metal*)
    - Class 2: *large blue sphere + small yellow sphere* (none)
  - Note: in official CLEVR-Hans3, **`val` is confounded just like `train`** (`clevr.py`); only `test` is unconfounded.

### Phase 1: End-to-End BatchTopK SAEs (`k=8`, `1024` latents, `aux_k=32`, `matryoshka=[64, 256]`)
- **`blocks.10` (`concepts_e2e_b10`):**
  - Hard-SAE test fidelity: **`98.7%`** (`FVU 0.120`, `100%` active latents, `patches-only 94.4%`, `prefix-only 48.2%`).
  - Propositional `RuleSet (removal)` test fidelity: **`84.1%`** (beating depth-4 CART tree `83.5%`), Popper runtime `0.5s`.
  - Extracted class-0 rule: `class0(A) :- blocks10_c36(A), blocks10_c23(A).` (`test P/R 0.96/0.26`), where `c23` = *gray cube* and `c36` = *top of large cylinders*.
  - Extracted class-1 rule: `class1(A) :- blocks10_c13(A).` (`c13` = *small metal cube*; missing `small_sphere` because `c13` alone already achieves ~90% test precision on CLEVR-Hans3 without sphere-removal counterfactuals).
- **`blocks.8` (`concepts_e2e`):**
  - Hard-SAE test fidelity: **`97.1%`** (`FVU 0.125`, `100%` active, `patches-only 99.0%`, `prefix-only 42.4%`).
  - Propositional `amax` rules have a lower ceiling (~57%) at `blocks.8` because `blocks.8` stores atomic attributes without object binding.
  - Domain-agnostic unsupervised regions (`regions.py`: batched GPU Feature-SLIC + semantic RAG merge + attribution filter): **`98.5%` fidelity / `84.1%` acc** on `21.2%` image area (`mean 5.31` regions, `min 1`) vs. background-only `42.8% / 33.7%`, recovering `+10.2%` (`TOP=8`) object-binding gain.

### Phase 2 & 3: Unified Semantic Rule Loss + Pixel-Space Region Counterfactuals (`align.py`)
- **Key lesson from earlier failure:** Activation-space token transplanting at `blocks.10` dropped class 0 from `56.3% → 52.9%` despite `99.9%` counterfactual accuracy because 10 layers of upstream self-attention had already leaked the gray cube into surrounding tokens and `c23`'s correlated twins (`c48`, `r=0.91`, jumped straight to #2 attribution — textbook Hydra effect).
- **Working mechanism (`align.py`, `notebooks/align.ipynb`):**
  1. User writes the corrected DNF rule via `RuleEdit` (e.g. `RuleEdit(class_id=0, clauses=[((23, 80, 120), 36)], remove=(23,))`).
  2. `build_counterfactual_bank` expands `remove` (+ correlated twins via `find_concept_cluster`), `donors`, and `keep` to whole unsupervised object regions (`regions.partition_regions`), runs harmonic ROAD inpainting (`removal.impute`) in parallel, and extracts feathered single-object cutouts.
  3. `freeze_upstream` freezes `blocks.0..LAYER` so the SAE has **0% drift**.
  4. `align_classifier` trains downstream layers on clean anchors (+ non-target KL) plus real RGB composite counterfactuals fed from block 0, evaluated live by the frozen SAE + `RuleEdit` with confidence-weighted `semantic_rule_loss` (weight `|2r - 1|`) and anti-seam-shortcut pasted negatives.
- **Verified closed-loop result on `blocks.10`** (`edit = RuleEdit(class_id=0, clauses=[((23, 80, 120), 36)], remove=(23,))`):
  - **Test accuracy:** `85.1% → 93.3%` (**class 0: `56.3% → 80.9%`, +24.6 pts**; class 1: `99.1% → 98.9%`; class 2: `100.0% → 100.0%`).
  - **Confusion matrix (test):** **`99.8%` precision on class 0** (`607 TP`, literally **1 FP out of 1,500** non-class-0 images). All remaining 143 errors (`65 → class 1`, `78 → class 2`) are recall misses on matte/rubber non-gray large cubes not covered by single-face donors `c80`/`c120` (`pos_valid = 47%`).
  - **Hydra defeated:** `c48` disappeared completely; `c120` (#3) and `c80` (#5) moved into `test` top-8.
  - **Symbolic rule flipped:** Re-extracted test rule changed from `class0 :- c23, c36` (`recall 0.26`, RuleSet acc `71.2%`) to **`class0 :- c59, c36, c3`** (`recall 0.99`, RuleSet acc **`84.5%`**), where `c59` = multi-color large cubes and `c3` = top of cubes.
  - **Important donor hygiene lesson:** Round 2 added gray-dominant `c59` to the donor group (`((23, 59, 80, 120), 36)`), which polluted the donor pool with gray/near-gray cubes, brought `c48` back, and dropped class 0 `80.9% → 73.5%`. Donor concepts must remain strictly non-confounded.

---

## 3. Plan for Next Steps (Priority Order)

### Step 1 — Run & evaluate Phase 3 alignment on `blocks.8` (`notebooks/align.ipynb`)
- Point `CONCEPTS = "runs/hans3/concepts_e2e"`.
- Inspect `blocks.8` top class-0 concepts (`c56`, `c38`, `c34`, `c4`) with `show_concept` to identify `OLD_CONCEPT`, `KEEP_CONCEPTS`, and strictly non-gray cube donor(s).
- Preview counterfactuals (`preview_counterfactuals`) before training (`r > 0.6`, `rem < 0.1` on `Pos CF`).
- Run `align_classifier` with a slightly lower learning rate (`lr=1e-4`, `epochs=5–6`) because `freeze_upstream` leaves **3 blocks (`blocks.9..11`) + head** trainable.
- Compare OOD class-0 recall & precision against `blocks.10` (`80.9%` / `99.8%`).
- *Reminder:* Even if `blocks.8` has a pure `gray` latent, keep using donor swapping (not pure deletion) for color-on-object confounders so the cube isn't erased along with its color; and remember propositional `amax` Popper fidelity is lower at `blocks.8` until Step 3 adds region binding.

### Step 2 — Add optional `unlabeled_loader` mode to `align.align_classifier`
- Motivation: When an **unlabeled** unconfounded/random image pool is available (e.g. random 3–10 object CLEVR scenes generated with the user's script without class labels, or unlabeled OOD deployment scans in medical/natural domains), pure semantic rule loss can run directly on real images with **zero pixel compositing**.
- Implementation plan (~25 lines in `align.py`):
  - Add optional `unlabeled_loader=None` argument to `align_classifier` (allowing `bank=None` when `unlabeled_loader` is provided, or combining both).
  - Run `unlabeled` batches through `aligned` with the same read-only `capture_hook` at `layer` → frozen SAE → `r_u = edit.evaluate(s_u, ref)` and `rem_u = edit.remove_prob(s_u, ref)`.
  - **Partial-recall negative guard:** Supervise positives where `r_u > 0.5` (and optionally `rem_u < 0.5` to focus on off-support examples), and only supervise negatives where a **high-recall required (`keep`) concept is OFF** (so partial-recall donors like `c80`/`c120` missing a viewing angle do not produce false negatives when `c36` is ON).
- Experiment: Benchmark Regime 1 (*100%-confounded `train` only + pixel-space counterfactuals*) vs. Regime 2 (*unlabeled random CLEVR pool + pure semantic rule loss*) on the untouched `test` split. *(Do NOT use CLEVR-Hans `val` — it is confounded — and do NOT use `test`.)*

### Step 3 — Region-level relational Phase 1 rules (Popper over `regions.py`)
- Connect `regions.extract_regions` (`regions.py`) directly to Popper in `rules.py` (or a new `relational.py` module):
  - Background predicates: `has_region(Img, R)`, per-region concept predicates `c_i(R)` (thresholded from per-region pooled SAE strengths), and domain-agnostic spatial predicates computed from region centroids/boxes: `left_of(R1, R2)`, `above(R1, R2)`, `close_to(R1, R2)` (and optionally `in_left_half(R)`, `in_right_half(R)` / counting predicates for CLEVR-Hans7).
  - Use compact per-image region counts (already `mean 5.31` regions) and keep Popper search fast with `relevant_names` filtering + bounded `max_vars` / `max_body`.
- Verify:
  1. Closes the `blocks.8` object-binding gap on CLEVR-Hans3 (`57%` propositional → target `>75–80%` region-bound).
  2. Extracts faithful relational rules on **CLEVR-Hans7** (e.g. *cyan object in front of two red objects*, *three spheres in the left half*).

### Step 4 — Broader generality validation
- Test **pure-deletion `RuleEdit`** (`clauses=[(c_keep,)]`, `remove=(c_bad,)`, no donors) on a spatial/artifact/background confounder (e.g. Waterbirds background or dermoscopic ruler/patch) to verify domain-agnostic alignment outside CLEVR.
- Test **CLEVR-Hans3 class 1** (with sphere-removal examples in Phase 1 so Popper recovers `small_sphere`) and **CLEVR-Hans7** relational confounders.

---

## 4. Repository Layout
- `main.py`, `utils.py`, `config.py`, `config.yaml`: CLI stages, model/SAE training & loading.
- `data.py`, `clevr.py`: dataset registry, splits, loaders.
- `concepts.py`: activation caching, `train_sae_e2e`, `encode`, `select_concepts`, Phase 2 discovery (`find_broader_concepts`, `find_concept_cluster`, `find_similar_concepts`, `find_patch_overlapping_concepts`).
- `rules.py`, `diagnose.py`, `removal.py`: Popper ILP tasks, `RuleSet`, diagnostic funnel, ROAD harmonic inpainting & removal examples.
- `regions.py`, `viz.py`: domain-agnostic Feature-SLIC + semantic RAG merge + attribution-filtered regions, visualizations.
- `align.py`: Phase 3 `RuleEdit`, `build_counterfactual_bank`, `preview_counterfactuals`, `semantic_rule_loss`, `freeze_upstream`, `align_classifier`.
- `notebooks/`:
  - `notebooks/rules.ipynb`: Phase 1 concept inspection, removal examples, Popper rules, diagnostic funnel.
  - `notebooks/regions.ipynb`: Unsupervised region discovery, faithfulness, binding ceiling.
  - `notebooks/align.ipynb`: Phase 2 concept discovery, counterfactual preview, Phase 3 alignment, closed-loop verification.
