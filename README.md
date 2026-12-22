# concept-ilp

Rules that explain a trained image classifier, learned over the concepts of sparse autoencoders
(SAEs) on its activations.

1. **Classifier**: any timm model as a toolbox `VisionModel` (default: DINOv2 ViT-S/14 with 4
   registers, fine-tuned; `classifier.backbone_lr=0` trains only the head).
2. **SAEs**: trained on the classifier's patch activations at `layers` (default `blocks.8`), one SAE
   per layer or, with `shared=true`, one SAE on the vectors of all of them (same width). The SAE is
   the toolbox's (`SAEConfig`; default TopK, 1024 concepts, 8 per patch, `aux_k=32`,
   `matryoshka=[64,256]`; BatchTopK / ReLU are also available via `sae.activation`). After the fast
   cached-activation warm-start (`steps`), `concepts.train_sae_e2e` (`e2e_epochs > 0`) fine-tunes
   each SAE end-to-end by hard-replacing the layer's patch tokens in the frozen classifier and
   matching its own logits (KL + centered-logit MSE, no ground-truth labels) alongside FVU.
3. **Concepts per image** (`concepts.encode`): per layer, each concept's strength (largest activation
   over the patches) and attribution to the predicted class (gradient x activation for its logit minus
   the mean logit, summed over the patches).
4. **Relevant concepts** (`concepts.relevance`, `concepts.select_concepts`): per class, the concepts
   with the largest mean attribution over the images predicted as the class, deduplicated by
   activation correlation so correlated twins do not crowd out distinct concepts.
5. **Rules** (`rules.presence`, `rules.learn_rules`, `rules.RuleSet`): concepts are binarized
   against their 99th-percentile training strength; Popper learns, per class, a compact balanced
   task over positive concepts reproducing the classifier's predictions (with optional negated
   predicates), and `RuleSet` resolves multi-class predictions as a precision-ordered decision list.
6. **Removal examples** (`removal.removal_examples`, `removal.group_removal_examples`): on the
   training images, concepts that always occur together cannot be told apart. For an image and a
   concept present in it, the patches where the concept is on (widened by a ring) are inpainted with
   ROAD's noisy linear imputation (Rong et al., 2022; downsampled harmonic solve by default for
   speed); the edited image, read again by the classifier and the SAEs without gradients, is one more
   example with the classifier's new prediction. The same holes at random places are the control.
   Inpainting cannot separate concepts of the same object (e.g. *gray* and *cube*), so
   `removal.group_removal_examples` also removes concepts at their layers (their decoder
   contribution, the rest of the activation kept) and reads the image again at every layer. A single
   concept is rebuilt by the later layers or replaced by the others, so groups are removed: for an
   image predicted as class k, all of k's relevant concepts, all of them but one, and each other
   class's relevant concepts that are not k's.

Steps 1 and 2 are the stages of `main.py`; `notebooks/rules.ipynb` runs steps 3 to 6 and shows the relevant
concepts and those in the rules where they are on in the images (`viz.py`).

```bash
uv sync
uv run main.py all                                            # both stages, settings from config.yaml
uv run main.py classifier out=runs/hans3
uv run main.py concepts runs/hans3 out=runs/hans3/concepts_e2e 'layers=[blocks.8]'
# Or e2e fine-tune an existing SAE checkpoint directly (skipping cached warm-start):
uv run main.py concepts runs/hans3 out=runs/hans3/concepts_e2e 'layers=[blocks.8]' steps=0 sae.checkpoint_path=runs/hans3/concepts/sae_blocks.8.pt
```

Settings are in `config.yaml`, one section per stage (documented by the dataclasses in `config.py`);
override them as `key=value` (nested ones dotted, lists as `[a,b]`, `main.py <stage> -h` lists them)
or give another file with `--config`. `all` writes the classifier to `out` and the SAEs to
`out/concepts`. The classifier stage writes `classifier.safetensors`, the concepts stage
`sae_<layer>.pt` per layer (or `sae.pt` with `shared`), each with its settings in `config.yaml`.

## Datasets

- `clevr_hans`: [CLEVR-Hans3 / CLEVR-Hans7](https://github.com/ml-research/CLEVR-Hans) as unpacked
  from the official archives (`data_root` is the `CLEVR-Hans3` / `CLEVR-Hans7` folder; both are
  on TUdatalib, ~3 GB / ~5.5 GB, links in the CLEVR-Hans repository). Classes are defined by rules
  over objects, and in the training split some classes are confounded:

  | class | true rule | training confounder |
  |---|---|---|
  | 0 | a large cube and a large cylinder | the large cube is gray |
  | 1 | a small metal cube and a small sphere | the small sphere is metal |
  | 2 (Hans3), 6 (Hans7) | a large blue sphere and a small yellow sphere | none |
  | 2 (Hans7) | a cyan object in front of two red objects | the cyan object is a small cube |
  | 3 (Hans7) | at least five small objects, among them a brown, a green and a purple one | none |
  | 4 (Hans7) | three spheres in the left half | none |
  | 5 (Hans7) | three metal cylinders in the right half | none |

  So a classifier may learn a confounder, and the explanation should show it. Scenes are scaled to
  a square without cropping or flipping (which could remove rule objects or break left/right rules),
  so there is no augmentation.
- `folder`: any `<root>/<train|val|test>/<class>/<image>` layout (without `test`, `val` is the test
  split).

`classes` (e.g. `classes=["class 0","class 1"]`) keeps only some classes of a dataset.

Datasets are registered by name in `data.py` (`register_dataset`); `clevr.py` registers CLEVR-Hans.

## Rules (Popper)

[Popper](https://github.com/logic-and-learning-lab/Popper) is a dependency of this project (installed
by `uv sync`, pinned in `uv.lock`) and runs as a subprocess in the project's environment. It needs
SWI-Prolog 9.1.12 or newer on the system (`swipl --version`; Ubuntu: `ppa:swi-prolog/stable`, macOS:
`brew install swi-prolog`, or `conda install -c conda-forge swi-prolog`).

## Files

- `main.py`: the command line of the stages
- `utils.py`: the stages, and loading the classifier and the SAEs
- `config.py`, `config.yaml`: the stages' settings
- `data.py`: dataset registry, splits, loaders
- `clevr.py`: CLEVR-Hans
- `concepts.py`: activations for SAE training, concepts per image, relevance per class
- `rules.py`: Popper tasks, rules per class, fidelity to the classifier
- `viz.py`: concept and region visualizations (`show_concept`, `show_image`, `show_regions`)
- `removal.py`: ROAD imputation, concept masks, removal examples (inpainted patches, single concepts)
- `regions.py`: domain-agnostic Feature-SLIC + semantic RAG merge + attribution-filtered region discovery, per-region concept pooling, faithfulness and binding ceiling
- `align.py`: Phase 3 semantic-rule alignment (DNF `RuleEdit`, unsupervised pixel-space region counterfactuals via `regions.py` + `removal.py`, confidence-weighted semantic rule loss, frozen-upstream downstream training, visual counterfactual preview)
- `diagnose.py`: Phase 1 diagnostic funnel (hard SAE replacement, token role, probe ceilings, MI thresholds, multi-class rule evaluation)
- `notebooks/rules.ipynb`: steps 3 to 6 and diagnostics for a concept run
- `notebooks/regions.ipynb`: unsupervised region discovery, visual check, faithfulness and binding ceiling
- `notebooks/align.ipynb`: Phase 2 concept inspection, counterfactual preview, Phase 3 semantic-rule alignment, and closed-loop Phase 1 re-verification
- `HANDOFF.md`: current verified benchmarks, lessons learned, and prioritized next steps
