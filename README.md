# concept-ilp

Explain a trained image classifier with first-order rules over its own concepts, and correct it
with feedback on the explanation. The classifier is the object being explained: nothing changes its
architecture, and every explanation is checked against it (fidelity and causal tests). Stages:

1. **Classifier**: the model to explain, any timm classifier (default: frozen DINOv2 ViT-S/14 at
   224 px with a linear head).
2. **Concepts**: a TopK sparse autoencoder (SAE, from the toolbox) trained on the classifier's patch activations; each
   latent is a concept, and concepts never see labels. The *concept site* is on the classifier's
   causal path: for ViTs the patch tokens entering the last block (the CLS token reads them there),
   for CNNs the cells of the last feature map (the head pools them).
3. **ILP**: per class, a Prolog program learned with [Popper](https://github.com/logic-and-learning-lab/Popper)
   over the concepts in the entities (grid blocks or objects) the classifier attends to,
   reproducing the classifier's predictions, e.g.
   `class_0(I) :- object(I, A), c751(A), object(I, B), c138(B), c430(B), neq(A, B).`
4. **Correction** (optional): fine-tune the classifier so that it no longer relies on concepts
   flagged in its explanation, e.g. a confounder; then explain it again.

```bash
uv sync --extra ilp      # Popper; needs SWI-Prolog >= 9.1.12 on the PATH (see below)
uv run main.py classifier dataset=clevr_hans data_root=/path/to/CLEVR-Hans3 out=runs/hans3
uv run main.py concepts runs/hans3 out=runs/hans3/k8
uv run main.py ilp runs/hans3/k8
uv run main.py correct runs/hans3/k8 oracle=true out=runs/hans3_fixed   # or flag=[430,138]
uv run main.py ilp runs/hans3_fixed/k8
```

Settings are `key=value` pairs (nested ones dotted, e.g. `optim.lr=3e-4`; lists as `[a,b]`), or a YAML
file with `--config`; `main.py <stage> -h` lists them with their defaults (they are defined in
`config.py`). Each stage writes to its own folder, with its settings in `config.yaml`:
`classifier.safetensors` (the timm model's weights); `sae.pt` and `outputs.pt` (compact concept
outputs for the training and test images); `ilp/` (the ilp stage's `out`) with `programs.pl`, `programs.json`, `entities.pt`,
`metrics.json` and the Popper task folders; the corrected `classifier.safetensors`, its concept run and
`correction.json`. `explain.ipynb` walks through a run picture by picture: the classifier's mistakes,
where it looks, what the program concepts fire on, the entities each clause binds, confounders
(CLEVR-Hans), causal tests, and the classifier before and after a correction. `uv run checks.py` checks the invariants the
explanations rest on (below). Code is documented with Google-style docstrings; `main.py -h` and
`main.py <stage> -h` list all options.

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
  so there is no augmentation. For CLEVR-Hans7, give the `ilp` stage
  `relations=[adjacent,above,left,left_half,right_half]`.
- `folder`: any `<root>/<train|test>/<class>/<image>` layout (`val` is used if there is no `test`).

`classes` (e.g. `classes=["class 0","class 1"]`) keeps only some classes of a dataset.

Datasets are registered by name in `data.py` (`register_dataset`); dataset-specific code lives in
its own module (`clevr.py`), which registers its dataset and provides
`evaluate_explanations`: how concepts are described and how explanations are checked against the
dataset's annotations.

## The ILP stage

`main.py ilp` learns a program per class.

**Concepts.** Per class, a few concepts are selected (`concepts_per_class`, default 5): by default
those the classifier relies on most (`selection=causal`), chosen greedily: each step adds the
concept whose removal inside the classifier, together with the concepts chosen so far, costs the
class the most probability on its training images. Choosing jointly also finds concepts that only
matter together (redundant evidence). `selection=frequency` takes the most class-specific ones
instead, as an ablation.

**Entities.** The rules quantify over entities, sets of cells of the concept site's grid
(`entities.py`). How cells are grouped is the domain of discourse; the predicates on the entities
still come from the classifier and its SAE. `entities` chooses the grouping:

- `grid` (default): blocks of `pool` x `pool` cells (default 2: a 16 x 16 ViT grid becomes 8 x 8
  blocks), predicate `region`. No notion of objects.
- `tokens`: segments of the classifier's own concept-site tokens (Felzenszwalb & Huttenlocher's
  graph segmentation on the cosine distances between neighboring tokens; `scale` sets the
  granularity, `min_size` the smallest segment), predicate `object`. Model-intrinsic: no labels, no
  external model, nothing about the task.
- `scene` (CLEVR-Hans): the objects of the scene files, predicate `object`. An oracle, as the upper
  bound for the other groupings.

A concept holds for an entity if it is on in any of its cells (or in more than a share `cover` of
them). On CLEVR-Hans, `clevr_entities_object_iou` (per object the best IoU with an entity) and
`clevr_entities_entity_purity` (per entity the share of its cells on one object) say how close a
grouping comes to the objects.

**Facts.** Each image becomes facts over its *attended* entities that hold a selected concept: the
fewest entities holding a share `attended` of the patch tokens' contribution to the CLS token in the
last block (attention weight times value, through the output projection; for CNNs all cells count
the same), ranked by contribution per cell. By default half for `grid` and all entities for `tokens`
and `scene` (a few objects, and a rule may need all of them). Relations between entities
(`relations`, default `[adjacent,above]`; also `left`, and the positions `left_half` /
`right_half`) are defined on cell sets: `adjacent`: some cells are 8-neighbors; `above` / `left` and
the halves: by the centroids (`above` also means "behind" in CLEVR scenes). For single cells they
are the cell relations.

```prolog
region(i12, i12_e40).  c507(i12_e40).  adjacent(i12_e40, i12_e41).  above(i12_e40, i12_e73).
```

**Examples.** Positives are the training images the classifier assigns to the class, negatives
those it assigns to the other classes, plus `views` (default 4) augmented views of each,
labeled by the classifier's prediction on that view (cached in `outputs_views<N>.pt`; skipped for
datasets without augmentation, such as CLEVR-Hans, and for `tokens` and `scene` entities). Each class's Popper task gets at most
`max_examples` (default 1000) of them, a random sample with at most half positives. Popper runs
in noisy mode with at most `max_rules` clauses per program, `jobs` (default 4) classes in
parallel, for at most `timeout` seconds (default 600).

**Runtime.** Popper's runtime grows about linearly with the number of background facts (1.5 to
2.5 s per 10,000 facts on synthetic CLEVR-like tasks), and relations between entities grow with the
square of the entities per image. The stage prints each task's facts. With all 9,000 CLEVR-Hans3
training images and dozens of attended 16 x 16 cells per image, a task has millions of facts;
1000 examples of 2 x 2-cell blocks should bring it to a few hundred thousand, and objects far fewer.

**Evaluation**, on the test images (a program decides an image
if one of its clauses holds; if several programs hold, the most precise on the training images
decides):

- `ilp_fidelity`: the programs agree with the classifier (images where no program holds count as
  wrong); `ilp_fidelity_fired`: agreement where a program holds; `ilp_coverage`: share of such
  images; `ilp_ambiguity`: programs that hold, where any does
- causal tests, on images where the programs agree with the classifier: the concepts of the deciding
  clause are removed from the concept-site activations (their SAE contributions subtracted where
  they are on) and the rest of the classifier is run. `ilp_necessity`: the decision changes;
  `ilp_prob_drop`: probability the classifier's class loses; `ilp_sufficiency`: keeping only these
  concepts preserves the decision; `_random`: the same with as many random active concepts;
  `ilp_sufficiency_all`: all concepts kept, SAE reconstruction error dropped
- `propositional_*`: the same for the propositional baseline, rules of conjunctions of the same
  concepts ("on in an attended entity") learned from the same examples, with as many rules per
  class as the programs may have clauses. It answers whether the first-order structure adds anything.
- `classifier_accuracy`, `class_accuracy_train` / `_test`: the classifier itself, as context
  (on CLEVR-Hans, a confounded class drops on the unconfounded test split)

**Dataset annotations** (evaluation only):

- CLEVR-Hans: concepts are named by the objects they fire on, from the test split's scene file
  (object boxes and attributes), e.g. `c430: large 0.95, gray 0.88, metal 0.61, cube 0.97; 93% on
  objects`. `clevr_rule_objects_found`: share of the true rules' objects for which the class's
  explanation has a concept firing mostly on such objects.
  `clevr_confounder_share_class_<k>_<value>` (e.g. `class_0_gray`): for explanation concepts firing on
  the confounded object type, the share of the confounder value in their activations, against
  `clevr_confounder_chance_class_<k>_<value>`, its share among all such test objects. Well above
  chance means the explanation exposes the classifier's shortcut.

Clause variables are existential and may bind the same entity unless the clause says `neq(A, B)`.
With object entities, rules can count ("three spheres": three `neq` objects, within `max_vars`);
with grid blocks they cannot, since an object spans several blocks.

## Correction

`main.py correct` fine-tunes the classifier so that it no longer relies on flagged concepts:
explanatory interactive learning, right answers for the right reasons. The feedback is a set of
concepts: given (`flag=[430,138]`, e.g. after reading `programs.pl`), or on CLEVR-Hans chosen by a
simulated user (`oracle=true`) who knows the true rules and flags the concepts of a confounded class's
explanation that encode the confounder (e.g. gray for class 0): a concept is flagged if it fires
mostly on objects and the confounder value's share among them is closer to 1 than to chance. The
oracle uses the *training* split's scene file, so no test image influences the correction.

The loss is the cross-entropy on the true labels plus `weight` times the KL divergence between the
classifier's prediction and its prediction with the flagged concepts removed from the concept-site
activations: zero when the classifier ignores them. Only the weights after the concept site are
trained (ViT: last block and head; CNN: head), so the architecture stays the same and so do the
concept-site activations: the SAE's concepts stay valid, and the corrected classifier is explained
with the same concepts. `correction.json` holds, before and after: test accuracy (overall and per
class) and the reliance on the flagged concepts on the test images where they are on
(`flagged_necessity`, `flagged_prob_drop`, against as many random concepts). Explain the corrected
classifier with `main.py ilp <out>/<concept run name>`; if the explanation reveals more, correct again.

## Checks

`checks.py` verifies, without data:

1. `finish(*split(x))` reproduces the classifier's output exactly (ViTs with and without register
   tokens, ResNet, ConvNeXt, Swin), so concepts are read and edited on the model's own computation
   (for ViTs, `split` returns what a toolbox hook on the last block's input sees);
2. the patch weights that define attended entities equal the patch tokens' contributions to the CLS
   token, computed from timm's own attention weights and values;
3. removing no concepts leaves the logits unchanged, and removing all leaves the SAE's bias plus its
   reconstruction error;
4. grid blocks partition the grid (also when it does not divide evenly), a scene's attended
   entities hold exactly the concepts on in their cells, on single cells the relations are the cell
   relations, and the token segmentation recovers synthetic objects;
5. the clause matcher used for evaluation agrees with SWI-Prolog on random facts (overlapping
   multi-cell entities, `region` and `object`) and clauses with all relations and positions.

## Files

- `model.py`: classifier (a toolbox `VisionModel`) with `split` / `finish` at the concept site, rule
  layer (baseline)
- `entities.py`: what the rules quantify over: groupings (grid, token segments), scenes, relations
- `evaluate.py`: concept outputs, the propositional baseline, causal tests
- `ilp.py`: concept selection, Popper tasks, the clause matcher
- `correct.py`: correction with feedback on the explanation
- `main.py`: the stages
- `data.py`: dataset registry, image splits, loaders (toolbox sources and `make_loader`)
- `config.py`: the stages' settings
- `clevr.py`: CLEVR-Hans, concepts described by objects, comparison with the class rules, oracle
  entities and how well a grouping matches the objects
- `viz.py`: plots for data, predictions, concepts and programs
- `checks.py`: the invariant checks

## Installing Popper

Popper is an optional dependency, needed for the `ilp` stage: `uv sync --extra ilp`. Its Prolog
bridge needs SWI-Prolog 9.1.12 or newer (e.g. `conda install -c conda-forge swi-prolog`, or the
`ppa:swi-prolog/stable` packages on Ubuntu) on the `PATH` when installing and running. Popper 4.x
sometimes fails an internal assertion in its noisy mode; the stage then retries that class with
fewer variables and literals, and leaves it without a program if that fails too.
