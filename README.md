# concept-ilp

Explain a trained image classifier with unsupervised concepts and rules, in three stages:

1. **Classifier**: the fixed model to explain, any timm backbone with a linear head (default: frozen
   DINOv2 ViT-S/14 at 224 px).
2. **Concepts**: a TopK sparse autoencoder (SAE) trained on the classifier's activations at a
   *concept site*; each latent is a concept. Concepts never see labels.
   - `patch` (default): one vector per image region, on the classifier's causal path. For ViTs the
     patch tokens entering the last block (the CLS token reads them there), for CNNs the cells of
     the last feature map (the head pools them).
   - `image`: the head's input, one vector per image.
3. **Rules**: one or more rules per class (several rules of a class are alternatives, i.e. several
   Prolog clauses), each a conjunction of binary concept features, learned to reproduce the
   classifier's predictions, e.g. `laysan_albatross :- regions(c12, 4), has(_, c507).`

```bash
uv run main.py classifier --dataset cub200 --data-root /path/to/CUB_200_2011 --out runs/vit
uv run main.py concepts runs/vit --site patch --k 8 --out runs/vit/patch_k8
uv run main.py rules runs/vit/patch_k8
uv run main.py ilp runs/vit/patch_k8 --group Gull       # optional, see below
```

## Datasets

- `cub200`: CUB-200-2011. `--subset` restricts it to groups (last word of the class names, e.g.
  `Gull Tern`), single classes (`"Blue Jay"`) or `distinct`, a preset of 13 very different species
  (albatross, cardinal, blue jay, pelican, puffin, ...) for showing the method on an easy problem.
- `clevr_hans`: [CLEVR-Hans3 / CLEVR-Hans7](https://github.com/ml-research/CLEVR-Hans) as unpacked
  from the official archives (`--data-root` is the `CLEVR-Hans3` folder). Classes are defined by
  logical rules over objects (CLEVR-Hans3, class 0: a large cube and a large cylinder; 1: a small
  sphere and a small metal cube; 2: a large blue sphere and a small yellow sphere), and the
  training split is confounded (class 0's large cube is always gray, class 1's small sphere always
  metal), the test split is not. So a classifier may learn the confounder, and the explanation
  should show it. Scenes are scaled to a square without cropping or flipping (which could remove
  rule objects or break left/right rules), so there is no augmentation: use `--views 0`.
  Both versions are on TUdatalib (CLEVR-Hans3 ~3 GB, CLEVR-Hans7 ~5.5 GB; links in the CLEVR-Hans
  repository). CLEVR-Hans7 adds four classes (a cyan object in front of two red objects,
  confounded: the cyan object is a small cube in training; five small objects including a brown,
  a green and a purple one; three spheres in the left half; three metal cylinders in the right
  half). Give its `ilp` stage `--relations adjacent above left left_half right_half`.
- `folder`: any `<root>/<train|test>/<class>/<image>` layout (`val` is used if there is no `test`).
- `cifar100`.

Datasets are registered by name in `data.py` (`register_dataset`); dataset-specific code lives in its
own module (`cub.py`, `clevr.py`), which registers its dataset and provides `evaluate_explanations`:
how concepts are described and how explanations are checked against the dataset's annotations.

On CLEVR-Hans (patch site), the `rules` and `ilp` stages name concepts by the objects they fire on,
using the test split's scene file (object boxes and attributes, see `clevr.py`), e.g.
`c430: large 0.95, gray 0.88, metal 0.61, cube 0.97; 93% on objects`. For CLEVR-Hans3 and
CLEVR-Hans7 (all classes) they compare the explanations with the true class rules and confounders
(`clevr.RULES`, `clevr.CONFOUNDERS`, from the generator's class files):

- `clevr_rule_objects_found`: share of the class rules' objects (e.g. class 0's large cube and
  large cylinder) for which the class's explanation has a concept firing mostly on such objects
- `clevr_confounder_share_class_<k>_<value>` (`class_0_gray`, `class_1_metal`; CLEVR-Hans7 also
  `class_2_cube`, `class_2_small`): for explanation concepts firing on the confounded object type
  (large cubes; small spheres; cyan objects), the share of the confounder value in their
  activations, against `clevr_confounder_chance_class_<k>_<value>`, its share among all such test
  objects. Well above chance means the explanation exposes the classifier's shortcut.
- `class_accuracy_train` / `class_accuracy_test` (all small datasets): the classifier per class; on
  CLEVR-Hans the confounded classes drop on the unconfounded test split.

```bash
uv run main.py classifier --dataset clevr_hans --data-root /path/to/CLEVR-Hans3 --out runs/hans3
uv run main.py classifier --dataset cub200 --subset distinct --out runs/cub_distinct
```

Each stage writes to its own folder: `classifier.pt`; `sae.pt` and `outputs.pt` (compact concept
outputs for the training and test images); `rules.pt`, `rules.pl` and `metrics.json`;
`ilp_<group>/` with `programs.pl`, `programs.json` and `metrics.json`.
`sandbox.ipynb` shows all results and visualizations for a concept run; `clevr.ipynb` walks through a
CLEVR-Hans3 run picture by picture (the shortcut, what the program concepts fire on, the regions each
clause binds, confounders and causal tests). Code is documented with
Google-style docstrings; `main.py -h` and `main.py <stage> -h` list all options.

## Files

- `data.py`: dataset registry, image folders and CIFAR-100, loaders and transforms
- `cub.py`: CUB-200-2011, class subsets, annotations, part-based evaluation, attribute baseline
- `model.py`: classifier with `split` / `finish` at the concept sites, TopK SAE, rule layer
- `evaluate.py`: concept outputs, feature variants, rule learning and all metrics
- `main.py`: the stages
- `ilp.py`: Popper tasks, facts over regions and evaluation of the learned programs
- `clevr.py`: CLEVR-Hans, concept descriptions by objects and comparison with the class rules
- `viz.py`: plots for data, predictions, concepts and explanations

## How the rules are chosen

The rules see binary features built from the concepts (`evaluate.summaries`):

- `present`: on anywhere; `strong_50/25/10`: on above a per-concept threshold exceeded in at most
  that share of training images
- patch site: `extent` (on in at least 1 / 4 / 16 regions); `attended` (on in a region the
  classifier reads most: the fewest regions holding half of the ViT's CLS-token attention in the
  last block; for CNNs all regions); `attn_strong_25/10` (attention-weighted strength above a
  per-concept threshold)

The `rules` stage fits rules for each variant, number of rules per class (`--rules-per-class`,
default 1 2 3) and sparsity on 80% of the training images, each in
its eval view plus `--views` augmented views (default 4; targets are the classifier's predictions
on each view; the views are cached in `outputs_views<N>.pt`). With several rules per class, a rule
is kept only if it fully fires on at least `--min-support` (3) fitting images of its class and at
least `--min-precision` (0.5) of its firings are its class; each class keeps its best rule. Several
rules per class learn more slowly, so they may need more `--steps`. It chooses on the other 20%: the
best held-out fidelity among settings whose rules fully fire on at least `--min-coverage` (default
0.25) of the held-out images. The sweep is printed and saved in `metrics.json`; `train_fid` is
measured on the fitting data including the augmented views, `val_fid` / `val_cov` on the held-out
images.

## Metrics

Agreement with the classifier (on the test set, with the extracted crisp rules):

- `fidelity`: rules agree with the classifier; `rule_acc`: with the true labels
- `fidelity_fired`: fidelity where the winning rule fully fires; `coverage`: share of such images
  (elsewhere the closest rule decides); `ambiguity`: classes whose rule fires, where any does;
  `n_rules`: non-empty rules
- `group_fidelity`: same class group (last word of the class name, e.g. "Warbler")
- `linear` (sweep): fidelity of a linear model on the same features, an upper bound for rules;
  `linear_strength` / `linear_attention_weighted`: the same on concept strengths (strongest region /
  summed over regions weighted by the classifier's attention)

Do the rules reflect what the classifier uses? On test images where a rule of the classifier's
class fires and decides, the concept-site activations are edited (the concepts of that rule) and
the rest of the classifier is run:

- `necessity`: removing the rule's concepts changes the decision; `prob_drop`: how much probability
  the classifier's class loses (graded, informative when evidence is spread over many concepts)
- `sufficiency`: keeping only the rule's concepts preserves it
- `_random`: the same with as many random active concepts; `sufficiency_all`: all concepts kept,
  SAE reconstruction error dropped
- image site: `rule_concepts_supporting` (rule concepts that raise their class's logit, exactly
  computed through the linear head; `_chance` for random classes) and `rule_concepts_rank`

CUB, patch site (part keypoints and bird boxes, evaluation only):

- `concepts_on_bird`, `rule_concepts_on_bird`: share of activations inside the bird box (all /
  rule concepts); `on_bird_chance`: share of regions inside boxes
- `concepts_localized`, `rule_concepts_localized`: share of concepts localized at a part (hit rate
  at the part >= 0.5 and twice the chance level from randomly paired images)
- `attr_*`: the same rule learner on CUB's human attribute labels (filtered as in Koh et al., 2020)

Concept descriptions in `rules.pl` say where a concept fires (patch site, CUB) and which classes it
fires on most. They deliberately avoid attribute names: matching concepts to attributes by
co-occurrence named sea backgrounds after seabird bills.

## Stage 4: first-order rules with Popper

`main.py ilp` learns, for one group of similar classes (e.g. the gulls, `--group Gull`) or for all
classes of a small dataset (`--group all`, e.g. CLEVR-Hans or a CUB subset), a Prolog program per
class with [Popper](https://github.com/logic-and-learning-lab/Popper). Per class, a few concepts
are selected (`--concepts-per-class`, default 5): by default those the classifier relies on most
(`--selection causal`), chosen greedily: each step adds the concept whose removal inside the
classifier, together with the concepts chosen so far, costs the class the most probability on its
images. Choosing jointly also finds concepts that only matter together (redundant evidence).
Alternatively the most class-specific ones (`--selection frequency`). `group_classifier_accuracy`
reports how well the classifier itself does on the group, as context. Each image becomes facts over its attended regions that hold a
selected concept, plus relations between regions (`--relations`, default `adjacent above`; also
`left`, and the positions `left_half` / `right_half`):

```prolog
region(i12, r12_40).  c507(r12_40).  adjacent(r12_40, r12_41).  above(r12_40, r12_73).
```

Positives are the training images the classifier assigns to the class, negatives those it assigns
to the group's other classes, each with `--views` (default 4) augmented views labeled by the
classifier's prediction on that view (cached, shared with the `rules` stage). Learned programs look like
`western_gull(I) :- region(I, A), c507(A), region(I, B), c12(B), above(A, B).` They are evaluated
on the test images the classifier assigns to the group (`ilp_fidelity` counts images where no
program fires as wrong; `ilp_fidelity_fired`, `ilp_coverage`, causal tests as above) and compared
with the propositional rule layer on the same concepts and examples (`propositional_*`, including
its causal tests). `--relations` without
values drops the relations, to measure what they add. Variables are existential and may bind the
same region; counting objects ("three spheres") is out of reach, since regions are patches, not
objects. Output: `ilp_<group>/programs.pl`, `programs.json`, `metrics.json` and the Popper task
folders.

Popper 4.x sometimes fails an internal assertion in its noisy mode; the stage then retries that
class with fewer variables and literals, and leaves it without a program if that fails too.

Popper is an optional dependency: `uv sync --extra ilp`. Its Prolog bridge needs SWI-Prolog
9.1.12 or newer (e.g. `conda install -c conda-forge swi-prolog`, or the `ppa:swi-prolog/stable`
packages on Ubuntu) on the `PATH` when installing and running.
