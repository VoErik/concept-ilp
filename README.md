# concept-ilp

Image classifier + sparse autoencoder (SAE) concepts + rule learning, trained in one loop:

```
image --classifier--> features --head--> logits                  loss: labels
                      features.detach() --TopK SAE--> latents      loss: reconstruction
                      latents > 0 (binary concepts) --rules--> rule logits
                                                                   loss: match classifier predictions
```

The SAE never sees labels and the rule learner explains the classifier, not the data.
Rules are a DNF per class, learned with a differentiable layer and evaluated as discrete rules.

The SAE runs at one of two levels (`--concepts`):

- `patch` (default): on every region of the image (ViT patch tokens, or the cells of a CNN's last
  feature map), with shared weights. Concepts are tied to locations; a rule literal means "the
  concept is on in some region": `laysan_albatross :- has(_, c12), has(_, c507).`
- `image`: on the pooled feature vector the classifier's head uses: `laysan_albatross :- c12, c507.`

Patch level works with ViTs and CNNs. ViT regions are more local (16x16 patches at 224 px for
ViT-S/14); a CNN's last feature map is coarse (7x7 for ResNet-50) and each cell sees most of the
image.

## Files

- `data.py`: CUB-200-2011 and CIFAR-100 loaders
- `model.py`: classifier (any timm model, ViT or CNN), TopK SAE, rule layer
- `main.py`: training and rule export
- `evaluate.py`: metrics, and the comparison with CUB's human attributes
- `sweep_rules.py`: refit only the rules of a trained run for a grid of rule settings
- `viz.py`: plots for batches, predictions, concepts (with region heatmaps) and explanations
- `sandbox.ipynb`: a documented inference run of a trained model with all visualizations

Code is documented with Google-style docstrings.

## Usage

```bash
uv run main.py --dataset cub200 --data-root /path/to/CUB_200_2011 --out runs/cub
```

This trains for 30 epochs with a frozen DINOv2 ViT-S/14 at 224 px and patch-level concepts,
then writes `model.pt`, `metrics.json` and `rules.pl` (plus `attribute_rules.pl` on CUB) to
`--out`. Useful options:

- `--backbone resnet50`: any timm model name
- `--img-size 518`
- `--lr-backbone 1e-5`: fine-tune the backbone (default `0` = frozen)
- `--concepts image`: image-level concepts instead of patch-level ones
- `--pool mean`: the classifier head uses the mean of the region features instead of the
  backbone's own pooling, so its decision is a sum of per-region contributions, the same regions
  the patch concepts describe. This only matters for ViTs (default: the CLS token); CNNs already
  average their feature-map cells.
- `--n-concepts 1024 --k 8`: SAE size and active concepts per input vector (default k: 8 per
  region at patch level, 32 per image at image level)
- `--rules-per-class 1`, `--rule-sparsity 0.3` (penalty on rule length), `--negation`
- `--epochs 0 --ckpt runs/cub/model.pt`: evaluate only

To inspect a run, set `RUN` in `sandbox.ipynb` to its `model.pt`.

To try rule settings without retraining (rules depend only on the per-image concepts and the
classifier's predictions):

```bash
uv run sweep_rules.py runs/cub/model.pt
```

It refits one rule per class at several sparsities for different per-image concept summaries:
`present` (on anywhere, as in training), `strong 50% / 25% / 10%` (on only where stronger than a
per-concept threshold exceeded in at most that share of training images, which makes generic
concepts selective) and, at patch level, `extent` ("on in at least 1 / 4 / 16 regions"). For each
it reports the number of features on per image, `shared` (share of species whose stable features
are also common in another species), the linear ceiling, the training-set fidelity (low means the
rule learner underfits) and the test metrics. On CUB it also fits the human-attribute baseline.

## Metrics

All rule metrics use the extracted discrete rules.

- `acc`: classifier accuracy
- `rule_acc`: rule accuracy
- `fidelity`: rules agree with the classifier
- `fidelity_fired`: fidelity on the images where the winning rule fully fires
- `group_fidelity`: rules and classifier pick classes from the same group (last word of the class
  name, e.g. "Warbler"); disagreements within a group are between similar species
- `coverage`: the winning rule is fully satisfied, not just the closest
- `ambiguity`: number of classes whose rule fully fires, on images where any does (ideal 1)
- `mean_rule_len`, `sae_fvu` (fraction of the SAE input's variance it fails to reconstruct;
  per region at patch level), `dead_concepts`
- `linear_fidelity_z`, `linear_fidelity_concepts`: fidelity of a linear model on the SAE
  activations and on the binary concepts. These are upper bounds for the rules; comparing them
  with `fidelity` shows whether the SAE, the binarization or the rule form loses most.

On CUB with patch-level concepts, the part keypoints (15 per image) and bird bounding boxes
show where concepts fire. They are used for evaluation only.

- `concepts_on_bird`, `rule_concepts_on_bird`: mean share of a concept's activations inside the
  bird box (all alive / rule concepts); `on_bird_chance` is the share of all regions in boxes
- `concepts_localized`, `rule_concepts_localized`: share of concepts localized at a part. For a
  concept and a part, the hit rate is the share of images (concept on somewhere, part visible)
  where the concept is on within one grid cell of the part's keypoint. A concept is localized if
  its best part's hit rate is at least 0.5 and twice the chance level (the same hit rate measured
  with the part locations of randomly paired other images).

On CUB, the 312 human attribute annotations are used for evaluation only. They are denoised to
class level as in Koh et al. (2020): an attribute belongs to a class if most of its training
images have it, keeping attributes that belong to at least 10 classes (93 here; the paper's
slightly different filtering gives 112).

- `concepts_matched`, `rule_concepts_matched`: share of SAE concepts (all / used in rules) whose
  best-matching attribute has balanced accuracy >= 0.75
- `attributes_covered`: share of attributes matched by some concept
- `rule_groundedness`: share of well-matched rule concepts whose attribute is typical of the
  rule's class (`rule_groundedness_chance` is the level expected by chance)
- `localized_rule_concepts_matched` (patch level): share of localized rule concepts that match
  an attribute of their own part (a beak concept against bill attributes)
- `attr_*`: baseline where the same rule learner uses the per-image human attributes instead
  of SAE concepts

`rules.pl` describes each concept: at patch level its part, share on the bird and best-matching
attribute; at image level its best-matching attribute.

Class-level labels can't tell a concept that sees an attribute from one that detects species
which have it.
