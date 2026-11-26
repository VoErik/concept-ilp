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
3. **Rules**: one rule per class, a conjunction of binary concept features, learned to reproduce
   the classifier's predictions and written in Prolog syntax, e.g.
   `laysan_albatross :- regions(c12, 4), has(_, c507).`

```bash
uv run main.py classifier --dataset cub200 --data-root /path/to/CUB_200_2011 --out runs/vit
uv run main.py concepts runs/vit --site patch --k 8 --out runs/vit/patch_k8
uv run main.py rules runs/vit/patch_k8
```

Each stage writes to its own folder: `classifier.pt`; `sae.pt` and `outputs.pt` (compact concept
outputs for the training and test images); `rules.pt`, `rules.pl` and `metrics.json`.
`sandbox.ipynb` shows all results and visualizations for a concept run. Code is documented with
Google-style docstrings; `main.py -h` and `main.py <stage> -h` list all options.

## Files

- `data.py`: CUB-200-2011 and CIFAR-100, CUB annotation loaders
- `model.py`: classifier with `split` / `finish` at the concept sites, TopK SAE, rule layer
- `evaluate.py`: concept outputs, feature variants, rule learning and all metrics
- `main.py`: the three stages
- `viz.py`: plots for data, predictions, concepts and explanations

## How the rules are chosen

The rules see binary features built from the concepts (`evaluate.summaries`): `present` (on
anywhere), `strong_50/25/10` (on above a per-concept threshold exceeded in at most that share of
training images) and, at the patch site, `extent` (on in at least 1 / 4 / 16 regions) and
`attended` (on in a region the classifier reads most: the fewest regions holding half of the ViT's
CLS-token attention in the last block; for CNNs all regions). The `rules` stage fits rules for every variant and sparsity on 80% of the training images and keeps the one with
the best fidelity on the other 20%. The sweep is printed and saved in `metrics.json`.

## Metrics

Agreement with the classifier (on the test set, with the extracted crisp rules):

- `fidelity`: rules agree with the classifier; `rule_acc`: with the true labels
- `fidelity_fired`: fidelity where the winning rule fully fires; `coverage`: share of such images
  (elsewhere the closest rule decides); `ambiguity`: classes whose rule fires, where any does
- `group_fidelity`: same class group (last word of the class name, e.g. "Warbler")
- `linear` (sweep): fidelity of a linear model on the same features, an upper bound for rules;
  `linear_strength` / `linear_attention_weighted`: the same on concept strengths (strongest region /
  summed over regions weighted by the classifier's attention)

Do the rules reflect what the classifier uses? On test images where the rule of the classifier's
class fires, the concept-site activations are edited and the rest of the classifier is run:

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
