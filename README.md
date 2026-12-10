# concept-ilp

The concepts of a trained image classifier: a sparse autoencoder (SAE) on its patch activations,
with every concept shown where it fires in the images. This is the foundation for explaining the
classifier symbolically; how concepts become rules is left open.

1. **Classifier**: the model to explain, any timm model as a toolbox `VisionModel`
   (`create_vision_model`; default: DINOv2 ViT-S/14 with 4 registers and a linear head, fine-tuned
   in bf16; `classifier.backbone_lr=0` trains only the head).
   Images are resized to the model's input size (518 px for DINOv2, a 37 x 37 patch grid).
   Training reports per epoch the loss, the training accuracy and the accuracy on the validation
   split (on CLEVR-Hans confounded like the training split), and at the end the test accuracy.
2. **Concepts**: an SAE from the toolbox (`create_sae`; default TopK, 1024 concepts, 8 on per
   patch) trained on the output of one layer of the classifier (`layer`, the *concept site*),
   arranged as one vector per patch (`VisionModel.spatial_tokens`: ViT tokens without the class and
   register tokens, or CNN feature-map cells). Each latent is a concept; concepts never see labels.
   The default site, the output of a ViT-S's second-to-last block, is what its last block reads,
   where the class token attends to the patches. For a CNN, use e.g. `layer=layer4`.
3. **Per sample**: the stage stores, for the training and test images, which concepts are on in
   each image and each patch's strongest concepts (`outputs.pt`, see `concepts.encode_dataset`).
4. **In the images**: `explain.ipynb` shows the classifier's mistakes, single images with their
   active concepts, the active concepts the gradient of the predicted class points to
   (`concepts.concept_gradients`, gradient x activation per concept), each concept on the images where it fires
   most strongly, where concepts live (spread, token norm, the class token's attention; the class and register
   tokens), which concepts the classifier uses (`concepts.concept_use`), the form of its rules (removing
   groups of co-located concepts, `concepts.colocated_groups` and `concepts.group_ablation`), and on CLEVR-Hans what
   the concepts fire on (object attributes from the scene files).

```bash
uv sync
uv run main.py all                                       # both stages, settings from config.yaml
uv run main.py all out=runs/hans3_k16 concepts.sae.k=16  # with changes
```

or one stage at a time (e.g. several SAEs on one classifier):

```bash
uv run main.py classifier out=runs/hans3
uv run main.py concepts runs/hans3 out=runs/hans3/k8
```

The default settings are in `config.yaml`, one section per stage (the schema and its
documentation are the dataclasses in `config.py`; the model and the SAE are the toolbox's own
`VisionModelConfig` and `SAEConfig`). Change them there, give another file with `--config` (all
stages, or one stage's section or settings), or override single settings as `key=value` pairs
(nested ones dotted, e.g. `classifier.model.name=resnet50` for `all`, `model.name=resnet50` for a
single stage; lists as `[a,b]`); `main.py <stage> -h` lists the settings in effect. `all` writes the
classifier to `out` and the concepts to `out/concepts`. Each stage writes to its own folder, with
its settings in `config.yaml`: `classifier.safetensors` (the timm model's weights); `sae.pt` and
`outputs.pt`.
`main.load_classifier` and `main.load_concepts` restore them. Code is documented with Google-style
docstrings.

**Memory.** The concept stage caches all training activations at the site (float16): 9,000
CLEVR-Hans3 images x 1,369 DINOv2 patches x 384 dimensions is about 9.5 GB.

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

Datasets are registered by name in `data.py` (`register_dataset`); dataset-specific code lives in
its own module (`clevr.py`), which registers its dataset and describes concepts by its annotations.

## Rules (Popper)

`rules.py` learns, per class, rules over the concepts the classifier uses that reproduce its predictions, with
[Popper](https://github.com/logic-and-learning-lab/Popper) (`rules.ipynb` runs it on a concept run). Popper is a
dependency of this project (installed by `uv sync`, pinned in `uv.lock`) and runs as a subprocess in the project's
environment. It needs SWI-Prolog 9.1.12 or newer on the system (`swipl --version`; Ubuntu:
`ppa:swi-prolog/stable`, macOS: `brew install swi-prolog`, or `conda install -c conda-forge swi-prolog`).

## Files

- `main.py`: the command line of the stages
- `utils.py`: the stages, and loading their results
- `concepts.py`: concept-site activations, per-image concept outputs, concept descriptions
- `data.py`: dataset registry, image splits, loaders (toolbox sources and `make_loader`)
- `config.py`: the stages' settings (schema and documentation)
- `config.yaml`: the default settings
- `clevr.py`: CLEVR-Hans, and what concepts fire on in its scenes
- `viz.py`: plots for data, predictions and concepts
- `explore.py`: one image at a time in a notebook: prediction, concepts, where they are, (mean) ablation
- `rules.py`: Popper tasks from concept presence and from interventions (a concept removed, the new prediction), rules per class, fidelity to the classifier, causal check of the rules
- `rules.ipynb`: rules for a concept run
- `units.ipynb`: which unit carries the classifier's evidence: removing latents, single objects (CLEVR boxes, as a check only), all objects, the background, or everything; whether a class is the default without evidence; whether the top latents or single objects are sufficient; how far an object reaches beyond its box
- `regions.py`: regions of an image from the SAE codes alone (foreground by how common a patch's code is, then connected patches with similar codes), and a check against annotated boxes
- `regions.ipynb`: regions for a concept run, checked against the CLEVR boxes and against the classifier (removing a region vs removing an object)
- `explain.ipynb`: a concept run, picture by picture
