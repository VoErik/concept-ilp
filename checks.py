"""Checks of the invariants the explanations rest on; no data needed.

1. ``finish(*split(x))`` reproduces ``forward(x)`` exactly (ViTs with and without register
   tokens, CNNs, Swin), so concepts are read and edited on the model's own computation; for ViTs,
   ``split`` returns the patch tokens a hook on the last block's input sees.
2. `Classifier.region_weights` equals each patch's contribution to the CLS token's attention
   output, computed from timm's own attention weights and values.
3. Removing no concepts leaves the logits unchanged; removing all of them leaves the SAE's bias
   and reconstruction error.
4. Entities (`entities`): grid blocks partition the grid (also when it does not divide evenly);
   a scene's attended entities hold exactly the concepts on in their cells; on single cells the
   relations are the cell relations; the token segmentation recovers synthetic objects.
5. The clause matcher (`ilp.clause_assignment`) agrees with SWI-Prolog on random tasks (with
   overlapping multi-cell entities) and clauses with all relations and positions (skipped if ``swipl`` is not installed).

Usage::

    uv run checks.py
"""

import itertools
import random
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch
from toolbox.torch.internals import capture, run_and_capture
from toolbox.torch.sae import SAEConfig, SparseAutoencoder

import ilp
from entities import BINARY, UNARY, Scene, build_scenes, felzenszwalb, grid_entities
from evaluate import patch_map, remove_concepts
from model import Classifier

MODELS = [("vit_small_patch14_dinov2.lvd142m", 112), ("vit_small_patch14_reg4_dinov2.lvd142m", 112),
          ("resnet18", 112), ("convnext_atto", 112), ("swin_tiny_patch4_window7_224", 224)]


@torch.no_grad()
def check_model(name, size):
    """Checks 1-3 for one timm architecture with random weights."""
    torch.manual_seed(0)
    clf = Classifier(name, 5, size, pretrained=False).eval()
    x = torch.randn(2, 3, size, size)
    acts, ctx = clf.split(x)
    assert torch.equal(clf(x), clf.finish(acts, ctx)), f"{name}: finish(split(x)) != forward(x)"
    if clf.is_vit:
        last = f"blocks.{len(clf.model.blocks) - 1}"
        _, seen = run_and_capture(clf.model, x, last, mode="input")
        assert torch.equal(acts, seen[last][:, clf.model.num_prefix_tokens:]), f"{name}: concept site"
        attn = clf.model.blocks[-1].attn
        fused, attn.fused_attn = attn.fused_attn, False  # timm's explicit softmax path, to read it
        with capture(clf.model, [f"{last}.attn.attn_drop", f"{last}.attn.qkv"], mode="input") as inputs, \
                capture(clf.model, f"{last}.attn.qkv") as outputs:
            clf(x)
        attn.fused_attn = fused
        probs, qkv = inputs[f"{last}.attn.attn_drop"], outputs[f"{last}.attn.qkv"]  # [B, H, N, N], [B, N, 3C]
        b, n, c, p = *inputs[f"{last}.attn.qkv"].shape, clf.model.num_prefix_tokens
        v = qkv.reshape(b, n, 3, attn.num_heads, c // attn.num_heads)[:, :, 2]  # [B, N, H, C/H]
        contrib = probs[:, :, 0, p:].transpose(1, 2)[..., None] * v[:, p:]  # [B, R, H, C/H]
        expected = attn.proj(contrib.reshape(b, n - p, c)).norm(dim=-1)
        assert torch.allclose(clf.region_weights(acts, ctx), expected, atol=1e-5), f"{name}: region weights"
    sae = SparseAutoencoder(SAEConfig(d_in=clf.num_features, n_latents=32, k=4)).eval()
    before, after = remove_concepts(clf, sae, x, torch.zeros(2, 32, dtype=torch.bool))
    assert torch.allclose(before, after), f"{name}: removing no concepts changed the logits"
    _, after_all = remove_concepts(clf, sae, x, torch.ones(2, 32, dtype=torch.bool))
    recon, _ = sae(acts)
    assert torch.allclose(after_all, clf.finish(acts - recon + sae.b_dec, ctx), atol=1e-4), f"{name}: removing all"
    print(f"ok  {name}")


def check_entities(n=4, rows=5, cols=7, k=2, m=10, pool=2):
    """Check 4: grid entities, scenes and the token segmentation."""
    torch.manual_seed(0)
    # grid blocks partition the grid, also when it does not divide evenly
    blocks = grid_entities((rows, cols), pool)
    assert sorted(c for b in blocks for c in b) == list(range(rows * cols)), "grid blocks do not partition the grid"
    assert len(blocks) == -(-rows // pool) * -(-cols // pool)

    # a scene's entities hold the concepts on in their cells (any cell, or more than `cover` of them),
    # and the attended entities are the fewest holding half the attention (ranked by attention per cell)
    idx = torch.stack([torch.randperm(m)[:k] for _ in range(n * rows * cols)]).view(n, rows * cols, k).int()
    val = (torch.rand(n, rows * cols, k) * (torch.rand(n, rows * cols, k) > 0.3)).half()
    out = dict(patch_idx=idx, patch_val=val, attention=torch.rand(n, rows * cols).half(), grid=(rows, cols))
    single = grid_entities((rows, cols), 1)
    for cover in (0.0, 0.5):
        scenes = build_scenes(out, [blocks] * n, cover=cover)
        for i, scene in scenes.items():
            att = out["attention"][i].float()
            total = torch.stack([att[list(b)].sum() for b in blocks])
            density = total / torch.tensor([len(b) for b in blocks])
            ranked = density.argsort(descending=True)
            needed = int(((total[ranked].cumsum(0) - total[ranked]) < 0.5 * total.sum()).sum())
            attended = {int(e) for e in (density >= density[ranked[needed - 1]]).nonzero().flatten()}
            for e, b in enumerate(blocks):
                on = {c for c in range(m) if (patch_map(out, c)[i, list(b)] > 0).sum() > cover * len(b)}
                if e in attended and on:
                    assert scene.concepts[e] == on and scene.cells[e] == b, "scene concepts"
                else:
                    assert e not in scene.concepts, "unattended or empty entity in the scene"
    # single cells: the relations are the cell relations
    scene = build_scenes(out | dict(attention=torch.ones(n, rows * cols).half()), [single] * n)[0]
    for (a, ca), (b, cb) in itertools.permutations(scene.cells.items(), 2):
        (y1, x1), (y2, x2) = divmod(ca[0], cols), divmod(cb[0], cols)
        assert scene.relation("adjacent", a, b) == (max(abs(y1 - y2), abs(x1 - x2)) == 1)
        assert scene.relation("above", a, b) == (y1 < y2) and scene.relation("left", a, b) == (x1 < x2)

    # the segmentation recovers objects from token features: rectangles of distinct features on a
    # noisy background, as on a uniform CLEVR floor
    g = torch.Generator().manual_seed(0)
    rows, cols, d = 16, 16, 32
    labels = torch.zeros(rows, cols, dtype=torch.long)
    labels[2:5, 3:7], labels[9:13, 1:4], labels[6:9, 10:15], labels[12:15, 11:13] = 1, 2, 3, 1  # two of a kind
    protos = torch.randn(4, d, generator=g)
    features = protos[labels.flatten()] + 0.15 * torch.randn(rows * cols, d, generator=g)
    segments = felzenszwalb(features, (rows, cols), scale=1.0, min_size=2)
    truth = {}
    for c, lab in enumerate(labels.flatten().tolist()):
        if lab:
            truth.setdefault((lab, c // cols > 11 and c % cols > 10), set()).add(c)
    found = [set(s) for s in segments]
    assert all(t in found for t in truth.values()), "segmentation missed an object"
    print(f"ok  entities (grid blocks, scenes, relations; segmentation found {len(truth)} objects "
          f"in {len(segments)} segments)")


def check_matcher(n_images=60, n_clauses=40, rows=4, cols=5, seed=0, kind="region"):
    """Check 5: random facts as in `ilp.write_task`, random clauses, our matcher vs. Prolog."""
    swipl = shutil.which("swipl")
    if swipl is None:
        print("skipped clause matcher check: swipl not found")
        return
    rng = random.Random(seed)
    concepts = [0, 1, 2]

    def random_scene():
        """1-6 entities of 1-4 random cells each (they may overlap)."""
        cells = {e: tuple(rng.sample(range(rows * cols), rng.randint(1, 4))) for e in range(rng.randint(1, 6))}
        return Scene(cells, {e: {c for c in concepts if rng.random() < 0.3} for e in cells}, (rows, cols))

    scenes = {f"i{i}": random_scene() for i in range(n_images)}
    relations = list(BINARY + UNARY)
    clauses = []
    for _ in range(n_clauses):
        n_vars = rng.randint(1, 3)
        clause = [(kind, (0, v)) for v in range(1, n_vars + 1)]
        clause += [(f"c{rng.choice(concepts)}", (rng.randint(1, n_vars),)) for _ in range(rng.randint(0, 2))]
        clause += [(p, (rng.randint(1, n_vars),)) for p in rng.sample(UNARY, rng.randint(0, 1))]
        if n_vars > 1:
            clause += [(p, tuple(rng.sample(range(1, n_vars + 1), 2))) for p in rng.sample(BINARY, rng.randint(0, 2))]
        clauses.append(clause)
    names = list(scenes)
    with tempfile.TemporaryDirectory() as tmp:
        task = Path(tmp)
        ilp.write_task(task, scenes, names, [], concepts, relations, kind)
        for clause in clauses:
            (task / "prog.pl").write_text(ilp.format_program([clause], "target")[0] + "\n")
            # declare every predicate, so clauses over predicates without facts simply fail
            dynamic = ", ".join(f"{p}/{len(a)}" for p, a in clause)
            goal = (f"dynamic(({dynamic})), consult('{task}/bk.pl'), consult('{task}/prog.pl'), "
                    f"forall(member(E, [{','.join(names)}]), (target(E) -> format('~w 1~n', [E]) ; format('~w 0~n', [E]))), halt.")
            res = subprocess.run([swipl, "-q", "-g", goal], capture_output=True, text=True)
            prolog = dict(line.split() for line in res.stdout.splitlines())
            assert len(prolog) == len(names), f"Prolog failed: {res.stderr[:300]}"
            for e in names:
                ours = ilp.clause_assignment(clause, scenes[e]) is not None
                assert ours == (prolog[e] == "1"), f"matcher != Prolog on {e} for {ilp.format_program([clause], 'target')}"
    print(f"ok  clause matcher agrees with Prolog ({n_clauses} clauses x {n_images} images, {kind} entities)")


if __name__ == "__main__":
    for name, size in MODELS:
        check_model(name, size)
    check_entities()
    check_matcher()
    check_matcher(seed=1, kind="object")
