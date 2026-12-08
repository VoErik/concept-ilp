"""Checks of the invariants the explanations rest on; no data needed.

1. ``finish(*split(x))`` reproduces ``forward(x)`` exactly (ViTs with and without register
   tokens, CNNs, Swin), so concepts are read and edited on the model's own computation; for ViTs,
   ``split`` returns the patch tokens a hook on the last block's input sees.
2. `Classifier.region_weights` equals each patch's contribution to the CLS token's attention
   output, computed from timm's own attention weights and values.
3. Removing no concepts leaves the logits unchanged; removing all of them leaves the SAE's bias
   and reconstruction error.
4. Pooling regions (`evaluate.pool_regions`) sums concept activations and attention over each
   block of cells, also on grids that do not divide evenly.
5. The clause matcher (`ilp.clause_assignment`) agrees with SWI-Prolog on random tasks and
   clauses with all relations and positions (skipped if ``swipl`` is not installed).

Usage::

    uv run checks.py
"""

import random
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch
from toolbox.torch.internals import capture, run_and_capture
from toolbox.torch.sae import SAEConfig, SparseAutoencoder

import ilp
from evaluate import patch_map, pool_regions, remove_concepts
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


def check_pooling(n=3, rows=5, cols=7, k=2, m=10, factor=2):
    """Check 4: every merged region holds the sum of its cells, on a grid that does not divide evenly."""
    torch.manual_seed(0)
    idx = torch.stack([torch.randperm(m)[:k] for _ in range(n * rows * cols)]).view(n, rows * cols, k).int()
    val = (torch.rand(n, rows * cols, k) * (torch.rand(n, rows * cols, k) > 0.3)).half()
    out = dict(patch_idx=idx, patch_val=val, attention=torch.rand(n, rows * cols).half(), grid=(rows, cols))
    pooled = pool_regions(out, factor)
    r, c = -(-rows // factor), -(-cols // factor)

    def block_sum(x):  # [n, rows * cols] -> [n, r * c]
        padded = torch.zeros(n, r * factor, c * factor)
        padded[:, :rows, :cols] = x.float().view(n, rows, cols)
        return padded.view(n, r, factor, c, factor).sum((2, 4)).flatten(1)

    assert pooled["grid"] == (r, c)
    assert torch.allclose(pooled["attention"].float(), block_sum(out["attention"]), atol=1e-2), "pooled attention"
    for concept in range(m):
        assert torch.allclose(patch_map(pooled, concept), block_sum(patch_map(out, concept)), atol=1e-3), "pooled concepts"
    print("ok  region pooling")


def check_matcher(n_images=60, n_clauses=40, rows=4, cols=5, seed=0):
    """Check 5: random facts as in `ilp.write_task`, random clauses, our matcher vs. Prolog."""
    swipl = shutil.which("swipl")
    if swipl is None:
        print("skipped clause matcher check: swipl not found")
        return
    rng = random.Random(seed)
    concepts = [0, 1, 2]
    regions = {f"i{i}": {r: {c for c in concepts if rng.random() < 0.3}
                         for r in rng.sample(range(rows * cols), rng.randint(1, 6))} for i in range(n_images)}
    relations = list(ilp.BINARY + ilp.UNARY)
    clauses = []
    for _ in range(n_clauses):
        n_vars = rng.randint(1, 3)
        clause = [("region", (0, v)) for v in range(1, n_vars + 1)]
        clause += [(f"c{rng.choice(concepts)}", (rng.randint(1, n_vars),)) for _ in range(rng.randint(0, 2))]
        clause += [(p, (rng.randint(1, n_vars),)) for p in rng.sample(ilp.UNARY, rng.randint(0, 1))]
        if n_vars > 1:
            clause += [(p, tuple(rng.sample(range(1, n_vars + 1), 2))) for p in rng.sample(ilp.BINARY, rng.randint(0, 2))]
        clauses.append(clause)
    names = list(regions)
    with tempfile.TemporaryDirectory() as tmp:
        task = Path(tmp)
        ilp.write_task(task, regions, names, [], concepts, cols, relations)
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
                ours = ilp.clause_assignment(clause, regions[e], cols) is not None
                assert ours == (prolog[e] == "1"), f"matcher != Prolog on {e} for {ilp.format_program([clause], 'target')}"
    print(f"ok  clause matcher agrees with Prolog ({n_clauses} clauses x {n_images} images)")


if __name__ == "__main__":
    for name, size in MODELS:
        check_model(name, size)
    check_pooling()
    check_matcher()
