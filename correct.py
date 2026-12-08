"""Stage 4: correct the classifier with feedback on its explanation, without changing its architecture.

Feedback is a set of concepts the classifier should not rely on, e.g. a confounder its
explanation revealed ("class 0 is decided by *gray* cubes"). It comes from a user, or on CLEVR-Hans
from a simulated user (`clevr.confounder_concepts`) who knows the true class rules.

The classifier is fine-tuned on its training images with two terms (explanatory interactive
learning: right answers, for the right reasons):

* cross-entropy on the true labels;
* an invariance term: the KL divergence between the classifier's prediction and its prediction
  with the flagged concepts removed from the concept-site activations (their SAE contributions
  subtracted wherever they are on). It is zero when the classifier ignores those concepts.

Only the weights downstream of the concept site are trained (ViT: the last block and the head;
CNN: the head), in eval mode. Everything upstream stays fixed, so the concept-site activations,
and with them the SAE's concepts, are exactly the same before and after the correction: the
corrected classifier is explained with the same concepts, and its explanation can be compared
with the old one concept by concept.
"""

import torch
import torch.nn.functional as F
from toolbox.optim import OptimizerConfig
from toolbox.torch.optim import create_optimizer
from toolbox.torch.training import Stepper

from evaluate import class_accuracy, intervention_test


def downstream_parameters(classifier, x):
    """The parameters the classifier uses after the concept site (found by a backward pass).

    Args:
        classifier (Classifier): The model being corrected.
        x (torch.Tensor): A batch of images, to trace which parameters ``finish`` uses.

    Returns:
        list[torch.nn.Parameter]: Parameters that receive a gradient through `Classifier.finish`.
    """
    with torch.no_grad():
        acts, ctx = classifier.split(x)
    classifier.zero_grad(set_to_none=True)
    classifier.finish(acts, ctx).sum().backward()
    params = [p for p in classifier.parameters() if p.grad is not None]
    classifier.zero_grad(set_to_none=True)
    return params


def correction_losses(classifier, sae, x, y, flagged):
    """Cross-entropy and invariance to the flagged concepts for one batch (see the module docstring).

    Args:
        classifier (Classifier): The model being corrected.
        sae (SparseAutoencoder): The SAE that defines the concepts (fixed).
        x (torch.Tensor): ``[B, 3, H, W]`` normalized images.
        y (torch.Tensor): ``[B]`` true labels.
        flagged (torch.Tensor): ``[n_concepts]`` bool, the concepts the classifier should not use.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: ``(cross_entropy, invariance)``.
    """
    with torch.no_grad():
        acts, ctx = classifier.split(x)
        z = sae.encode(acts)
        f = flagged.float()
        acts_removed = sae.ablate(acts, f, z)
        acts_recon_clean = sae.decode(z * (1.0 - f))  # no reconstruction error
    log_p = classifier.finish(acts, ctx).log_softmax(-1)
    log_p_removed = classifier.finish(acts_removed, ctx).log_softmax(-1)
    log_p_recon = classifier.finish(acts_recon_clean, ctx).log_softmax(-1)
    ce = (F.nll_loss(log_p, y) + F.nll_loss(log_p_removed, y) + F.nll_loss(log_p_recon, y)) / 3.0
    invariance = F.kl_div(log_p, log_p_removed.detach(), log_target=True, reduction="batchmean")
    return ce, invariance


def correct(classifier, sae, loader, flagged, epochs=5, lr=1e-4, weight=1.0, device=None):
    """Fine-tune the classifier's downstream weights in place (see the module docstring).

    Args:
        classifier (Classifier): The model to correct.
        sae (SparseAutoencoder): The SAE that defines the concepts.
        loader (DataLoader): Training images with their true labels (`data.Data.loader`).
        flagged (torch.Tensor): ``[n_concepts]`` bool, the concepts the classifier should not use.
        epochs (int): Passes over the training images.
        lr (float): Learning rate (AdamW).
        weight (float): Weight of the invariance term.
        device (torch.device, optional): Device; defaults to the classifier's.
    """
    device = device or next(classifier.parameters()).device
    classifier.eval()  # no dropout, fixed normalization statistics: only the weights change
    sae.eval().requires_grad_(False)
    flagged = flagged.to(device)
    params = downstream_parameters(classifier, next(iter(loader))["image"][:2].to(device))
    trainable = {id(p) for p in params}
    for p in classifier.parameters():
        p.requires_grad_(id(p) in trainable)
    print(f"training {sum(p.numel() for p in params)} of {sum(p.numel() for p in classifier.parameters())} "
          f"parameters (downstream of the concept site)")
    stepper = Stepper(create_optimizer(classifier, OptimizerConfig(name="adamw", lr=lr)))  # trainable ones only
    for epoch in range(epochs):
        totals = torch.zeros(2)
        for batch in loader:
            x, y = batch["image"].to(device), batch["label"].to(device)
            ce, inv = correction_losses(classifier, sae, x, y, flagged)
            stepper.backward(ce + weight * inv)
            totals += torch.tensor([ce.item(), inv.item()]) / len(loader)
        print(f"epoch {epoch + 1}/{epochs}: cross-entropy {totals[0]:.4f}, invariance {totals[1]:.4f}")
    for p in classifier.parameters():
        p.requires_grad_(True)


def reliance(classifier, sae, loader, out, flagged, class_names, device):
    """How well the classifier does, and how much it relies on the flagged concepts, on the test images.

    Args:
        classifier (Classifier): The model.
        sae (SparseAutoencoder): The SAE that defines the concepts.
        loader (DataLoader): Unshuffled test loader.
        out (dict): `evaluate.encode_dataset` output of this classifier on the test images.
        flagged (torch.Tensor): ``[n_concepts]`` bool.
        class_names (list[str]): Class names.
        device (torch.device): Device to run on.

    Returns:
        dict: ``accuracy``, ``class_accuracy`` and, on all test images where a flagged concept is on,
        ``flagged_necessity`` / ``flagged_prob_drop`` (decision changes / probability of the
        classifier's class lost when the flagged concepts are removed), against ``_random``
        (as many random active concepts), and ``flagged_images``.
    """
    on = out["concepts"].bool() & flagged.cpu()  # [N, n_concepts]: flagged concepts on in each image
    causal = intervention_test(classifier, sae, loader, out, on, on.any(1), device)
    return dict(accuracy=(out["logits"].argmax(-1) == out["labels"]).float().mean().item(),
                class_accuracy=class_accuracy(out, class_names),
                flagged_necessity=causal["necessity"], flagged_necessity_random=causal["necessity_random"],
                flagged_prob_drop=causal["prob_drop"], flagged_prob_drop_random=causal["prob_drop_random"],
                flagged_images=causal["tested_images"])
