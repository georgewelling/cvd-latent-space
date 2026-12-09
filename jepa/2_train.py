"""Step 2: train the whole-path JEPA with class-weighted NLL; the epoch is picked on held-aside train patients."""

import csv

import numpy as np
import torch

from shared import (batch_size, epochs, held_aside, load_patients, lr, nll, out_path, pad, PathJepa, seed,
                    weight_decay)


def batch_nll(net, patients, labels, weights):
    """class-weighted NLL over every real (path so far -> next stay) target in a batch"""
    z, log_gap_prev, log_gap, mask = pad(patients)
    summary, _ = net.read(z[:, :-1], log_gap_prev[:, :-1]) # the dx stay is only ever a target
    loss = nll(*net.head(summary, z[:, :-1], log_gap), z[:, 1:])
    w = weights[torch.as_tensor(labels)][:, None].expand_as(mask) # each target weighted by its patient's disease
    return (w * loss)[mask].mean()


def measure(net, patients, labels, weights):
    """mean class-weighted NLL over all patients, in batches"""
    with torch.no_grad():
        parts = [batch_nll(net, patients[i:i + batch_size], labels[i:i + batch_size], weights).item()
                 for i in range(0, len(patients), batch_size)]
    return float(np.mean(parts))


if __name__ == "__main__":
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    patients, labels = load_patients("train")
    aside = held_aside(len(patients))
    fit = [i for i in range(len(patients)) if i not in aside]
    aside = sorted(aside)
    val_patients, val_labels = load_patients("val")

    # weights = inverse train-class frequency over the targets (a patient with more stays has more targets)
    counts = np.bincount(np.repeat(labels[fit], [len(patients[i][1]) - 1 for i in fit]), minlength=4)
    weights = torch.tensor(counts.sum() / (4 * counts), dtype=torch.float32)

    net = PathJepa()
    optimiser = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    best = float("inf")
    log = csv.writer(open(out_path / "log.csv", "w", newline="", buffering=1))
    log.writerow(["epoch", "train", "aside", "val"])
    for epoch in range(1, epochs + 1):
        net.train()
        order = rng.permutation(fit)
        losses = []
        for i in range(0, len(order), batch_size):
            batch = order[i:i + batch_size]
            loss = batch_nll(net, [patients[j] for j in batch], labels[batch], weights)
            loss.backward()
            optimiser.step()
            optimiser.zero_grad()
            losses.append(loss.item())

        net.eval()
        aside_loss = measure(net, [patients[i] for i in aside], labels[aside], weights)
        val_loss = measure(net, val_patients, val_labels, weights)
        log.writerow([epoch, np.mean(losses), aside_loss, val_loss])
        if aside_loss < best:
            best = aside_loss
            torch.save({"net": net.state_dict(), "epoch": epoch}, out_path / "best.pt")
        if epoch % 25 == 0:
            print(f"epoch {epoch}: train {np.mean(losses):.4f}, aside {aside_loss:.4f}, val {val_loss:.4f}", flush=True)
