"""Step 4: loss curves, and how often the disease most rollouts reach first is the patient's real one."""

import matplotlib.pyplot as plt
import numpy as np
import torch

from sklearn.metrics import balanced_accuracy_score

from shared import Balls, diseases, load_patients, out_path


def report(name, labels, guess):
    recall = [np.mean(guess[labels == k] == k) for k in range(4)]
    print(f"{name:28s} balanced accuracy {balanced_accuracy_score(labels, guess):.3f}  recall "
          + ", ".join(f"{d} {r:.2f}" for d, r in zip(diseases, recall)))


if __name__ == "__main__":
    log = np.loadtxt(out_path / "log.csv", delimiter=",", skiprows=1)
    plt.plot(log[:, 0], log[:, 1], label="train")
    plt.plot(log[:, 0], log[:, 3], label="val")
    plt.axvline(log[np.argmin(log[:, 2]), 0], color="grey", ls=":", label="kept epoch")
    plt.xlabel("epoch")
    plt.ylabel("class-weighted NLL per direction")
    plt.legend()
    plt.savefig(out_path / "loss.png", dpi=150)

    run = np.load(out_path / "rollouts_val.npz")
    labels, hit = run["labels"], run["hit"]
    votes = np.stack([(hit == k).sum(axis=1) for k in range(4)], axis=1) # paths whose first ball is each disease
    guess = votes.argmax(axis=1)
    guess[votes.sum(axis=1) == 0] = 1 # no path reached a ball: guess HF, the most common disease
    print(f"val: {len(labels)} patients, {np.mean(hit == -1):.1%} of paths reach no ball in 2 years")
    report("JEPA rollouts", labels, guess)

    patients, _ = load_patients("val")
    last = Balls().distance(torch.stack([z[-2] for z, _ in patients])).argmin(dim=1).numpy()
    report("last pre stay, nearest ball", labels, last)
    shuffled = [balanced_accuracy_score(np.random.default_rng(i).permutation(labels), guess) for i in range(1000)]
    print(f"{'rollouts vs shuffled labels':28s} balanced accuracy {np.mean(shuffled):.3f}")
