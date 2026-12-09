"""Step 1: each patient's path of stays (2+ pre stays, dx stay last), the 64 PCA directions and the disease balls."""

import numpy as np
import torch

from sklearn.decomposition import PCA

from shared import n_pca, out_path, to_unit, to_z, vector_path

min_pre = 2
core_drop = 0.2 # share of each disease's stays left out of its ball centre


def make_paths(vectors, name):
    """the stays of every jepa patient with min_pre+ pre stays, earliest first"""
    stays = {}
    for group in [name + "_pre", name]: # pre stays and dx stays are kept in separate groups
        keep = vectors[group + "_split"] == "jepa_" + name
        for subject_id, vector, days in zip(vectors[group + "_subject_id"][keep], vectors[group + "_lora"][keep],
                                            vectors[group + "_days"][keep]):
            stays.setdefault(subject_id, []).append((days, vector))
    labels = dict(zip(vectors[name + "_subject_id"], vectors[name + "_labels"]))

    rows = {"vectors": [], "days": [], "patient": [], "labels": []}
    for subject_id, path in stays.items():
        if len(path) - 1 < min_pre:
            continue
        path.sort(key=lambda stay: -stay[0]) # days count down to the dx stay, so the biggest is the earliest
        for days, vector in path:
            rows["vectors"].append(vector)
            rows["days"].append(days)
            rows["patient"].append(len(rows["labels"]))
        rows["labels"].append(labels[subject_id])
    return {key: np.array(value) for key, value in rows.items()}


def youden(inside, outside):
    """the radius with the largest TPR - FPR when "inside" means distance <= radius"""
    radii = np.unique(inside)
    tpr = np.searchsorted(np.sort(inside), radii, side="right") / len(inside)
    fpr = np.searchsorted(np.sort(outside), radii, side="right") / len(outside)
    return float(radii[np.argmax(tpr - fpr)])


def make_balls(vectors, pca):
    """one ball per disease around the core mean of its region_train dx stays, radius by Youden"""
    keep = vectors["train_split"] == "region_train"
    x = to_unit(to_z(vectors["train_lora"][keep], pca), pca)
    y = vectors["train_labels"][keep]
    pre = to_unit(to_z(vectors["train_pre_lora"][vectors["train_pre_split"] == "jepa_train"], pca), pca)

    centres = []
    for k in range(4):
        mine = x[y == k]
        distance = torch.linalg.norm(mine - torch.nn.functional.normalize(mine.mean(dim=0), dim=-1), dim=1)
        core = mine[distance <= torch.quantile(distance, 1 - core_drop)] # drop the farthest 20%, then average again
        centres.append(torch.nn.functional.normalize(core.mean(dim=0), dim=-1))
    centres = torch.stack(centres)

    d = torch.cdist(x, centres).numpy()
    d_pre = torch.cdist(pre, centres).numpy()
    half_gap = (torch.cdist(centres, centres) + torch.eye(4) * 1e9).min(dim=1).values / 2
    # capped at half the gap to the nearest other centre, so balls cannot overlap
    radii = torch.tensor([min(youden(d[y == k, k], np.r_[d[y != k, k], d_pre[:, k]]), half_gap[k]) for k in range(4)])
    return centres, radii


if __name__ == "__main__":
    vectors = np.load(vector_path)
    for name in ["train", "val"]:
        paths = make_paths(vectors, name)
        np.savez(out_path / f"paths_{name}.npz", **paths)
        print(f"{name}: {len(paths['labels'])} patients, {len(paths['days'])} stays, "
              f"per disease {np.bincount(paths['labels'], minlength=4)}")

    fit = PCA(n_pca, random_state=0).fit(np.load(out_path / "paths_train.npz")["vectors"])
    pca = {"mean": torch.tensor(fit.mean_, dtype=torch.float32),
           "components": torch.tensor(fit.components_, dtype=torch.float32),
           "scale": float(np.sqrt(fit.explained_variance_.mean()))}
    torch.save(pca, out_path / "pca.pt")
    print(f"{n_pca} PCA directions keep {fit.explained_variance_ratio_.sum():.1%} of the variance")

    centres, radii = make_balls(vectors, pca)
    torch.save({"centres": centres, "radii": radii}, out_path / "balls.pt")
    print("radii AF/HF/MI/stroke:", np.round(radii.numpy(), 3))
