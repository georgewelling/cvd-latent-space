"""Settings, data loading, the whole-path JEPA and the ball regions, used by steps 1-4."""

import numpy as np
import torch

from pathlib import Path

vector_path = Path("C:/mimic/derived/lora_runs/funnel_e10/best/vectors_lora.npz") # from medgemma/5_embed.py
out_path = Path("C:/mimic/derived/jepa") # paths, PCA, balls, checkpoint, rollouts, plots
diseases = ["AF", "HF", "MI", "Stroke"]

n_pca = 64 # directions kept from the 2,560
n_options = 3 # Gaussians per next stay
hidden = 512
gru_hidden = 256

seed = 0
lr = 1e-4
weight_decay = 0.05
batch_size = 64
epochs = 250
aside_share = 0.15 # share of the train patients held aside to pick the epoch

n_paths = 200
horizon_days = 730
min_dt = 30


def to_z(vectors, pca):
    """2,560-number vectors -> 64 PCA numbers (called z)"""
    return (torch.as_tensor(vectors, dtype=torch.float32) - pca["mean"]) @ pca["components"].T / pca["scale"]


def to_unit(z, pca):
    """64 PCA numbers -> the 2,560-number vector, scaled to length 1"""
    return torch.nn.functional.normalize(z * pca["scale"] @ pca["components"] + pca["mean"], dim=-1)


def load_patients(name):
    """(z, days) per patient with the dx stay last, and each patient's disease"""
    data = np.load(out_path / f"paths_{name}.npz")
    z = to_z(data["vectors"], torch.load(out_path / "pca.pt"))
    days = torch.tensor(data["days"], dtype=torch.float32)
    starts = np.r_[0, np.flatnonzero(np.diff(data["patient"])) + 1, len(data["patient"])]
    patients = [(z[a:b], days[a:b]) for a, b in zip(starts[:-1], starts[1:])]
    return patients, data["labels"]


def held_aside(n_patients):
    """positions of the held-aside train patients (the same draw every time)"""
    order = np.random.default_rng(0).permutation(n_patients)
    return set(order[:round(aside_share * n_patients)].tolist())


def pad(patients):
    """pads paths with zeros to the longest: z, log gap since the last stay, log gap to the next, mask of real targets"""
    lengths = torch.tensor([len(days) for _, days in patients])
    z = torch.nn.utils.rnn.pad_sequence([z for z, _ in patients], batch_first=True)
    days = torch.nn.utils.rnn.pad_sequence([days for _, days in patients], batch_first=True)
    log_gap = torch.log1p((days[:, :-1] - days[:, 1:]).clamp(min=0)) # days count down to the dx stay
    log_gap_prev = torch.cat([torch.zeros(len(patients), 1), log_gap], dim=1)
    mask = torch.arange(z.shape[1] - 1)[None, :] < lengths[:, None] - 1
    return z, log_gap_prev, log_gap, mask


class PathJepa(torch.nn.Module):
    """a GRU reads the stays so far; the head gives 3 Gaussian options for the next stay"""

    def __init__(self):
        super().__init__()
        self.gru = torch.nn.GRU(n_pca + 1, gru_hidden, batch_first=True)
        self.body = torch.nn.Sequential(torch.nn.Linear(gru_hidden + n_pca + 1, hidden), torch.nn.GELU(),
                                        torch.nn.Dropout(0.2), torch.nn.Linear(hidden, hidden), torch.nn.GELU(),
                                        torch.nn.Dropout(0.2))
        self.weights = torch.nn.Linear(hidden, n_options)
        self.means = torch.nn.Linear(hidden, n_options * n_pca)
        self.log_sds = torch.nn.Linear(hidden, n_options * n_pca)

    def read(self, z, log_gap_prev, memory=None):
        """runs the GRU over stays: the summary after each stay and the last memory"""
        return self.gru(torch.cat([z, log_gap_prev[..., None]], dim=-1), memory)

    def head(self, summary, z, log_dt):
        """log weights, means and log spreads of the 3 options for the stay log_dt later"""
        h = self.body(torch.cat([summary, z, log_dt[..., None]], dim=-1))
        shape = (*z.shape[:-1], n_options, n_pca)
        means = z[..., None, :] + self.means(h).view(shape) # each option is a move away from this stay
        return self.weights(h).log_softmax(dim=-1), means, self.log_sds(h).view(shape).clamp(-5, 2)


def nll(log_w, means, log_sds, z_next):
    """negative log likelihood of each real next stay under the 3 options, per direction"""
    log_prob = (-0.5 * ((z_next[..., None, :] - means) / log_sds.exp()) ** 2 - log_sds
                - 0.5 * np.log(2 * np.pi)).sum(dim=-1)
    return -(log_w + log_prob).logsumexp(dim=-1) / n_pca


class Balls:
    """the four disease balls; read gives (stays, 4) with a 1 for the ball a stay is in (nearest centre if two)"""

    def __init__(self):
        saved = torch.load(out_path / "balls.pt")
        self.pca, self.centres, self.radii = torch.load(out_path / "pca.pt"), saved["centres"], saved["radii"]

    def distance(self, z):
        return torch.cdist(to_unit(z, self.pca), self.centres)

    def read(self, z):
        distance = self.distance(z)
        inside = distance <= self.radii
        nearest = torch.where(inside, -distance, -np.inf).argmax(dim=1)
        return (torch.nn.functional.one_hot(nearest, 4) * inside.any(dim=1, keepdim=True)).float()
