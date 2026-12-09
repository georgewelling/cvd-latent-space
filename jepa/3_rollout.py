"""Step 3: roll each val patient forward 200 times with mcframe and keep the first ball each path reaches."""

import math

import numpy as np
import torch

from mcframe import check_model, simulate

from shared import Balls, horizon_days, load_patients, min_dt, n_paths, n_pca, out_path, pad, PathJepa, seed


class WholePath:
    """the JEPA as an mcframe path model: the state is the current stay plus the GRU's memory"""
    training = False # mcframe's check_model refuses models left in training mode

    def __init__(self, net):
        self.net = net
        self.dim = n_pca + net.gru.hidden_size
        self.noise_dim = n_pca + 1 # 1 picks the option, 64 are the noise

    def start(self, pre_z, pre_days, dt):
        """the GRU reads the pre path once and every path starts from there"""
        self.log_dt = math.log1p(dt)
        z, log_gap_prev, _, _ = pad([(pre_z, pre_days)])
        with torch.no_grad():
            _, memory = self.net.read(z, log_gap_prev)
        return torch.cat([pre_z[-1], memory[0, 0]])

    def init_state(self, x0, n_paths):
        return x0.repeat(n_paths, 1)

    def step(self, x, a, noise, dt):
        stay, memory = x[:, :n_pca], x[:, n_pca:]
        log_dt = torch.full((len(x),), self.log_dt)
        with torch.no_grad():
            log_w, means, log_sds = self.net.head(memory, stay, log_dt)
            noise = noise.float()
            # the first normal picks an option by its weight, the other 64 move away from that option's mean
            u = torch.special.ndtr(noise[:, 0])
            option = (u[:, None] > log_w.exp().cumsum(dim=1)).sum(dim=1).clamp(max=log_w.shape[1] - 1)
            rows = torch.arange(len(x))
            next_stay = means[rows, option] + log_sds[rows, option].exp() * noise[:, 1:]
            _, next_memory = self.net.read(next_stay[:, None], log_dt[:, None], memory[None].contiguous())
        return torch.cat([next_stay, next_memory[0]], dim=1)


def first_hit(inside):
    """per path, the first ball it enters (-1 = none in 2 years); inside is (paths, steps, 4), step 0 skipped"""
    entered = inside[:, 1:].any(dim=2)
    step = entered.float().argmax(dim=1) + 1 # first step inside any ball
    return torch.where(entered.any(dim=1), inside[torch.arange(len(inside)), step].int().argmax(dim=1), -1)


if __name__ == "__main__":
    net = PathJepa()
    net.load_state_dict(torch.load(out_path / "best.pt")["net"])
    net.eval()
    model, balls = WholePath(net), Balls()

    patients, labels = load_patients("val")
    hits = []
    for i, (z, days) in enumerate(patients):
        pre_z, pre_days = z[:-1], days[:-1]
        dt = max(min_dt, float(pre_days[-2] - pre_days[-1])) # the gap between the last two pre stays
        x0 = model.start(pre_z, pre_days, dt)
        if i == 0:
            check_model(model, x0, dt=dt)
        paths = simulate(model, x0, horizon=max(1, math.floor(horizon_days / dt)), n_paths=n_paths, dt=dt,
                         seed=seed * 100_003 + i, record=lambda x: balls.read(x[:, :n_pca]))
        hits.append(first_hit(paths.values > 0).numpy())
    np.savez(out_path / "rollouts_val.npz", hit=np.array(hits), labels=labels)
