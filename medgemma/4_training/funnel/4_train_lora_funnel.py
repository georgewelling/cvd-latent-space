"""
Step 4: fine-tune MedGemma with LoRA so its space is shaped like a funnel.

The picture: five fixed points on the unit sphere, all at right angles to each other. One is "unrelated
to heart disease", the other four are AF, HF, MI and stroke. Every stay has a strength (strength.py):
100 for the dx stay, falling towards 0 the further before the diagnosis it was. A stay should sit on the
line from the unrelated point to its own disease's point, strength / 100 of the way along. So far-off
stays bunch near the unrelated point and stays close to diagnosis fan out towards their disease.

What is trained:
    LoRA    small extra weights on MedGemma's attention layers (MedGemma itself stays frozen)
    head    a small classifier outside MedGemma, 2,560 -> 5 outputs (AF, HF, MI, stroke, unrelated)

Three losses, added together:
    strength loss   cross entropy between the head's output and a soft target: own disease = strength / 100,
                    unrelated = 1 - strength / 100. Rarer outputs are weighted up.
    distance        every stay should be as far from the unrelated point as its strength says
    direction       every stay should be close to its spot on the line, weighted by strength squared, so the
                    pull is weak far from diagnosis and strong near it

Data: dx stays of region and jepa train patients, plus the pre stays of jepa train patients (no post stays).
Val: a fixed sample of 2,000 dx and pre stays from region and jepa val patients.
The adapter, head and centres with the lowest val loss are saved in out_path / "best".
These settings are the ones the funnel_e10 run used (10 epochs, 16 stays per update, 60 warm-up updates).
"""

import csv
import json
import random
import sys

import numpy as np
import torch

from pathlib import Path
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, AutoModelForImageTextToText, get_constant_schedule_with_warmup
from sklearn.metrics import balanced_accuracy_score

sys.path.append(str(Path(__file__).resolve().parents[2])) # strength.py is two folders up, in medgemma/
from strength import add_strength

random.seed(0)
np.random.seed(0)
torch.manual_seed(0)

model_path = Path("C:/mimic/models/medgemma-1.5-4b")
stays_path = Path("C:/mimic/derived/with_splits")
out_path = Path("C:/mimic/derived/lora_runs/funnel_new") # the run the project uses is funnel_e10; a new name means it is never overwritten
use_cuda = torch.cuda.is_available()
question = "Based on the hospital stay above, how strongly is this patient related to atrial fibrillation, heart failure, myocardial infarction or stroke, from 0 (unrelated to cardiovascular disease) to 100 (has the disease now)?" # goes after the stay text

# run settings
epochs = 10
warmup_steps = 60
batch_size = 4 # what fits on my GPU
accum_steps = 4 # gradients of 4 batches are added up before each update, so one update = 16 stays
lora_lr = 4e-5
head_lr = 2e-4
head_scale = 10 # the vectors have length 1, so they are scaled up before the head
distance_weight = 1.0
direction_weight = 1.0
eval_every = 500 # updates between val checks
val_size = 2000
val_batch = 8

labels_of = {"AF": 0, "HF": 1, "MI": 2, "Stroke": 3}
unrelated = 4
n_out = 5

# which split each patient is in
with open(stays_path / "splits.csv", newline="") as f:
    split_of = {}
    for row in csv.DictReader(f):
        split_of[int(row["subject_id"])] = row["split"]

with open(stays_path / "stays.json") as f:
    patients = json.load(f)
add_strength(patients)

# dx stays of region + jepa patients, pre stays of jepa patients only, no post stays
train_stays = []
val_stays = []
for patient in patients:
    for stay in patient:
        split = split_of.get(stay["subject_id"])
        if stay["phase"] == "dx" and split in ["region_train", "jepa_train"]:
            train_stays.append(stay)
        if stay["phase"] == "dx" and split in ["region_val", "jepa_val"]:
            val_stays.append(stay)
        if stay["phase"] == "pre" and split == "jepa_train":
            train_stays.append(stay)
        if stay["phase"] == "pre" and split == "jepa_val":
            val_stays.append(stay)
val_stays = random.Random(0).sample(val_stays, val_size)


# LoRA on the attention layers (q, k, v, o) of the language part of MedGemma
config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj)",
)

model = AutoModelForImageTextToText.from_pretrained(
    model_path,
    dtype=torch.bfloat16 if use_cuda else torch.float32,
    device_map="cuda" if use_cuda else "cpu", # run on cpu if no gpu
)
model = get_peft_model(model, config)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}) # didn't fit on my GPU without

processor = AutoProcessor.from_pretrained(model_path)
processor.tokenizer.padding_side = "right" # padding goes after the text, so the last real token is easy to find

# small head kept outside MedGemma
head = torch.nn.Sequential(
    torch.nn.Linear(2560, 512),
    torch.nn.GELU(),
    torch.nn.Dropout(0.1),
    torch.nn.Linear(512, 128),
    torch.nn.GELU(),
    torch.nn.Dropout(0.1),
    torch.nn.Linear(128, n_out),
).to(model.device)

# The five fixed centres: AF, HF, MI, stroke, unrelated. QR of a random matrix gives 5 columns that have
# length 1 and are at right angles to each other. They are fixed (not trained) so the regions can't all
# shrink together into one spot.
q, _ = torch.linalg.qr(torch.randn(2560, 5))
centres = q.T.contiguous().to(model.device)


def get_vectors(batch):
    """runs a batch of stays through MedGemma and returns each one's last-layer vector at its last real token,
    scaled to length 1"""
    prompts = []
    for stay in batch:
        prompts.append([{"role": "user", "content": [{"type": "text", "text": stay["text"] + "\n\n" + question}]}])

    inputs = processor.apply_chat_template(
        prompts, processor_kwargs={"padding": True}, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt",
    ).to(model.device)
    out = model(**inputs, output_hidden_states=True, logits_to_keep=1, use_cache=False)
    last_layer = out.hidden_states[-1]

    vectors = []
    for i in range(len(batch)):
        last = inputs["attention_mask"][i].sum() - 1 # the mask is 1 for real tokens, so this is the last real one
        vectors.append(last_layer[i, last].float())
    vectors = torch.stack(vectors)
    return torch.nn.functional.normalize(vectors, dim=-1)


def get_targets(batch):
    """soft target per output: own disease = strength / 100, the rest on unrelated"""
    targets = torch.zeros(len(batch), n_out)
    for i, stay in enumerate(batch):
        s = stay["strength"] / 100
        targets[i, labels_of[stay["disease"]]] = s
        targets[i, unrelated] = 1 - s
    return targets.to(model.device)


def funnel_points(batch):
    """where each stay should sit: on the line from the unrelated centre to its disease centre,
    strength / 100 of the way along, then put back on the unit sphere"""
    s = torch.tensor([stay["strength"] / 100 for stay in batch], device=model.device)
    k = torch.tensor([labels_of[stay["disease"]] for stay in batch], device=model.device)
    points = (1 - s[:, None]) * centres[unrelated] + s[:, None] * centres[k]
    return torch.nn.functional.normalize(points, dim=-1), s


def funnel_loss(h, batch):
    """distance: how far each stay is from the unrelated centre, compared with how far its target point is
    direction: how far each stay is from its target point, weighted by strength squared"""
    points, s = funnel_points(batch)
    d_now = (h - centres[unrelated]).norm(dim=1)
    d_target = (points - centres[unrelated]).norm(dim=1)
    distance = ((d_now - d_target) ** 2).mean()
    direction = (s ** 2 * ((h - points) ** 2).sum(dim=1)).mean()
    return distance, direction


def get_loss(scores, targets):
    return torch.nn.functional.cross_entropy(scores, targets, weight=class_weights)


def val_score():
    """
    Checks the model on the val stays. Returns:
        val loss                  the same three losses as in training
        dx balanced accuracy      does the head name the right disease for dx stays
        pre strength error        on pre stays, how far the head's total heart-disease score is from the strength
        pre distance error        on pre stays, how far off the distance from the unrelated centre is
        pre nearest own disease   share of pre stays (strength 1+) whose nearest disease centre is their own
    """
    model.eval()
    head.eval()
    losses = []
    preds = []
    labels = []
    strength_errors = []
    distance_errors = []
    right_way = []
    with torch.no_grad():
        for i in range(0, len(val_stays), val_batch):
            batch = val_stays[i:i + val_batch]
            h = get_vectors(batch)
            scores = head(head_scale * h)
            distance, direction = funnel_loss(h, batch)
            loss = get_loss(scores, get_targets(batch)) + distance_weight * distance + direction_weight * direction
            losses.append(loss.item() * len(batch))

            strengths = 100 * scores.softmax(dim=1)[:, :4]
            points, _ = funnel_points(batch)
            d_now = (h - centres[unrelated]).norm(dim=1)
            d_target = (points - centres[unrelated]).norm(dim=1)
            nearest = (h @ centres[:4].T).argmax(dim=1)
            for j, stay in enumerate(batch):
                if stay["phase"] == "dx":
                    preds.append(strengths[j].argmax().item())
                    labels.append(labels_of[stay["disease"]])
                else:
                    strength_errors.append(abs(strengths[j].sum().item() - stay["strength"]))
                    distance_errors.append(abs(d_now[j].item() - d_target[j].item()))
                    if stay["strength"] >= 1:
                        right_way.append(nearest[j].item() == labels_of[stay["disease"]])
    model.train()
    head.train()
    return (sum(losses) / len(val_stays), balanced_accuracy_score(labels, preds),
            np.mean(strength_errors), np.mean(distance_errors), np.mean(right_way))


def add_row(file, header, row):
    """appends one row to a csv, writing the header first if the file is new"""
    new_file = not file.exists()
    with open(file, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(header)
        writer.writerow(row)


def save_best(folder, epoch, step, best):
    """the LoRA adapter, plus the head and centres that the later scripts read from state.pt"""
    model.save_pretrained(str(folder))
    torch.save({"head": head.state_dict(), "centres": centres, "epoch": epoch, "step": step, "best": best},
               folder / "state.pt")


# Rarer outputs count more in the loss. "mass" is how much target each output gets over all train stays;
# each weight is the total divided by (5 x that output's mass), so an output with a fifth of the total gets 1.
mass = get_targets(train_stays).sum(dim=0)
class_weights = mass.sum() / (n_out * mass)

# gentle steps for LoRA, bigger ones for the new head
lora_params = [p for p in model.parameters() if p.requires_grad]
head_params = list(head.parameters())
optimiser = torch.optim.AdamW([
    {"params": lora_params, "lr": lora_lr},
    {"params": head_params, "lr": head_lr},
], weight_decay=0.01)

# the learning rate climbs from 0 over the first warmup_steps updates, then stays constant
scheduler = get_constant_schedule_with_warmup(optimiser, num_warmup_steps=warmup_steps)
n_steps = (len(train_stays) + batch_size - 1) // batch_size # batches per epoch (the last one can be smaller)


if __name__ == "__main__":
    print(f"{len(train_stays)} train stays, {len(val_stays)} val stays, {n_steps} batches per epoch")
    print(f"output weights {[round(w, 2) for w in class_weights.tolist()]}")
    out_path.mkdir(parents=True, exist_ok=True)
    train_log = out_path / "train_log.csv"
    val_log = out_path / "val_log.csv"

    model.train()
    head.train()
    global_step = 0 # updates so far
    best = float("inf") # lowest val loss so far
    for epoch in range(epochs):
        order = train_stays[:]
        random.shuffle(order) # new order every epoch
        for step in range(n_steps):
            batch = order[step * batch_size:(step + 1) * batch_size]
            h = get_vectors(batch)

            strength_loss = get_loss(head(head_scale * h), get_targets(batch))
            distance, direction = funnel_loss(h, batch)
            loss = strength_loss + distance_weight * distance + direction_weight * direction
            (loss / accum_steps).backward() # gradients add up until the update

            # one update every accum_steps batches, and at the end of the epoch
            if (step + 1) % accum_steps != 0 and step + 1 != n_steps:
                continue
            lr = optimiser.param_groups[0]["lr"] # LoRA learning rate used for this update
            torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0) # stops one bad batch from making a huge step
            optimiser.step()
            scheduler.step()
            optimiser.zero_grad()
            global_step += 1

            add_row(train_log, ["step", "epoch", "lr", "strength_loss", "distance_loss", "direction_loss", "total_loss"],
                    [global_step, epoch + 1, lr, strength_loss.item(), distance.item(), direction.item(), loss.item()])
            if global_step % 50 == 0:
                print(f"epoch {epoch + 1}/{epochs}  update {global_step}  lr {lr:.2e}  strength {strength_loss.item():.3f}  "
                      f"distance {distance.item():.4f}  direction {direction.item():.4f}")

            # val check every eval_every updates and at the end of each epoch; keep the best one
            if global_step % eval_every == 0 or step + 1 == n_steps:
                val_loss, val_acc, val_strength_error, val_distance_error, val_right_way = val_score()
                add_row(val_log, ["step", "epoch", "val_loss", "val_dx_balanced_accuracy", "val_pre_strength_error",
                                  "val_pre_distance_error", "val_pre_nearest_own_cvd"],
                        [global_step, epoch + 1, val_loss, val_acc, val_strength_error, val_distance_error, val_right_way])
                print(f"epoch {epoch + 1}  update {global_step}  val loss {val_loss:.4f}  dx balanced accuracy {val_acc:.3f}  "
                      f"pre strength error {val_strength_error:.1f}  pre distance error {val_distance_error:.3f}  "
                      f"pre nearest own disease {val_right_way:.2f}")
                if val_loss < best:
                    best = val_loss
                    save_best(out_path / "best", epoch + 1, global_step, best)
                    print(f"saved to {out_path / 'best'} (best so far)")

    print(f"best val loss {best:.4f}")
