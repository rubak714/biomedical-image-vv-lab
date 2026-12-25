"""Train the network twice: once on clean images, once on images spoiled on purpose.

    python scripts/train_unet.py clean
    python scripts/train_unet.py robust
"""

# Code written by Claude (AI). Idea and direction: Rubaiya.

import argparse
import json
import time

import numpy as np
import torch
from skimage.morphology import dilation, footprint_rectangle
from skimage.segmentation import find_boundaries

from vvlab.data import ROOT, download, load_folder, split_train
from vvlab.degrade import FAULTS, degrade
from vvlab.metrics import score
from vvlab.unet import SmallUNet, normalise, predict, to_labels


def target_classes(labels):
    """0 background, 1 inside, 2 border. The gap between touching nuclei is border too."""
    t = (labels > 0).astype(np.int64)
    t[find_boundaries(labels, mode="inner")] = 2
    big = dilation(labels, footprint_rectangle((3, 3)))
    small = -dilation(-np.where(labels == 0, 10**6, labels), footprint_rectangle((3, 3)))
    t[(labels == 0) & (big > 0) & (small < big)] = 2
    return t


def crop(image, target, rng, side):
    h, w = image.shape
    if h < side or w < side:
        pad = ((0, max(0, side - h)), (0, max(0, side - w)))
        image, target = np.pad(image, pad, "reflect"), np.pad(target, pad, "reflect")
        h, w = image.shape
    y, x = rng.integers(0, h - side + 1), rng.integers(0, w - side + 1)
    image, target = image[y : y + side, x : x + side], target[y : y + side, x : x + side]
    k = int(rng.integers(4))
    image, target = np.rot90(image, k), np.rot90(target, k)
    if rng.random() < 0.5:
        image, target = image[:, ::-1], target[:, ::-1]
    return image, target


def main():
    ask = argparse.ArgumentParser()
    ask.add_argument("kind", choices=["clean", "robust"])
    ask.add_argument("--epochs", type=int, default=40)
    ask.add_argument("--threads", type=int, default=2)
    a = ask.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    learning, tuning = split_train(load_folder(download() / "train"))
    data = [(image, target_classes(labels)) for _, image, labels in learning]
    model = SmallUNet()
    steps = a.epochs * (len(data) // 8)
    adam = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.OneCycleLR(adam, 6e-3, total_steps=steps)
    loss_of = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.0, 2.0]))
    names, log, start = list(FAULTS), [], time.time()
    for epoch in range(a.epochs):
        model.train()
        order, total = rng.permutation(len(data)), 0.0
        for i in range(0, len(data) // 8 * 8, 8):
            xs, ts = [], []
            for j in order[i : i + 8]:
                image, target = crop(*data[j], rng, 192)
                if a.kind == "robust" and rng.random() < 0.6:
                    fault, level = names[rng.integers(8)], int(rng.integers(1, 4))
                    image = degrade(image, fault, level, int(rng.integers(1 << 31)))
                xs.append(normalise(image))
                ts.append(target)
            x = torch.from_numpy(np.stack(xs).copy())[:, None]
            loss = loss_of(model(x), torch.from_numpy(np.stack(ts).copy()))
            adam.zero_grad()
            loss.backward()
            adam.step()
            plan.step()
            total += loss.item()
        if epoch % 5 == 4:
            model.eval()
            f1 = [score(t, to_labels(predict(x, model)))["f1"] for _, x, t in tuning]
            log.append({"epoch": epoch + 1, "loss": round(total / (len(data) // 8), 4),
                        "tuning_f1": round(float(np.mean(f1)), 4),
                        "minutes": round((time.time() - start) / 60, 1)})  # fmt: skip
            print(log[-1], flush=True)
    # Half precision keeps the file near 1 MB. load_model turns it back to full precision.
    state = {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}
    torch.save(state, ROOT / "models" / f"unet_{a.kind}.pt")
    (ROOT / "models" / f"unet_{a.kind}.json").write_text(
        json.dumps({"kind": a.kind, "epochs": a.epochs, "images": len(learning),
                    "tuning_images": len(tuning), "seed": 7, "log": log}, indent=2) + "\n"
    )  # fmt: skip


if __name__ == "__main__":
    main()
