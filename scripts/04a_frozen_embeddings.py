"""Step 4a: embeddings of a ResNet-50 never trained on these drawings (Sections 4.4 and 5.3).

--weights imagenet   ImageNet weights: used by the representation-level probes and as a control in script 16
--weights random     the same architecture with random initialization (seed 0): second control in script 16
"""
import argparse

import numpy as np
import pandas as pd

from _common import load_cfg, out
from hwleak.deep.data import ImageDataset
from hwleak.deep.train import device

import torch  # noqa: E402  (after hwleak.deep sets the MPS fallback)
import torchvision.models as tvm  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/paths.yaml")
ap.add_argument("--dataset", required=True)
ap.add_argument("--weights", default="imagenet", choices=["imagenet", "random"],
                help="random: the same ResNet-50 with random initialization (seed 0)")
args = ap.parse_args()
cfg = load_cfg(args.config)
man = pd.read_csv(out(cfg, f"manifest_{args.dataset}.csv"))
dev = device()
torch.manual_seed(0)
m = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2 if args.weights == "imagenet" else None)
m.fc = torch.nn.Identity()
m.eval().to(dev)
Z = []
with torch.no_grad():
    for x, _, _ in DataLoader(ImageDataset(man, train=False), batch_size=64, num_workers=0):
        Z.append(m(x.to(dev)).cpu().numpy())
fn = out(cfg, f"emb_{'frozen' if args.weights == 'imagenet' else 'random'}_{args.dataset}.npz")
np.savez_compressed(fn, Z=np.concatenate(Z), sample_id=man["sample_id"].to_numpy())
print("saved", fn)
