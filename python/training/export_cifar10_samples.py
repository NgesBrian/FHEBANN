"""
Export CIFAR-10 images in the format tuneResNet20 reads from exported_samples/.

Each image is written as NNNN.bin (4-digit index): 3*32*32 float32 values in
channel-first (R, G, B) order, normalized with the CIFAR-10 mean/std. The
labels are written one per line, in the same order, to labels.csv.

The repository already ships the first 256 samples used in the paper; this
script only needs to be run to export more (or different) images.

Run: python3 python/training/export_cifar10_samples.py
     [--split test|train] [--num-images 256] [--seed 42] [--out-dir exported_samples]
"""

import argparse
import os

import numpy as np
import torchvision

MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
STD = np.array([0.2023, 0.1994, 0.2010], dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["test", "train"], default="test")
    parser.add_argument("--num-images", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42, help="Seed of the random sample of the split")
    parser.add_argument("--data-root", default="./data/cifar10", help="Where torchvision stores CIFAR-10")
    parser.add_argument("--out-dir", default="exported_samples")
    args = parser.parse_args()

    dataset = torchvision.datasets.CIFAR10(root=args.data_root, train=(args.split == "train"), download=True)
    if args.num_images > len(dataset):
        raise ValueError(f"--num-images must be at most {len(dataset)}")
    indices = np.random.default_rng(args.seed).choice(len(dataset), size=args.num_images, replace=False)

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "labels.csv"), "w", encoding="utf-8") as labels:
        for out_idx, idx in enumerate(indices):
            image, label = dataset[int(idx)]
            chw = np.transpose(np.asarray(image, dtype=np.uint8), (2, 0, 1)).astype(np.float32) / 255.0
            chw = (chw - MEAN[:, None, None]) / STD[:, None, None]
            with open(os.path.join(args.out_dir, f"{out_idx:04d}.bin"), "wb") as f:
                f.write(chw.astype(np.float32).tobytes())
            labels.write(f"{label}\n")

    print(f"Wrote {args.num_images} images and labels.csv to {args.out_dir}/")


if __name__ == "__main__":
    main()
