#!/usr/bin/env python3
"""Quick plot of recorded object wrench and GWS norm envelope."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("npz", type=str, default="wrench_logs/wrench_annotation.npz")
    parser.add_argument("--frame", type=int, default=-1, help="Frame index for GWS scatter (default: last)")
    args = parser.parse_args()

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("pip install matplotlib")
        raise

    data = np.load(args.npz)
    t = data["time"]
    w = data["object_wrench"]
    frame = args.frame if args.frame >= 0 else len(t) - 1
    gws = data["gws_boundary"][frame]

    fig, axes = plt.subplots(2, 1, figsize=(10, 7))
    labels = ["fx", "fy", "fz", "tx", "ty", "tz"]
    for i in range(6):
        axes[0].plot(t, w[:, i], label=labels[i])
    axes[0].set_xlabel("time (s)")
    axes[0].set_ylabel("object wrench")
    axes[0].legend(ncol=3, fontsize=8)
    axes[0].set_title("Net object wrench from hand contacts")

    if gws.shape[0] > 0:
        norms = np.linalg.norm(gws, axis=1)
        axes[1].hist(norms, bins=40, color="steelblue", alpha=0.85)
        axes[1].axvline(np.linalg.norm(w[frame]), color="crimson", ls="--", label="|actual wrench|")
        axes[1].set_xlabel("|s_Wg(u)|")
        axes[1].set_ylabel("count")
        axes[1].legend()
        axes[1].set_title(f"GWS boundary sample magnitudes @ frame {frame}")
    else:
        axes[1].text(0.5, 0.5, "No contacts at selected frame", ha="center", transform=axes[1].transAxes)

    fig.tight_layout()
    out = Path(args.npz).with_suffix(".png")
    fig.savefig(out, dpi=120)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
