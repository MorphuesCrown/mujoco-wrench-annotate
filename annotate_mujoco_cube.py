#!/usr/bin/env python3
"""
Annotate per-frame object wrench and hand–object Grasp Wrench Space (GWS) samples
for MuJoCo cube manipulation demos (e.g. mujoco_menagerie Shadow Hand scene).

References
----------
- TaskDexGrasp GWS estimator: https://github.com/JYChen18/TaskDexGrasp
- Paper: Chen et al., arXiv:2309.13586 (IROS 2024)
- Default model: mujoco_menagerie/shadow_hand/scene_right.xml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

try:
    import mujoco
    import mujoco.viewer
except ImportError:
    print("Install: pip install mujoco numpy", file=sys.stderr)
    raise

from contact_wrench import (
    auto_detect_hand_object,
    contacts_to_arrays,
    extract_hand_object_contacts,
    geom_ids_for_bodies,
    net_object_wrench,
)
from gws_estimator import normalize_contacts, sample_gws_boundary


def resolve_model_path(user_path: str | None) -> Path:
    if user_path:
        p = Path(user_path).expanduser()
        if not p.exists():
            raise FileNotFoundError(p)
        return p

    candidates = [
        Path.home() / "mujoco_menagerie" / "shadow_hand" / "scene_right.xml",
        Path.home() / "Projects" / "mujoco_menagerie" / "shadow_hand" / "scene_right.xml",
        Path.home() / "src" / "mujoco_menagerie" / "shadow_hand" / "scene_right.xml",
    ]
    env = __import__("os").environ.get("MUJOCO_MENAGERIE")
    if env:
        candidates.insert(0, Path(env) / "shadow_hand" / "scene_right.xml")

    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        "No MJCF found. Clone mujoco_menagerie and pass --model:\n"
        "  git clone https://github.com/google-deepmind/mujoco_menagerie.git ~/mujoco_menagerie\n"
        "  python annotate_mujoco_cube.py --model ~/mujoco_menagerie/shadow_hand/scene_right.xml"
    )


def load_model(xml_path: Path):
    # Menagerie scenes use mesh paths relative to the XML directory.
    return mujoco.MjModel.from_xml_path(str(xml_path)), xml_path.parent


def body_id_by_name(model, name: str) -> int:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if bid < 0:
        raise ValueError(f"Body not found: {name}")
    return bid


def run_recording(
    model,
    data,
    hand_geoms: set[int],
    object_geoms: set[int],
    object_body_id: int,
    steps: int,
    gws_samples: int,
    mu: float,
    enable_density: bool,
    viewer: bool,
) -> dict[str, np.ndarray]:
    """Simulate and record wrenches / GWS per frame."""
    times = np.zeros(steps)
    object_wrench = np.zeros((steps, 6))
    num_contacts = np.zeros(steps, dtype=np.int32)
    gws_boundary = np.zeros((steps, gws_samples, 6))
    gws_directions = None

    step_i = 0

    def on_step():
        nonlocal step_i, gws_directions
        if step_i >= steps:
            return False

        contacts = extract_hand_object_contacts(
            model, data, hand_geoms, object_geoms, object_body_id
        )
        w_net = net_object_wrench(contacts)
        pos_raw, normals = contacts_to_arrays(contacts)

        times[step_i] = data.time
        object_wrench[step_i] = w_net
        num_contacts[step_i] = len(contacts)

        if len(contacts) > 0:
            pos_norm, _center, _scale = normalize_contacts(pos_raw)
            # pos_norm is already (p - p̄) / d; use unit scale in grasp matrix
            dirs, boundary = sample_gws_boundary(
                pos_norm,
                normals,
                obj_center=np.zeros(3),
                obj_scale=1.0,
                mu=mu,
                num_directions=gws_samples,
                enable_density=enable_density,
                seed=step_i,
            )
            gws_boundary[step_i] = boundary
            if gws_directions is None:
                gws_directions = dirs
        step_i += 1
        return step_i < steps

    if viewer:
        with mujoco.viewer.launch_passive(model, data) as v:
            while on_step():
                mujoco.mj_step(model, data)
                v.sync()
    else:
        while on_step():
            mujoco.mj_step(model, data)

    return {
        "time": times,
        "object_wrench": object_wrench,
        "num_contacts": num_contacts,
        "gws_boundary": gws_boundary,
        "gws_directions": gws_directions if gws_directions is not None else np.zeros((0, 6)),
        "mu": np.array([mu]),
        "friction_cone": np.array(["PCF_Linf"]),
    }


def export_csv(out_dir: Path, arrays: dict[str, np.ndarray]) -> None:
    """Human-readable per-frame object wrench."""
    import csv

    path = out_dir / "object_wrench.csv"
    header = ["time", "fx", "fy", "fz", "tx", "ty", "tz", "num_contacts"]
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for i in range(len(arrays["time"])):
            row = [arrays["time"][i], *arrays["object_wrench"][i], int(arrays["num_contacts"][i])]
            w.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Annotate cube wrench and per-frame GWS for MuJoCo hand+cube demo."
    )
    parser.add_argument("--model", type=str, default=None, help="Path to scene MJCF XML")
    parser.add_argument("--output", type=str, default="wrench_logs", help="Output directory")
    parser.add_argument("--steps", type=int, default=3000, help="Simulation steps to record")
    parser.add_argument("--gws-samples", type=int, default=256, help="Directions on S^5 per frame")
    parser.add_argument("--mu", type=float, default=0.2, help="Friction coefficient (PCF)")
    parser.add_argument(
        "--enable-density",
        action="store_true",
        help="TaskDexGrasp contact density weighting in GWS sum",
    )
    parser.add_argument("--object-body", type=str, default=None, help="Object body name")
    parser.add_argument("--hand-root-body", type=str, default=None, help="Hand root body name")
    parser.add_argument("--viewer", action="store_true", help="Open passive viewer while recording")
    parser.add_argument("--no-csv", action="store_true", help="Skip CSV export")
    args = parser.parse_args()

    xml_path = resolve_model_path(args.model)
    model, _asset_dir = load_model(xml_path)
    data = mujoco.MjData(model)

    if args.object_body and args.hand_root_body:
        obj_bid = body_id_by_name(model, args.object_body)
        hand_bid = body_id_by_name(model, args.hand_root_body)
        from contact_wrench import collect_body_subtree

        hand_geoms = geom_ids_for_bodies(model, collect_body_subtree(model, hand_bid))
        object_geoms = geom_ids_for_bodies(model, {obj_bid})
        object_body_id = obj_bid
    else:
        hand_geoms, object_geoms, object_body_id, _ = auto_detect_hand_object(model)

    print(f"Model: {xml_path}")
    print(f"Object body id: {object_body_id} ({mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, object_body_id)})")
    print(f"Hand geoms: {len(hand_geoms)}, object geoms: {len(object_geoms)}")
    print(f"Recording {args.steps} frames, GWS samples/frame={args.gws_samples}, mu={args.mu}")

    arrays = run_recording(
        model,
        data,
        hand_geoms,
        object_geoms,
        object_body_id,
        steps=args.steps,
        gws_samples=args.gws_samples,
        mu=args.mu,
        enable_density=args.enable_density,
        viewer=args.viewer,
    )

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "wrench_annotation.npz", **arrays)

    meta = {
        "model": str(xml_path),
        "steps": args.steps,
        "gws_samples": args.gws_samples,
        "mu": args.mu,
        "enable_density": args.enable_density,
        "object_body_id": int(object_body_id),
        "description": {
            "object_wrench": "6D wrench on object at COM in object frame, sum of G_i f_i from contacts",
            "gws_boundary": "Samples s_Wg(u) on grasp wrench boundary (L∞ Minkowski sum), TaskDexGrasp",
        },
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if not args.no_csv:
        export_csv(out_dir, arrays)

    print(f"Saved: {out_dir / 'wrench_annotation.npz'}")
    print(f"       {out_dir / 'meta.json'}")
    if not args.no_csv:
        print(f"       {out_dir / 'object_wrench.csv'}")


if __name__ == "__main__":
    main()
