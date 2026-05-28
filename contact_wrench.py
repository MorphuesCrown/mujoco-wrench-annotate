"""
Extract hand–object contacts from MuJoCo and assemble 6D wrenches in the object frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    import mujoco
except ImportError:  # pragma: no cover
    mujoco = None


@dataclass
class ContactInfo:
    """Single hand–object contact in the object frame."""

    pos_obj: np.ndarray  # (3,)
    normal_inward: np.ndarray  # (3,) unit, into object
    force_local: np.ndarray  # (3,) [f_n, f_t1, f_t2] in contact frame
    wrench_obj: np.ndarray  # (6,) G @ f at object COM


def geom_ids_for_bodies(model, body_ids: set[int]) -> set[int]:
    gids: set[int] = set()
    for gid in range(model.ngeom):
        if int(model.geom_bodyid[gid]) in body_ids:
            gids.add(gid)
    return gids


def collect_body_subtree(model, root_body_id: int) -> set[int]:
    bodies = {root_body_id}
    changed = True
    while changed:
        changed = False
        for bid in range(1, model.nbody):
            parent = int(model.body_parentid[bid])
            if bid not in bodies and parent in bodies:
                bodies.add(bid)
                changed = True
    return bodies


def auto_detect_hand_object(
    model,
    hand_name_hints: tuple[str, ...] = ("rh_", "lh_", "shadow", "hand"),
    object_name_hints: tuple[str, ...] = ("object", "cube", "box", "block"),
) -> tuple[set[int], set[int], int, int]:
    """Heuristic body / geom sets for Shadow Hand + cube scenes."""
    hand_bodies: set[int] = set()
    object_bodies: set[int] = set()

    for bid in range(1, model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        low = name.lower()
        if any(h in low for h in hand_name_hints):
            hand_bodies |= collect_body_subtree(model, bid)
        if any(o in low for o in object_name_hints):
            object_bodies.add(bid)

    # Free-floating bodies (typical manipulated cube)
    for bid in range(1, model.nbody):
        if model.body_jntnum[bid] > 0:
            for j in range(model.body_jntadr[bid], model.body_jntadr[bid] + model.body_jntnum[bid]):
                if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
                    object_bodies.add(bid)

    if not hand_bodies:
        # Fallback: largest kinematic subtree that is not the object
        hand_bodies = {b for b in range(1, model.nbody) if b not in object_bodies}
    if not object_bodies:
        raise RuntimeError("Could not auto-detect object body; pass --object-body")

    hand_geoms = geom_ids_for_bodies(model, hand_bodies)
    object_geoms = geom_ids_for_bodies(model, object_bodies)
    obj_bid = next(iter(object_bodies))
    return hand_geoms, object_geoms, obj_bid, next(iter(hand_bodies))


def body_pose_world(model, data, body_id: int) -> tuple[np.ndarray, np.ndarray]:
    pos = np.array(data.xpos[body_id], dtype=np.float64)
    rot = np.array(data.xmat[body_id], dtype=np.float64).reshape(3, 3)
    return pos, rot


def world_to_object(vec: np.ndarray, rot_obj: np.ndarray) -> np.ndarray:
    return rot_obj.T @ vec


def build_grasp_matrix_object_frame(
    pos_obj: np.ndarray,
    normal_inward: np.ndarray,
) -> np.ndarray:
    """6×3 grasp matrix at object COM (positions already in object frame)."""
    from gws_estimator import _one_axis_to_three_axes

    n0, n1, n2 = _one_axis_to_three_axes(normal_inward.reshape(1, 3))
    a0, a1, a2 = n0[0], n1[0], n2[0]
    p = pos_obj
    G = np.column_stack(
        [
            np.concatenate([a0, np.cross(p, a0)]),
            np.concatenate([a1, np.cross(p, a1)]),
            np.concatenate([a2, np.cross(p, a2)]),
        ]
    )
    return G


def extract_hand_object_contacts(
    model,
    data,
    hand_geoms: set[int],
    object_geoms: set[int],
    object_body_id: int,
) -> list[ContactInfo]:
    """Parse MuJoCo contacts and return wrenches in the object frame."""
    com_world, rot_world = body_pose_world(model, data, object_body_id)
    contacts: list[ContactInfo] = []

    for ci in range(data.ncon):
        con = data.contact[ci]
        g1, g2 = int(con.geom1), int(con.geom2)
        hand_first = g1 in hand_geoms and g2 in object_geoms
        obj_first = g1 in object_geoms and g2 in hand_geoms
        if not (hand_first or obj_first):
            continue

        force6 = np.zeros(6, dtype=np.float64)
        mujoco.mj_contactForce(model, data, ci, force6)
        f_local = force6[:3].copy()
        if np.linalg.norm(f_local) < 1e-12:
            continue

        frame = np.array(con.frame, dtype=np.float64).reshape(3, 3)
        # Contact x-axis: geom1 → geom2
        n_world = frame[:, 0].copy()
        if obj_first:
            n_world = -n_world  # inward to object

        pos_world = np.array(con.pos, dtype=np.float64)
        pos_obj = world_to_object(pos_world - com_world, rot_world)
        n_obj = world_to_object(n_world, rot_world)
        n_obj = n_obj / max(np.linalg.norm(n_obj), 1e-12)

        G = build_grasp_matrix_object_frame(pos_obj, n_obj)
        w_obj = G @ f_local
        contacts.append(
            ContactInfo(
                pos_obj=pos_obj,
                normal_inward=n_obj,
                force_local=f_local,
                wrench_obj=w_obj,
            )
        )
    return contacts


def net_object_wrench(contacts: list[ContactInfo]) -> np.ndarray:
    """Sum of contact wrenches on the object (6D, object frame at COM)."""
    if not contacts:
        return np.zeros(6, dtype=np.float64)
    return np.stack([c.wrench_obj for c in contacts], axis=0).sum(axis=0)


def contacts_to_arrays(contacts: list[ContactInfo]) -> tuple[np.ndarray, np.ndarray]:
    if not contacts:
        return np.zeros((0, 3)), np.zeros((0, 3))
    pos = np.stack([c.pos_obj for c in contacts])
    nrm = np.stack([c.normal_inward for c in contacts])
    return pos, nrm
