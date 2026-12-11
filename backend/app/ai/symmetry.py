"""Symmetric policy: the same move regardless of how the board is rotated or reflected.

The board is square, so its 8 symmetries (rotations by 90 degrees and reflections) give an
identical game. The network, however, sees its position relative to the walls and can learn a
schema pinned to one place: rps-evo-2 ended 91% of its games in one quadrant, rps-evo-3 65% in
another.

symmetrize() computes the move for all 8 transformed versions of the observation, maps each one
back to the board frame and averages them. The result is equivariant by construction: a rotated
situation gives a rotated move, so the policy cannot have a favorite corner or quadrant.

A transform g = (swap, sx, sy): first an optional x <-> y swap, then the axis signs. It acts on the
(dx, dy) vectors of the neighbors and the radar and permutes the 4 wall distances.

Persona (app/ai/model.py): the persona_dim numbers appended after the observation do not change,
except the first one ("handedness"), which flips sign under mirror reflections (det(g) = -1).
Without it a mirror-symmetric policy could not tell "flank from the left" from "from the right".
"""
import functools
import itertools

import torch

from ..config import GLOBAL_FEATURES, NEIGHBOR_FEATURES

TRANSFORMS = [(swap, sx, sy) for swap, sx, sy in itertools.product((False, True), (1.0, -1.0), (1.0, -1.0))]


def _layout(obs_dim: int):
    k = (obs_dim - GLOBAL_FEATURES) // NEIGHBOR_FEATURES
    assert k * NEIGHBOR_FEATURES + GLOBAL_FEATURES == obs_dim, f"unknown observation layout ({obs_dim})"
    walls = k * NEIGHBOR_FEATURES
    radar = walls + 10
    vec_x = [i * NEIGHBOR_FEATURES for i in range(k)] + [radar, radar + 3]  # dx indices of all vectors
    return walls, vec_x


def _det(swap, sx, sy):
    return (-1.0 if swap else 1.0) * sx * sy  # -1 = mirror reflection, +1 = rotation


@functools.lru_cache(maxsize=None)
def _signed_perm(obs_dim: int, swap: bool, sx: float, sy: float, persona_dim: int = 0):
    """A transform of the observation (+ persona) is a signed permutation: out[j] = sign[j] * obs[perm[j]].
    obs_dim includes the persona_dim persona numbers at the end."""
    walls, vec_x = _layout(obs_dim - persona_dim)
    perm, sign = list(range(obs_dim)), [1.0] * obs_dim
    if persona_dim:
        sign[obs_dim - persona_dim] = _det(swap, sx, sy)  # handedness
    for ix in vec_x:
        iy = ix + 1
        perm[ix], perm[iy] = (iy, ix) if swap else (ix, iy)
        sign[ix], sign[iy] = sx, sy
    # walls: [x, y, b-x, b-y] / b -> lower (lo) and upper (hi) distance per axis
    lo, hi = [walls, walls + 1], [walls + 2, walls + 3]
    if swap:
        lo, hi = lo[::-1], hi[::-1]
    for axis, s_ in enumerate((sx, sy)):
        if s_ < 0:
            lo[axis], hi[axis] = hi[axis], lo[axis]
    perm[walls:walls + 4] = lo + hi
    return perm, sign


@functools.lru_cache(maxsize=None)
def _tables(obs_dim: int, device: str, persona_dim: int = 0):
    perms, signs = zip(*(_signed_perm(obs_dim, *g, persona_dim) for g in TRANSFORMS))
    act_sign = [[sx, sy] for _, sx, sy in TRANSFORMS]
    act_perm = [[1, 0] if swap else [0, 1] for swap, _, _ in TRANSFORMS]
    return (torch.tensor(perms, device=device), torch.tensor(signs, device=device),
            torch.tensor(act_perm, device=device), torch.tensor(act_sign, device=device))


def _vec(v, swap, sx, sy):
    """v (..., 2): axis swap, then signs (transforms a vector on the board)."""
    if swap:
        v = v.flip(-1)
    return v * v.new_tensor([sx, sy])


def transform_obs(obs, swap: bool, sx: float, sy: float, persona_dim: int = 0):
    """Observation (..., D) of an agent on the board transformed by g."""
    perm, sign = _signed_perm(obs.shape[-1], swap, sx, sy, persona_dim)
    return obs[..., perm] * obs.new_tensor(sign)


def symmetrize(act_batched, obs, persona_dim: int = 0):
    """act_batched: (B, 8, D) -> (B, 8, 2). obs (..., D) -> averaged move (..., 2).
    obs may end with persona_dim persona numbers (app/ai/model.py).

    Direction = mean of the 8 moves (after undoing the transforms), length = mean of their lengths,
    so that averaging different directions does not slow the agents down.
    """
    lead, obs = obs.shape[:-1], obs.reshape(-1, obs.shape[-1])
    perms, signs, act_perm, act_sign = _tables(obs.shape[-1], str(obs.device), persona_dim)
    acts = act_batched(obs[:, perms] * signs).float().clamp(-1.0, 1.0)  # (B, 8, 2), as in the environment
    acts = acts / acts.norm(dim=-1, keepdim=True).clamp(min=1.0)
    # inverse of g: signs first, then the axis swap
    acts = (acts * act_sign).gather(-1, act_perm.expand(acts.shape[0], -1, -1))
    mean = acts.mean(1)
    speed = acts.norm(dim=-1).mean(1)
    out = mean / mean.norm(dim=-1, keepdim=True).clamp(min=1e-6) * speed[..., None]
    return out.reshape(*lead, 2)
