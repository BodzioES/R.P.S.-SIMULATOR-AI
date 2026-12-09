"""Polityka symetryczna: ten sam ruch niezaleznie od obrotu / odbicia planszy.

Plansza jest kwadratowa, wiec 8 przeksztalcen (obroty o 90 stopni i odbicia) daje identyczna gre.
Siec widzi jednak swoja pozycje wzgledem scian i potrafi wyuczyc sie schematu przypietego do
konkretnego miejsca: rps-evo-2 konczyl 91% gier w jednej cwiartce, rps-evo-3 65% w innej.

symmetrize() liczy ruch dla wszystkich 8 przeksztalconych wersji obserwacji, kazdy odwraca
z powrotem do ukladu planszy i usrednia. Wynik jest z definicji ekwiwariantny: obrocona sytuacja
daje obrocony ruch, wiec polityka nie moze miec ulubionego rogu ani cwiartki.

Przeksztalcenie g = (swap, sx, sy): najpierw opcjonalna zamiana osi x <-> y, potem znaki osi.
Dziala na wektory (dx, dy) sasiadow i radaru oraz permutuje 4 odleglosci od scian.
"""
import functools
import itertools

import torch

from ..config import GLOBAL_FEATURES, NEIGHBOR_FEATURES

TRANSFORMS = [(swap, sx, sy) for swap, sx, sy in itertools.product((False, True), (1.0, -1.0), (1.0, -1.0))]


def _layout(obs_dim: int):
    k = (obs_dim - GLOBAL_FEATURES) // NEIGHBOR_FEATURES
    assert k * NEIGHBOR_FEATURES + GLOBAL_FEATURES == obs_dim, f"nieznany uklad obserwacji ({obs_dim})"
    walls = k * NEIGHBOR_FEATURES
    radar = walls + 10
    vec_x = [i * NEIGHBOR_FEATURES for i in range(k)] + [radar, radar + 3]  # indeksy dx wszystkich wektorow
    return walls, vec_x


@functools.lru_cache(maxsize=None)
def _signed_perm(obs_dim: int, swap: bool, sx: float, sy: float):
    """Przeksztalcenie obserwacji to permutacja ze zmiana znakow: out[j] = sign[j] * obs[perm[j]]."""
    walls, vec_x = _layout(obs_dim)
    perm, sign = list(range(obs_dim)), [1.0] * obs_dim
    for ix in vec_x:
        iy = ix + 1
        perm[ix], perm[iy] = (iy, ix) if swap else (ix, iy)
        sign[ix], sign[iy] = sx, sy
    # sciany: [x, y, b-x, b-y] / b -> dolne (lo) i gorne (hi) odleglosci na os
    lo, hi = [walls, walls + 1], [walls + 2, walls + 3]
    if swap:
        lo, hi = lo[::-1], hi[::-1]
    for axis, s_ in enumerate((sx, sy)):
        if s_ < 0:
            lo[axis], hi[axis] = hi[axis], lo[axis]
    perm[walls:walls + 4] = lo + hi
    return perm, sign


@functools.lru_cache(maxsize=None)
def _tables(obs_dim: int, device: str):
    perms, signs = zip(*(_signed_perm(obs_dim, *g) for g in TRANSFORMS))
    act_sign = [[sx, sy] for _, sx, sy in TRANSFORMS]
    act_perm = [[1, 0] if swap else [0, 1] for swap, _, _ in TRANSFORMS]
    return (torch.tensor(perms, device=device), torch.tensor(signs, device=device),
            torch.tensor(act_perm, device=device), torch.tensor(act_sign, device=device))


def _vec(v, swap, sx, sy):
    """v (..., 2): zamiana osi, potem znaki (przeksztalcenie wektora na planszy)."""
    if swap:
        v = v.flip(-1)
    return v * v.new_tensor([sx, sy])


def transform_obs(obs, swap: bool, sx: float, sy: float):
    """Obserwacja (..., D) agenta na planszy przeksztalconej przez g."""
    perm, sign = _signed_perm(obs.shape[-1], swap, sx, sy)
    return obs[..., perm] * obs.new_tensor(sign)


def symmetrize(act_batched, obs):
    """act_batched: (B, 8, D) -> (B, 8, 2). obs (..., D) -> usredniony ruch (..., 2).

    Kierunek = srednia z 8 ruchow (po odwroceniu przeksztalcen), dlugosc = srednia ich dlugosci,
    zeby usrednianie roznych kierunkow nie spowalnialo agentow.
    """
    lead, obs = obs.shape[:-1], obs.reshape(-1, obs.shape[-1])
    perms, signs, act_perm, act_sign = _tables(obs.shape[-1], str(obs.device))
    acts = act_batched(obs[:, perms] * signs).float().clamp(-1.0, 1.0)  # (B, 8, 2), jak w srodowisku
    acts = acts / acts.norm(dim=-1, keepdim=True).clamp(min=1.0)
    # odwrotnosc g: najpierw znaki, potem zamiana osi
    acts = (acts * act_sign).gather(-1, act_perm.expand(acts.shape[0], -1, -1))
    mean = acts.mean(1)
    speed = acts.norm(dim=-1).mean(1)
    out = mean / mean.norm(dim=-1, keepdim=True).clamp(min=1e-6) * speed[..., None]
    return out.reshape(*lead, 2)
