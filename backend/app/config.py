"""Konfiguracja srodowiska i nagrod.

Jedno zrodlo prawdy: te same obiekty sa uzywane w treningu, ewaluacji i w demo.
Trening zapisuje je do checkpoints/<run>/config.json, a demo odtwarza je z tego pliku,
wiec model zawsze dziala w dokladnie takich warunkach, w jakich byl trenowany.
"""
from dataclasses import asdict, dataclass, fields

# Zmien, gdy zmieni sie uklad wektora obserwacji (stare modele przestana sie ladowac).
OBS_VERSION = 2
CHECKPOINT_FORMAT = 2

# cechy jednego sasiada: dx, dy, sojusznik, ofiara, drapieznik
NEIGHBOR_FEATURES = 5
# sciany(4) + udzialy populacji(3) + liczebnosc w zasiegu wzroku(3)
# + radar do najblizszej ofiary(3) + radar do najblizszego drapieznika(3) + czas(1)
GLOBAL_FEATURES = 17


@dataclass(frozen=True)
class EnvConfig:
    board_size: float = 16.0
    agents_per_type: int = 10
    episode_length: int = 400
    speed: float = 0.5
    agent_radius: float = 0.5
    vision_radius: float = 6.0
    vision_k: int = 8

    @property
    def num_agents(self) -> int:
        return self.agents_per_type * 3

    @property
    def obs_dim(self) -> int:
        return self.vision_k * NEIGHBOR_FEATURES + GLOBAL_FEATURES

    @property
    def radar_offset(self) -> int:
        """Indeks radaru w obserwacji: [ofiara dx, dy, jest, drapieznik dx, dy, jest]."""
        return self.vision_k * NEIGHBOR_FEATURES + 10

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "EnvConfig":
        return cls(**_known(cls, data))


@dataclass(frozen=True)
class RewardConfig:
    # podstawowe sygnaly
    convert_bonus: float = 1.0       # za przejecie przeciwnika
    converted_penalty: float = 1.0   # za bycie przejetym
    draw_penalty: float = 1.0        # koniec czasu bez zwyciezcy
    # shaping potencjalowy: phi = -w_prey * d_ofiary + w_pred * min(d_drapieznika, strefa_zagrozenia)
    shaping_coef: float = 1.0
    prey_weight: float = 1.0
    predator_weight: float = 1.0
    danger_radius: float = 2.5       # ucieczka oplaca sie tylko, gdy drapieznik jest blisko
    gamma: float = 0.99              # musi byc rowne gamma z PPO
    # kary za unikanie gry. Musza byc MALE: przejecie zdarza sie kilka razy na 100 krokow,
    # a kara placona co krok szybko je przewaza. Przy 0.02 za bezruch model uczyl sie
    # "ruszaj sie za wszelka cene" i wpadal na drapieznikow (K/D ~0.6, gorzej niz losowy).
    wall_margin: float = 1.0
    wall_penalty: float = 0.003
    corner_penalty: float = 0.005    # dodatkowo, gdy agent jest przy dwoch scianach naraz
    stagnation_alpha: float = 0.05   # pamiec srednia pozycji (~20 krokow)
    stagnation_radius: float = 1.0
    stagnation_penalty: float = 0.002

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "RewardConfig":
        return cls(**_known(cls, data))


def _known(cls, data: dict) -> dict:
    names = {f.name for f in fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ValueError(f"Nieznane pola {cls.__name__}: {sorted(unknown)}")
    return {k: v for k, v in data.items() if k in names}
