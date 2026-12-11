"""Environment and reward configuration.

Single source of truth: the same objects are used in training, evaluation and the demo.
Training writes them to checkpoints/<run>/config.json and the demo rebuilds them from that file,
so a model always runs in exactly the conditions it was trained in.
"""
from dataclasses import asdict, dataclass, fields

# Bump when the observation layout changes (old models will refuse to load).
OBS_VERSION = 2
CHECKPOINT_FORMAT = 2

# features of one neighbor: dx, dy, ally, prey, predator
# The demo plays one simulation step per tick: a game of episode_length steps lasts
# at most episode_length * DEMO_TICK_SECONDS seconds (400 steps = 13.3 s).
DEMO_TICK_SECONDS = 1 / 30

NEIGHBOR_FEATURES = 5
# walls(4) + population shares(3) + counts within vision(3)
# + radar to the nearest prey(3) + radar to the nearest predator(3) + time(1)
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
    # How deep two allies (same faction) may overlap, as a share of the agent diameter. Deeper
    # overlaps are pushed apart, so a faction no longer collapses into one ball. 1.0 = no pushing
    # (rps-evo-1..5); 0.35 = soft balls that may sink 35 % into each other.
    ally_max_overlap: float = 1.0

    @property
    def num_agents(self) -> int:
        return self.agents_per_type * 3

    @property
    def obs_dim(self) -> int:
        return self.vision_k * NEIGHBOR_FEATURES + GLOBAL_FEATURES

    @property
    def radar_offset(self) -> int:
        """Index of the radar in the observation: [prey dx, dy, exists, predator dx, dy, exists]."""
        return self.vision_k * NEIGHBOR_FEATURES + 10

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "EnvConfig":
        return cls(**_known(cls, data))


@dataclass(frozen=True)
class RewardConfig:
    # core signals
    convert_bonus: float = 1.0       # for converting an opponent
    converted_penalty: float = 1.0   # for being converted
    draw_penalty: float = 1.0        # time ran out without a winner
    # potential-based shaping: phi = -w_prey * d_prey + w_pred * min(d_predator, danger_radius)
    shaping_coef: float = 1.0
    prey_weight: float = 1.0
    predator_weight: float = 1.0
    danger_radius: float = 2.5       # fleeing only pays off when the predator is close
    gamma: float = 0.99              # must equal the PPO gamma
    # penalties for avoiding the game. They must be SMALL: a conversion happens a few times per
    # 100 steps and a per-step penalty quickly outweighs it. With 0.02 for standing still the model
    # learned "move at any cost" and ran into predators (K/D ~0.6, worse than random).
    wall_margin: float = 1.0
    wall_penalty: float = 0.003
    corner_penalty: float = 0.005    # extra, when the agent touches two walls at once
    stagnation_alpha: float = 0.05   # moving-average memory of the position (~20 steps)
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
        raise ValueError(f"Unknown {cls.__name__} fields: {sorted(unknown)}")
    return {k: v for k, v in data.items() if k in names}
