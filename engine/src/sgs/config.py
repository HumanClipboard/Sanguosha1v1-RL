"""Shared by the training CLI and the web control process. Never imports torch."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

from .heroes import Hero, LEGACY_HERO, fixed_rival

LEGACY_SCHEMA = "combat-search-3"
PREVIOUS_SCHEMA = "terminal-ppo-5"
LEGACY_TRAIN_SCHEMA = "terminal-ppo-6"
SCHEMA = "combat-search-4"
PREVIOUS_RL_SCHEMA = "sgs-ppo-pfsp-1"
TRAIN_SCHEMA = "sgs-ppo-pfsp-2"
VIEW_VERSION = 4
AUX_NAMES = ("turn", "hand", "response", "hp", "rival_hand", "outcome")
TERMINAL_WEIGHT = 16
DUEL_TURN_LIMIT = 10_000
DUEL_DECISION_LIMIT = 100_000
INVALID_EVAL_LIMIT = 2
DUEL_ANCHOR_MAX_AGE = 500
DUEL_ANCHOR_BOTH = .80
DUEL_ANCHOR_EITHER = .95

# Compact runs without typed_mixers have a single shared mixer. Keep both
# layout flags opt-in when decoding a saved experiment or policy.
COMPACT_ARCH = dict(width=128, layers=4, heads=4, critic_layers=3, compact=True)
TYPED_ARCH = dict(**COMPACT_ARCH, typed_mixers=True)
COMPACT_TRAINING = dict(tables=1024, batch=2048, lr=.00022)


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)
    hero: Hero = LEGACY_HERO
    rival: Hero | None = None
    hero_pool: tuple[Hero, ...] = ()
    deck: Literal["standard", "no-muniu"] = "no-muniu"
    seed: int = Field(12150410, ge=0, lt=2**31)
    hours: float = Field(24, gt=0, le=168)
    levels: tuple[int, ...] = (8, 16, 24, 40, 64, 100, 160, 250, 400, 640, 1000, 1600, 2500, 4000, 6400, 10000)
    promote: float = Field(.60, gt=0, le=1)
    demote: float = Field(.20, ge=0, lt=1)
    demote_after: int = Field(2, ge=1, le=20)
    eval_pairs: int = Field(256, ge=1, le=256)
    eval_every: int = Field(50, ge=1, le=5000)
    anchor_threshold: float = Field(.65, ge=.5, le=1)
    anchor_streak: int = Field(2, ge=0, le=100)
    tables: int = Field(512, ge=4, le=1024, multiple_of=4)
    budget: int = Field(49152, ge=16, le=65536)
    batch: int = Field(1024, ge=4, le=4096)
    epochs: int = Field(2, ge=1, le=6)
    algorithm: Literal["staged", "ppo", "search"] = "ppo"
    ppo_clip: float = Field(.2, gt=0, le=.5)
    group_alpha: float = Field(0., ge=0, le=1)
    group_ramp: int = Field(0, ge=0, le=10000)
    entropy_coef: float = Field(.01, ge=0, le=.1)
    entropy_inner: float = Field(.05, ge=0, le=1)
    entropy_final_ratio: float = Field(.25, ge=0, le=1)
    belief_weight: float = Field(.02, ge=0, le=.1)
    plateau_evals: int = Field(3, ge=1, le=50)
    aux_weight: float = Field(.02, ge=0, le=.1)
    replay_rounds: int = Field(16, ge=0, le=32)
    teacher_worlds: int = Field(8, ge=4, le=8, multiple_of=2)
    teacher_ms: int = Field(650, ge=50, le=5000)
    search_fraction: float = Field(.005, gt=0, le=1)
    distill_weight: float = Field(.1, gt=0, le=2)
    worlds: int = Field(2, ge=1, le=8)
    beta: float = Field(10., gt=0, le=50)
    lr: float = Field(.00015, ge=1e-6, le=.003)
    critic_lr: float | None = Field(None, ge=1e-6, le=.01)
    public_weight: float = Field(.25, ge=0, le=1)
    gamma: float = Field(.995, gt=0, le=1)
    clip: float = Field(.2, ge=.01, le=.5)
    lam: float = Field(.95, gt=0, le=1)
    grad_norm: float = Field(1., gt=0, le=5)
    freeze_every: int = Field(8, ge=1, le=1000)
    history: float = Field(.2, ge=0, le=.9)
    pool_size: int = Field(40, ge=8, le=50)
    width: Literal[64, 128, 192, 256] = 192
    layers: int = Field(6, ge=2, le=8)
    heads: Literal[4, 6, 8] = 6
    critic_layers: Literal[3, 4] = 4
    compact: bool = False
    typed_mixers: bool = False
    deck_encoder: Literal["classic", "multi"] = "classic"

    @model_serializer(mode="wrap")
    def serialize_settings(self, handler):
        # Preserve exact pre-encoder checkpoint and inference configs.
        data = handler(self)
        if not self.compact:
            data.pop("compact", None)
        if not self.typed_mixers:
            data.pop("typed_mixers", None)
        if self.deck_encoder == "classic":
            data.pop("deck_encoder", None)
        if not self.group_alpha:
            data.pop("group_alpha", None)
            data.pop("group_ramp", None)
        return data

    def group_at(self, version, start):
        """Coefficient of the *saved policy* at version, fixed over its rollout and PPO."""
        if version < start:
            return 0.
        fraction = min(1., (version - start) / self.group_ramp) if self.group_ramp else 1.
        return self.group_alpha * fraction

    @classmethod
    def archived(cls, data):
        # Existing v3 runs predate PPO. Never silently switch them on resume.
        previous = dict(algorithm="search", deck="standard", replay_rounds=0, pool_size=8, freeze_every=16,
                        width=128, layers=4, heads=4, budget=8192,
                        batch=512, lr=.0003, history=.25)
        return cls.model_validate(previous | data)

    def policy_config(self):
        # Training-only supervision and exploration controls stay on the server.
        return self.model_dump(exclude={"algorithm", "ppo_clip", "entropy_coef", "group_ramp",
                                        "entropy_inner", "entropy_final_ratio", "belief_weight",
                                        "plateau_evals", "search_fraction", "distill_weight",
                                        "aux_weight", "teacher_worlds", "teacher_ms", "replay_rounds",
                                        "pool_size", "critic_layers", "critic_lr", "gamma", "public_weight",
                                        "anchor_threshold", "anchor_streak"})

    def validate_training(self):
        # Archived configurations can be displayed even when their training
        # algorithm is no longer available.
        if self.algorithm != "ppo" or self.group_alpha or self.deck_encoder != "classic":
            raise ValueError("V1.2 只支持 PPO、归一化熵和固定点数槽编码，请关闭旧搜索、分层和多层牌组查询选项")
        if self.pool_size > 40:
            raise ValueError("V1.2 的历史策略池最多保留 40 个版本")

    @model_validator(mode="before")
    @classmethod
    def fixed_duel(cls, data):
        if isinstance(data, dict) and isinstance(pool := data.get("hero_pool"), (tuple, list)) and pool:
            data = {"hero": pool[0], "rival": pool[-1], **data}
        return fixed_rival(data, "levels")

    @model_validator(mode="after")
    def validate_schedule(self):
        if self.width % self.heads:
            raise ValueError("隐藏维度必须能整除注意力头数")
        if self.hero_pool and (len(set(self.hero_pool)) != len(self.hero_pool)
                               or self.hero not in self.hero_pool or self.rival not in self.hero_pool):
            raise ValueError("统一训练武将池必须去重并包含评测双方")
        if self.group_ramp and not self.group_alpha:
            raise ValueError("分层过渡需要大于零的目标系数")
        if self.deck_encoder == "multi" and (self.layers != 6 or self.deck != "no-muniu"):
            raise ValueError("多层牌组查询适配 6 层主干和 160 张牌库")
        if len(self.levels) > 1 and self.demote >= self.promote:
            raise ValueError("降档胜率必须低于晋级胜率，设为 0 可关闭降档")
        if not 1 <= len(self.levels) <= 64 or self.levels != tuple(sorted(set(self.levels))):
            raise ValueError("体力档位必须严格递增，最多 64 档")
        if self.levels[0] < 1 or self.levels[-1] > 10000:
            raise ValueError("白板体力范围为 1 到 10000")
        if self.budget < 4 * self.tables:
            raise ValueError("每轮决策数至少是牌桌数的 4 倍")
        return self
