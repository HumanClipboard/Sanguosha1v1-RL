"""Private training state. Inference bundles never include this payload."""

from hashlib import sha256
from pathlib import Path

import torch
from sgs.config import PREVIOUS_RL_SCHEMA, TRAIN_SCHEMA, VIEW_VERSION
from sgs.env import training_engine

from .league import save
from .policy import CATALOGUE, FORMAT, PREVIOUS_FORMAT, load_weights
from .rollout import Collector


def engine_digest(deck):
    return sha256(Path(training_engine(deck).__file__).read_bytes()).hexdigest()


def load_initial(learner, path):
    """Warm start a new run. Old rows migrate by name, new identities start fresh."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    schema = data.get("format")
    legacy = schema in (PREVIOUS_RL_SCHEMA, PREVIOUS_FORMAT)
    if data.get("catalogue") != CATALOGUE or (not legacy and schema not in (TRAIN_SCHEMA, FORMAT)):
        raise ValueError("warm start requires a compatible sgs checkpoint or actor")
    load_weights(learner.actor, data["actor"], data["rows"], learner.vocab, legacy=legacy)
    if schema in (TRAIN_SCHEMA, PREVIOUS_RL_SCHEMA):
        load_weights(learner.critic, data["critic"], data["rows"], learner.critic_vocab, legacy=legacy)
        learner.aux.load_state_dict(data["aux"])


def optimizer_names(learner):
    names = {
        id(p): f"{module}.{key}"
        for module in ("actor", "aux", "critic")
        for key, p in getattr(learner, module).named_parameters()
    }
    return tuple(
        [[names[id(p)] for p in group["params"]] for group in opt.param_groups]
        for opt in (learner.actor_opt, learner.critic_opt)
    )


def commit(path, learner, league, collector, progress):
    cuda = learner.device.type == "cuda"
    data = dict(
        format=TRAIN_SCHEMA,
        view=VIEW_VERSION,
        catalogue=CATALOGUE,
        engine=engine_digest(learner.cfg.deck),
        config=learner.cfg.model_dump(mode="json"),
        actor=learner.actor.state_dict(),
        rows=learner.vocab.rows,
        critic=learner.critic.state_dict(),
        aux=learner.aux.state_dict(),
        optimizer_names=optimizer_names(learner),
        actor_opt=learner.actor_opt.state_dict(),
        critic_opt=learner.critic_opt.state_dict(),
        league=league.state_dict(),
        collector=collector.state_dict(),
        progress=progress,
        random=collector.rng.getstate(),
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state(learner.device) if cuda else None,
    )
    save(path, data)
    league.committed()


def restore(path, learner, league, rng):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (
        state["format"] != TRAIN_SCHEMA
        or state["view"] != VIEW_VERSION
        or state["catalogue"] != CATALOGUE
        or state["rows"] != learner.vocab.rows
        or state["engine"] != engine_digest(learner.cfg.deck)
        or state["config"] != learner.cfg.model_dump(mode="json")
        or state["optimizer_names"] != optimizer_names(learner)
    ):
        raise ValueError("续训需要相同的引擎、词表和配置。扩展词表请使用 --warm-start 新建实验")
    learner.actor.load_state_dict(state["actor"])
    learner.critic.load_state_dict(state["critic"])
    learner.aux.load_state_dict(state["aux"])
    learner.actor_opt.load_state_dict(state["actor_opt"])
    learner.critic_opt.load_state_dict(state["critic_opt"])
    league.restore(state["league"])
    rng.setstate(state["random"])
    torch.set_rng_state(state["torch_rng"])
    if learner.device.type == "cuda" and state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"], learner.device)
    progress = state["progress"]
    collector = Collector(learner, league, rng, progress["course"]["hp"], saved=state["collector"])
    return collector, progress
