"""Actor-only checkpoint format and stateless local table inference."""

import io
import json
from hashlib import sha256

import torch
from sgs import _native

from .features import encode
from .network import Actor, Architecture
from .observation import View, Visible, events_from_bytes, legacy_skill_view
from .vocab import Vocabulary

PREVIOUS_FORMAT = "sgs-actor-v1"
FORMAT = "sgs-actor-v2"
CATALOGUE = sha256(
    json.dumps(
        [_native.FACES, _native.RANK_FACES, _native.PUBLIC_EVENT_WINDOW], separators=(",", ":")
    ).encode()
).hexdigest()
WORD_KEY = "body.encoder.words.weight"


def migrate_rows(old_rows, new_rows, saved, initial):
    """Move by semantic name, including when a new general shifts all skill rows."""
    if len(saved) != len(old_rows) or saved.shape[1:] != initial.shape[1:]:
        raise ValueError("embedding tensor and vocabulary disagree")
    if old_rows == new_rows:
        return saved
    index = {key: i for i, key in enumerate(new_rows)}
    if (
        len(set(old_rows)) != len(old_rows)
        or not set(old_rows).issubset(index)
        or not old_rows
        or old_rows[0] != "<missing>"
    ):
        raise ValueError("incompatible vocabulary")
    result = initial.clone()
    result[[index[key] for key in old_rows]] = saved.to(result)
    return result


def load_weights(module, weights, rows, vocab, *, legacy=False):
    weights = dict(weights)
    if legacy:
        # Only these new parameters may be absent from a v1 export.
        for key, p in module.named_parameters():
            if key.endswith((".q_gain", ".k_gain")):
                weights.setdefault(key, torch.ones_like(p))
    emb = module.body.encoder.words.weight.detach()
    weights[WORD_KEY] = migrate_rows(rows, vocab.rows, weights[WORD_KEY], emb)
    module.load_state_dict(weights, strict=True)


def actor_package(actor, vocab, *, version, deck, roles, heroes=()):
    cfg = actor.cfg
    return {
        "format": FORMAT,
        "skill_encoding": "source-v1",
        "catalogue": CATALOGUE,
        "version": version,
        "deck": deck,
        "roles": list(roles),
        "heroes": list(heroes),
        "rows": list(vocab.rows),
        "network": dict(width=cfg.width, heads=cfg.heads, layers=cfg.layers)
        | ({"compact": True} if cfg.compact else {})
        | ({"typed_mixers": True} if cfg.typed_mixers else {}),
        "actor": {name: p.detach().to("cpu", copy=True) for name, p in actor.state_dict().items()},
    }


def read_package(source, version=None):
    if isinstance(source, bytes):
        source = io.BytesIO(source)
    pkg = torch.load(source, weights_only=True, map_location="cpu")
    if (
        pkg["format"] not in (FORMAT, PREVIOUS_FORMAT)
        or pkg["catalogue"] != CATALOGUE
        or type(pkg["version"]) is not int
        or not 0 <= pkg["version"] < 10**12
        or pkg["deck"] not in ("standard", "no-muniu")
        or len(pkg["roles"]) != 2
    ):
        raise ValueError("incompatible actor package")
    if version is not None and pkg["version"] != version:
        raise ValueError("published snapshot has changed")
    return pkg


def restore_actor(package, vocab, device="cpu"):
    cfg = Architecture(**package["network"])
    actor = Actor(vocab, cfg)
    legacy = package["format"] == PREVIOUS_FORMAT
    load_weights(actor, package["actor"], package["rows"], vocab, legacy=legacy)
    actor.body.legacy_self_edges = legacy
    if package.get("skill_encoding") not in (None, "source-v1"):
        raise ValueError("incompatible skill encoding")
    actor.legacy_skills = "skill_encoding" not in package
    return actor.eval().requires_grad_(False).to(device)


def use_bf16(device):
    # Older CUDA devices may advertise software emulation. Only enable AMP
    # where native BF16 math is supported.
    return (
        torch.device(device).type == "cuda"
        and torch.cuda.get_device_capability(device)[0] >= 8
        and torch.cuda.is_bf16_supported()
    )


def autocast(device):
    return torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=use_bf16(device))


class TablePolicy:
    view_version = 4
    needs_events = True
    device = "cpu"

    def for_device(self, device):
        # The cached table actor may be serving a manual game concurrently.
        from copy import copy, deepcopy
        if device == self.device:
            return self
        model = copy(self)
        model.actor = deepcopy(self.actor).to(device)
        model.device = device
        return model

    def __init__(self, package):
        self.version = package["version"]
        self.vocab = Vocabulary()
        self.actor = restore_actor(package, self.vocab)
        self.deck = package["deck"]
        self.heroes = tuple(package["heroes"])

    @torch.inference_mode()
    def batch(self, observations, *, estimate=False):
        if self.actor.legacy_skills:
            observations = legacy_skill_view(observations)
        inputs = encode(observations, self.vocab, self.device)
        if estimate:
            logits, v = self.actor(inputs, with_value=True)
            values = self.actor.public_value.expectation(v).clamp(-1, 1).tolist()
        else:
            logits, values = self.actor(inputs), None
        probabilities = logits.softmax(-1).cpu().numpy()
        n = inputs.legal.sum(-1).tolist()
        return [p[:length] for p, length in zip(probabilities, n, strict=True)], values

    def evaluate(self, entities, actions, events, *, estimate=False):
        visible = Visible.stack([View(entities, actions, events_from_bytes(events, 1)[0])])
        probs, values = self.batch(visible, estimate=estimate)
        if values is None:
            return probs[0], None
        value = values[0]
        return probs[0], dict(
            value=value, score=(value + 1) / 2, outcome=[], survival=[], progress=[], belief=[]
        )

    def __call__(self, entities, actions, events):
        return self.evaluate(entities, actions, events)[0]


def load_pair(data, version):
    package = read_package(data, version)
    model = TablePolicy(package)
    return tuple(package["roles"]), (model, model)
