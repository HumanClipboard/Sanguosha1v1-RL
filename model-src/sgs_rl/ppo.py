"""On-policy PPO with separate optimizers and memory-bounded gradient accumulation."""

import math
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .device_features import DeviceFeatures
from .features import VALUE, encode, tensor
from .network import Actor, Architecture
from .observation import GROUPS, MAX_BATCH, Visible, pad
from .policy import autocast, use_bf16
from .supervision import GROUP_MAP, Auxiliary, Critic, distill, distribution_loss, encode_private
from .vocab import Vocabulary


def entropy_coefficient(cfg, progress):
    progress = min(1.0, max(0.0, progress))
    cosine = (1 + math.cos(math.pi * progress)) * 0.5
    return cfg.entropy_coef * (cfg.entropy_final_ratio + (1 - cfg.entropy_final_ratio) * cosine)


def policy_objective(logits, legal, choices, old_logp, advantage, clip):
    logp = logits.float().log_softmax(-1)
    log_ratio = logp.gather(1, choices[:, None]).squeeze(1) - old_logp
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1 - clip, 1 + clip)
    loss = -torch.minimum(ratio * advantage, clipped * advantage)
    entropy = -(logp.exp() * logp).sum(1) / legal.sum(1).float().clamp_min(2).log()
    approx_kl = (ratio - 1) - log_ratio
    clipped_frac = ((ratio - 1).abs() > clip).float()
    return loss, entropy, approx_kl, clipped_frac


def architecture(cfg):
    return Architecture(cfg.width, cfg.layers, cfg.heads, cfg.critic_layers, cfg.compact, cfg.typed_mixers)


def optimizer_groups(*networks):
    """Only decay fully connected weights. The 2-D relation table is a bias."""
    linear = {id(layer.weight) for net in networks for layer in net.modules() if isinstance(layer, nn.Linear)}
    params = [p for net in networks for p in net.parameters()]
    return [
        dict(params=[p for p in params if id(p) in linear], weight_decay=0.01),
        dict(params=[p for p in params if id(p) not in linear], weight_decay=0.0),
    ]


def in_order(parts, prepare, executor, depth=1):
    """Bound the CPU preparation queue. Keep shuffling and consumption on the main thread."""
    pending = deque()
    for idx in parts:
        if executor is None:
            yield idx, prepare(idx)
            continue
        pending.append((idx, executor.submit(prepare, idx)))
        if len(pending) > depth:
            previous, future = pending.popleft()
            yield previous, future.result()
    for previous, future in pending:
        yield previous, future.result()


def micro_batches(indices, samples, cap):
    """Keep attention memory roughly bounded even for unusually large hands."""
    start = 0
    while start < len(indices):
        end = min(start + cap, len(indices))
        while end > start + 1:
            group = [samples[i] for i in indices[start:end]]
            extent = (
                40
                + max(len(d.view.entities) for d in group)
                + max(len(d.hidden) for d in group)
                + max(len(d.view.actions) for d in group)
            )
            if len(group) * extent**2 <= cap * 144**2:
                break
            end = start + len(group) // 2
        yield indices[start:end]
        start = end


def training_parts(order, samples, batch_size, cap, compact, lengths=None):
    """Keep prefetch alive across optimizer steps. Do not mix their gradients."""
    n = len(order)
    start = 0
    while start < n:
        size = min(n - start, batch_size)
        # PPO gets a slightly variable number of samples. Avoid giving a tiny
        # remainder a full optimizer step with a much noisier gradient.
        if compact and size < n - start < size * 1.5:
            size = (n - start + 1) // 2
        batch = order[start : start + size]
        if lengths is not None and size > cap:
            # Sort a slice only. The next epoch must shuffle the original permutation.
            batch.sort(key=lengths.__getitem__)
        for idx in micro_batches(batch, samples, cap):
            yield batch, idx
        start += size


METRICS = (
    "policy_loss",
    "entropy",
    "kl",
    "policy_clip_fraction",
    "value_loss",
    "public_loss",
    "belief_loss",
    "dynamic_loss",
    "aux_hp_ce",
    "aux_response_ce",
    "aux_turn_ce",
    "mean_value",
)


class Learner:
    def __init__(self, cfg, device, *, micro_batch=None, prefetch=None):
        self.cfg = cfg
        self.device = torch.device(device)
        self.vocab = Vocabulary()
        self.critic_vocab = Vocabulary()
        arch = architecture(cfg)
        self.actor = Actor(self.vocab, arch).to(device)
        self.aux = Auxiliary(arch.width).to(device)
        self.critic = Critic(self.critic_vocab, arch).to(device)
        self.public_params = [*self.actor.parameters(), *self.aux.parameters()]
        self.critic_params = list(self.critic.parameters())
        cuda = self.device.type == "cuda"
        self.inference_batch = MAX_BATCH
        self.opponent_cache_size = 4
        self.rollout_workers = 0
        self.opponent_ipc_min = 1
        self.sort_micro_batches = False
        self.rollout_pipeline = False
        self.prefetch_workers = 1
        self.device_features = DeviceFeatures(self.vocab, device) if cuda and cfg.typed_mixers else None
        self.belief_projection = (
            torch.as_tensor(GROUP_MAP, device=device, dtype=torch.float32) if self.device_features else None
        )
        self.actor_opt = torch.optim.AdamW(
            optimizer_groups(self.actor, self.aux), lr=cfg.lr, eps=1e-5, fused=cuda
        )
        self.critic_opt = torch.optim.AdamW(
            optimizer_groups(self.critic), lr=cfg.critic_lr or cfg.lr * 1.3, eps=1e-5, fused=cuda
        )
        default = 32
        if cuda:
            free = torch.cuda.mem_get_info(self.device)[0] / 2**30
            default = 128 if free >= 14 else (64 if free >= 7 else 16)
            if free >= 18 and use_bf16(self.device):
                default = 1024 if cfg.compact and cfg.width <= 128 else 256
                if cfg.compact and cfg.width <= 128:
                    self.inference_batch = 1024
                    # A full 40-policy pool at 128d is about 390 MiB. Multiple
                    # versions can be pinned across turns of the same rollout.
                    self.opponent_cache_size = min(40, cfg.pool_size)
                    if cfg.typed_mixers:
                        self.rollout_workers = 4
                        self.rollout_pipeline = True
                        self.prefetch_workers = 2
        self.micro_batch = min(cfg.batch, micro_batch or default)
        self.prefetch = cuda if prefetch is None else prefetch
        self.encoding = {}

    def compile_ppo(self):
        """Compile only the dense training path. Keep modules and state_dict keys intact."""
        for body in (self.actor.body, self.critic.body):
            # Strict fullgraph turns a Dynamo cache miss at the limit into a fatal
            # exception. Allow Dynamo to run eagerly when it cannot cache more shapes.
            body.compiled_attend = torch.compile(body._attend, dynamic=True, fullgraph=False)

    def _compile_budget(self):
        if self.device.type == "cuda" and self.actor.body.compiled_attend is not None:
            from torch._dynamo import config

            # Actor and critic share the same code object. Keep some room for
            # length/alignment variants, without changing other workloads or overrides.
            if getattr(config, "cache_size_limit", None) == 8:
                return config.patch(cache_size_limit=32)
        return nullcontext()

    @torch.no_grad()
    def predict_scores(self, visible, hidden):
        """Score the whole cohort without consuming the sampling RNG."""
        tokens = encode(visible, self.vocab, self.device, device_features=self.device_features)
        extra = encode_private(hidden, self.critic_vocab, self.device)
        with autocast(self.device):
            logits = self.actor(tokens)
            value = self.critic.value.expectation(self.critic(tokens, extra))
        return logits.log_softmax(-1), value

    @staticmethod
    def sample_scores(logp, value):
        choice = torch.multinomial(logp.exp(), 1)
        selected = logp.gather(1, choice)
        return torch.cat([choice.float(), selected, value[:, None]], 1)

    def predict_tensor(self, visible, hidden):
        return self.sample_scores(*self.predict_scores(visible, hidden))

    def predict(self, visible, hidden):
        return self.predict_tensor(visible, hidden).cpu().numpy()

    @torch.no_grad()
    def bootstrap(self, visible, hidden):
        tokens = encode(visible, self.critic_vocab, self.device, device_features=self.device_features)
        extra = encode_private(hidden, self.critic_vocab, self.device)
        with autocast(self.device):
            return self.critic.value.expectation(self.critic(tokens, extra)).cpu().tolist()

    def _prepare(self, group):
        start = perf_counter()
        device = "cpu" if self.prefetch else self.device
        visible = Visible.stack([d.view for d in group])
        tokens = encode(visible, self.vocab, device)
        hidden = encode_private(pad([d.hidden for d in group], 16), self.critic_vocab, device)
        if self.prefetch and self.device.type == "cuda":
            tokens = tokens.map_tensors(torch.Tensor.pin_memory)
            hidden = hidden.map_tensors(torch.Tensor.pin_memory)
        return tokens, hidden, perf_counter() - start

    def _targets(self, samples, adv):
        """Upload immutable labels once per rollout. Shuffle only their row numbers."""

        def data(values, dtype=np.float32):
            return tensor(np.asarray(values, dtype=dtype), self.device)

        returns = data([d.target for d in samples])
        outcomes = data([d.outcome if d.outcome is not None else 0 for d in samples])
        return (
            data([d.action for d in samples], np.int64),
            data([d.old_logp for d in samples]),
            self.critic.value.targets(returns),
            data([d.belief for d in samples], np.int64),
            data([d.prior for d in samples]),
            data([d.dynamics for d in samples], np.int64),
            data([d.outcome is not None for d in samples], np.bool_),
            self.actor.public_value.targets(outcomes),
            data(adv),
        )

    def _backward(self, labels_batch, logical_size, coefficient, tokens, hidden):
        if self.prefetch and self.device.type == "cuda":

            def upload(t):
                return t.to(self.device, non_blocking=True)

            tokens = tokens.map_tensors(upload)
            hidden = hidden.map_tensors(upload)
        choices, old_logp, target, labels, prior, dynamic, observed, actual, normalized_adv = labels_batch
        # Release the entire critic graph before building the actor graph.
        with autocast(self.device):
            teacher = self.critic(tokens, hidden)
        value_loss = distribution_loss(teacher, target)
        (value_loss.sum() / logical_size).backward()
        with autocast(self.device):
            x = self.actor.body(tokens)
            logits = self.actor.policy(x, tokens)
            public = self.actor.public_value(x[:, VALUE])
            belief, dynamic_loss, parts, nll, uncertain = self.aux.losses(
                x, choices, tokens.legal.shape[1], prior, labels, dynamic
            )
        policy, entropy, kl, clipped = policy_objective(
            logits, tokens.legal, choices, old_logp, normalized_adv, self.cfg.ppo_clip
        )
        public_loss = distill(public, teacher, actual, observed)
        loss = (
            policy
            - coefficient * entropy
            + self.cfg.public_weight * public_loss
            + self.cfg.belief_weight * belief
            + self.cfg.aux_weight * dynamic_loss
        )
        (loss.sum() / logical_size).backward()
        with torch.no_grad():
            values = self.critic.value.expectation(teacher)
            stats = [
                policy,
                entropy,
                kl,
                clipped,
                value_loss,
                public_loss,
                belief,
                dynamic_loss,
                parts[:, :2].mean(1),
                parts[:, 2],
                parts[:, 3],
                values,
            ]
            baseline = -prior.gather(-1, labels.unsqueeze(-1)).squeeze(-1).clamp_min(1e-38).log()
            for mask, truth, model in zip(
                uncertain.split(GROUPS, 1), baseline.split(GROUPS, 1), nll.split(GROUPS, 1), strict=True
            ):
                stats.extend([mask.sum(1), (truth * mask).sum(1), (model * mask).sum(1)])
            return torch.stack(stats, 1)

    def update(self, samples, progress, rng, report=None):
        if not samples:
            raise ValueError("empty PPO rollout")
        cfg = self.cfg
        self.actor.train()
        self.critic.train()
        advantage = np.asarray([d.advantage for d in samples], np.float32)
        adv = (advantage - advantage.mean()) / max(1e-8, advantage.std())
        coef = entropy_coefficient(cfg, progress)
        targets = self._targets(samples, adv)
        stats = np.zeros((len(samples), len(METRICS) + 9), np.float64)
        norms = []
        order = list(range(len(samples)))
        lengths = None
        if self.sort_micro_batches and self.micro_batch < cfg.batch:
            lengths = [len(d.view.entities) + len(d.hidden) + len(d.view.actions) for d in samples]
        encoding_s = wait_s = micro_count = 0
        actor_pairs = critic_pairs = 0

        def prepare(part):
            _, idx = part
            return self._prepare([samples[i] for i in idx])

        with (
            self._compile_budget(),
            ThreadPoolExecutor(max_workers=self.prefetch_workers)
            if self.prefetch
            else nullcontext() as executor,
        ):
            for _ in range(cfg.epochs):
                rng.shuffle(order)
                indices = training_parts(order, samples, cfg.batch, self.micro_batch, cfg.compact, lengths)
                # Observations, labels and per-sample metrics must follow the same
                # permutation, even when the tail is balanced or a long hand splits a batch.
                if lengths is not None:
                    indices = list(indices)
                    rows = [i for _, part in indices for i in part]
                else:
                    rows = order
                order_tensor = tensor(np.asarray(rows, dtype=np.int64), self.device)
                offset = filled = 0
                parts = []
                wait = perf_counter()
                for (batch, idx), (tokens, hidden, seconds) in in_order(
                    indices, prepare, executor, self.prefetch_workers
                ):
                    wait_s += perf_counter() - wait
                    encoding_s += seconds
                    micro_count += 1
                    public = tokens.lookup.shape[1]
                    actor_pairs += len(idx) * public**2
                    critic_pairs += len(idx) * (public + hidden.lookup.shape[1]) ** 2
                    if not filled:
                        self.actor_opt.zero_grad(set_to_none=True)
                        self.critic_opt.zero_grad(set_to_none=True)
                    rows = order_tensor[offset : offset + len(idx)]
                    labels_batch = tuple(t.index_select(0, rows) for t in targets)
                    parts.append(self._backward(labels_batch, len(batch), coef, tokens, hidden))
                    offset += len(idx)
                    filled += len(idx)
                    if filled == len(batch):
                        gradients = [
                            nn.utils.clip_grad_norm_(par, cfg.grad_norm)
                            for par in (self.public_params, self.critic_params)
                        ]
                        # One host transfer and one finite check for both networks
                        # and all diagnostics, before either optimizer can step.
                        metrics = torch.cat(parts, dim=0)
                        report_data = torch.cat([torch.stack(gradients), metrics.flatten()]).cpu().numpy()
                        if not np.isfinite(report_data).all():
                            raise FloatingPointError("non-finite PPO metric or gradient norm")
                        norms.append(report_data[:2].tolist())
                        stats[batch] += report_data[2:].reshape(metrics.shape)
                        self.actor_opt.step()
                        self.critic_opt.step()
                        parts.clear()
                        filled = 0
                        if report:
                            report(len(norms), cfg.epochs * math.ceil(len(samples) / cfg.batch))
                    wait = perf_counter()
        self.encoding = dict(
            micro_batch=self.micro_batch,
            compile_ppo=self.actor.body.compiled_attend is not None,
            sort_micro_batches=self.sort_micro_batches,
            actor_attention_pairs=actor_pairs,
            critic_attention_pairs=critic_pairs,
            prefetch=self.prefetch,
            prefetch_workers=self.prefetch_workers if self.prefetch else 0,
            device_features=self.device_features is not None,
            opponent_cache_limit=self.opponent_cache_size,
            encoding_s=encoding_s,
            encoding_wait_s=wait_s,
            mean_micro_batch=len(samples) * cfg.epochs / micro_count,
        )
        if self.encoding["compile_ppo"]:
            # Process-wide diagnostic only, never used to control model updates.
            from torch._dynamo.utils import counters

            self.encoding["compile_graphs"] = counters["stats"]["unique_graphs"]
        self.actor_opt.zero_grad(set_to_none=True)
        self.critic_opt.zero_grad(set_to_none=True)
        stats /= cfg.epochs
        roles = np.array([d.role for d in samples])
        dynamics = np.array([d.dynamics for d in samples])
        terminal = np.array([d.outcome is not None for d in samples])
        returns = np.array([d.target for d in samples])
        results = []
        for side in (0, 1):
            mask = roles == side
            rows = stats[mask]
            if not len(rows):
                results.append(dict(samples=0))
                continue
            fields = dict(zip(METRICS, rows[:, : len(METRICS)].mean(0).tolist(), strict=True))
            for key, col in (("aux_hp_ce", 0), ("aux_response_ce", 2), ("aux_turn_ce", 3)):
                valid = dynamics[mask, col] >= 0
                fields[key] = float(rows[valid, METRICS.index(key)].mean()) if valid.any() else None
            belief = {}
            for grain, (n, p, q) in zip(
                ("kind", "suit", "rank"), rows[:, len(METRICS) :].sum(0).reshape(-1, 3).tolist(), strict=True
            ):
                if n:
                    belief[grain] = dict(n=int(n), prior_nll=p / n, nll=q / n, delta_nll=(p - q) / n)
            results.append(
                dict(
                    **fields,
                    samples=len(rows),
                    terminal_samples=int(terminal[mask].sum()),
                    mean_return=float(returns[mask].mean()),
                    belief_samples=len(rows),
                    adv_std=float(advantage[mask].std()),
                    belief=belief,
                    entropy_coefficient=coef,
                    lr=cfg.lr,
                    critic_lr=self.critic_opt.param_groups[0]["lr"],
                    policy_steps=len(norms),
                    grad_norm=float(np.mean(norms, axis=0)[0]),
                    critic_grad_norm=float(np.mean(norms, axis=0)[1]),
                    batch_size=cfg.batch,
                )
            )
        return results
