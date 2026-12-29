import inspect
import io
import unittest

import numpy as np
import torch
from sgs.env import training_engine

from sgs_rl import policy
from sgs_rl.device_features import DeviceFeatures
from sgs_rl.features import (
    EVENT,
    ME,
    MEM,
    ORDER,
    RANK,
    SERIES,
    SRC,
    SUIT,
    encode,
    relation_codes,
)
from sgs_rl.network import Actor, Architecture, ValueHead
from sgs_rl.observation import View, Visible
from sgs_rl.supervision import Auxiliary, Critic, belief_data, distill, encode_private, read_private
from sgs_rl.vocab import TYPES, Vocabulary


def setUpModule():
    torch.set_num_threads(2)


class ModelContract(unittest.TestCase):
    def test_typed_mixers_are_independent_and_exportable(self):
        cfg = Architecture.preset("typed")
        actor = Actor(self.vocab, cfg).eval()
        critic = Critic(self.vocab, cfg)
        seen = set()
        for net in (actor, critic):
            mixers = net.body.encoder.mixers
            self.assertEqual(tuple(mixers), TYPES)
            for mixer in mixers.values():
                self.assertEqual(mixer[1].weight.shape, (256, 128))
                self.assertEqual(mixer[-1].weight.shape, (128, 256))
                self.assertFalse(torch.count_nonzero(mixer[-1].weight))
                self.assertFalse(torch.count_nonzero(mixer[-1].bias))
                for parameter in mixer.parameters():
                    self.assertNotIn(parameter.data_ptr(), seen)
                    seen.add(parameter.data_ptr())
            self.assertEqual(len(net.body.memory.blocks), 2)
            self.assertTrue(all(block.ff[1].out_features == 512 for block in net.body.blocks))
        self.assertEqual((len(actor.body.blocks), len(critic.body.blocks)), (4, 3))
        # Vocabulary expansions only add one 128-d row in each network per identity.
        total = sum(p.numel() for net in (actor, critic, Auxiliary(128)) for p in net.parameters())
        self.assertEqual(total, 4_931_709 + 2 * (len(self.vocab) - 5_717) * 128)
        tokens = encode(self.view, self.vocab)
        with torch.no_grad():
            baseline = actor.body.encoder(tokens.bags)
            actor.body.encoder.mixers["CARD"][-1].bias.fill_(1)
            changed = actor.body.encoder(tokens.bags)
            mask = [False]
            for kind, n in tokens.bags.groups:
                mask.extend([kind == "CARD"] * n)
            self.assertTrue(any(mask))
            self.assertTrue(torch.equal((changed != baseline).any(1), torch.tensor(mask)))
            package = policy.actor_package(
                actor, self.vocab, version=1, deck="standard", roles=["sunjian", "shenganning"]
            )
            restored = policy.restore_actor(package, self.vocab)
            self.assertEqual(tuple(restored.body.encoder.mixers), TYPES)
            torch.testing.assert_close(actor(tokens), restored(tokens), rtol=0, atol=0)

    @torch.no_grad()
    def test_device_public_bags_match_reference_with_empty_and_long_histories(self):
        # Exercise the device implementation on CPU in CI as well.
        encoder = DeviceFeatures(self.vocab, "cpu")
        for deck in ("standard", "no-muniu"):
            g = training_engine(deck).Arena(
                [(42, 0, 4, "wuzhugeliang", "sunjian"), (29, 1, 8, "shenganning")]
            )
            view = Visible.read(g, [0, 1])
            events = np.repeat(view.events[:, :1], 64, 1)
            events[:, :, 0] = 14
            events[:, :, 8] = np.arange(64)
            events[:, :, 9] = (np.arange(64) - 3) ** 3
            events[0, 31:] = 0
            for window in (view.events, events, events[:, :0]):
                batch = Visible(view.entities, view.actions, window)
                regular = encode(batch, self.vocab)
                fast = encode(batch, self.vocab, device_features=encoder)
                for key in ("meta", "phase", "legal"):
                    self.assertTrue(torch.equal(getattr(regular, key), getattr(fast, key)))
                a = self.actor.body.encoder(regular.bags)
                b = self.actor.body.encoder(fast.bags)
                for key in ("lookup", "history"):
                    torch.testing.assert_close(
                        a[getattr(regular, key)], b[getattr(fast, key)], atol=0, rtol=0
                    )
                torch.testing.assert_close(self.actor(regular), self.actor(fast), rtol=0, atol=0)

    @torch.no_grad()
    def test_skill_identity_has_no_phase_verb_or_event_capacity_limit(self):
        g = self.engine.Arena([(15, 0, 4, "yingzi4", "yingzi4")])
        view = Visible.read(g, [0])
        view = Visible(view.entities.copy(), view.actions, view.events.copy())
        e, a, h = view.entities, view.actions, view.events
        (own,) = np.flatnonzero((e[0, :, 0] == 3) & (e[0, :, 1] == 1))
        self.assertEqual(np.count_nonzero(e[0, e[0, :, 0] == 3, 3]), 1)
        (action,) = np.flatnonzero(a[0, :, 3] == own)
        # A new identity outside all fixed categories travels only via E_skill.
        vocab = Vocabulary(skills=dict(self.engine.SKILL_NAMES) | {1027: "FutureSkill"})
        actor = Actor(vocab, Architecture.preset("smoke")).eval()
        e[0, own, 2] = 1027
        h[0, 0, 10] = 1027
        normal = encode(view, vocab)
        fast = encode(view, vocab, device_features=DeviceFeatures(vocab, "cpu"))
        torch.testing.assert_close(actor(normal), actor(fast), rtol=0, atol=0)
        bank = actor.body.encoder(normal.bags)
        actor.body.encoder.words.weight[vocab.identities["E_skill"][1027]].add_(1)
        changed = actor.body.encoder(normal.bags)
        affected = (changed != bank).any(1)
        self.assertEqual(int(affected.sum()), 3)  # SKILL, its ACTION, and EVENT
        self.assertTrue(affected[normal.lookup[0, -normal.legal.shape[1] + action]])
        self.assertTrue(affected[normal.history[0, 0]])

    def test_compact_is_smaller_and_reloadable_with_new_identities(self):
        vocab = self.vocab
        cfg = Architecture.preset("compact")
        actor = Actor(vocab, cfg).eval()
        critic = Critic(vocab, cfg)
        total = sum(p.numel() for net in (actor, critic, Auxiliary(cfg.width)) for p in net.parameters())
        self.assertLess(total, 3_600_000)
        self.assertEqual(len(actor.body.encoder.mixers), 1)
        self.assertEqual(actor.body.blocks[0].ff[1].out_features, cfg.width * 4)
        self.assertFalse({id(p) for p in actor.parameters()} & {id(p) for p in critic.parameters()})
        pkg = policy.actor_package(actor, vocab, version=2, deck="standard", roles=["sunjian", "shenganning"])
        expanded = Vocabulary(dict(self.engine.GENERAL_NAMES) | {101: "FutureHero"})
        policy2 = policy.restore_actor(pkg, expanded)
        with torch.no_grad():
            before = actor(encode(self.view, vocab))
            after = policy2(encode(self.view, expanded))
            torch.testing.assert_close(before, after, rtol=0, atol=0)

    def test_merged_observations_preserve_actions_hidden_rows_and_labels(self):
        specs = [(42 + j, j % 2, 4, "wuzhugeliang", "sunjian") for j in range(263)]
        arena = self.engine.Arena(specs)
        ids = list(reversed(range(len(specs))))
        view = Visible.read(arena, ids)
        hidden = read_private(arena, ids)
        prior, labels = belief_data(self.engine, arena, ids, view)
        for j in (0, 255, 256, 262):
            group = [ids[j]]
            single = Visible.read(arena, group)
            for merged, original in zip(
                (view.entities, view.actions, view.events, hidden),
                (single.entities, single.actions, single.events, read_private(arena, group)),
                strict=True,
            ):
                n = original.shape[1]
                np.testing.assert_array_equal(merged[j, :n], original[0])
                self.assertFalse(merged[j, n:].any())
            p, truth = belief_data(self.engine, arena, group, single)
            np.testing.assert_array_equal(prior[j], p[0])
            np.testing.assert_array_equal(labels[j], truth[0])

    def setUp(self):
        torch.manual_seed(714)
        self.engine = training_engine("standard")
        self.vocab = Vocabulary()
        self.cfg = Architecture.preset("smoke")
        self.actor = Actor(self.vocab, self.cfg).eval()
        self.g = self.engine.Arena([(42, 0, 4, "wuzhugeliang", "sunjian"), (29, 0, 8, "shenganning")])
        self.view = Visible.read(self.g, [0, 1])

    def test_generic_players_ignore_legacy_hero_columns(self):
        e = self.view.entities.copy()
        e[:, :, 12:15][e[:, :, 0] == 12] = [501, 502, 503]
        left = encode(self.view, self.vocab)
        right = encode(Visible(e, self.view.actions, self.view.events), self.vocab)
        self.assertTrue(torch.equal(left.bags.indices, right.bags.indices))
        self.assertTrue(torch.equal(left.bags.weights, right.bags.weights))
        self.assertTrue(torch.equal(self.actor(left), self.actor(right)))
        # Public and private layouts fail closed if mixed.
        hidden = read_private(self.g, [0, 1])
        with self.assertRaises(ValueError):
            encode(Visible(np.concatenate([e, hidden], 1), self.view.actions, self.view.events), self.vocab)

    def test_action_permutation_and_padding(self):
        for block in self.actor.body.blocks:
            torch.nn.init.uniform_(block.bias, -0.4, 0.4)
        row, other = self.view.split()
        perm = np.random.default_rng(3).permutation(len(row.actions))
        original = encode(Visible.stack([row]), self.vocab)
        changed = encode(
            Visible.stack([View(row.entities, row.actions[perm], row.events), other]), self.vocab
        )
        a, av = self.actor(original, with_value=True)
        b, bv = self.actor(changed, with_value=True)
        torch.testing.assert_close(a[0, perm], b[0, : len(perm)], atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(av[0], bv[0], atol=2e-6, rtol=1e-5)
        self.assertTrue((b.softmax(-1)[~changed.legal] == 0).all())
        self.assertTrue(torch.isfinite(b).all())

    def test_all_relation_bits_and_mixer_initialization(self):
        tokens = encode(self.view, self.vocab)
        self.assertEqual(tokens.phase.tolist(), [2, 0])
        codes = relation_codes(tokens.meta)
        self.assertTrue(torch.equal(codes, codes.transpose(1, 2)))
        self.assertTrue((codes.diagonal(dim1=1, dim2=2) == 0).all())
        old = relation_codes(tokens.meta, legacy_self_edges=True)
        self.assertTrue((old.diagonal(dim1=1, dim2=2) != 0).any())
        old.diagonal(dim1=1, dim2=2).zero_()
        self.assertTrue(torch.equal(codes, old))
        self.assertTrue(all((codes & (1 << j)).any() for j in range(7)))
        first = codes[0]
        action = len(first) - tokens.legal.shape[1]
        ref = tokens.meta[0, action, SRC] - 1
        self.assertTrue(first[action, ref] & 2)
        self.assertTrue(first[action, action + 1] & 4)
        self.assertTrue(first[action, ME] & 8)
        self.assertTrue((first[ref, RANK:SUIT] & 16).any())
        self.assertTrue((first[ref, SUIT:MEM] & 32).any())
        self.assertTrue(first[EVENT, EVENT + 1] & 64)
        self.assertTrue(all(torch.count_nonzero(b.bias) == 0 for b in self.actor.body.blocks))
        self.assertTrue(
            all(torch.count_nonzero(m[-1].weight) == 0 for m in self.actor.body.encoder.mixers.values())
        )

    def test_relation_graph_capture_keeps_all_edges(self):
        meta = encode(self.view, self.vocab).meta
        capture = torch.compile(relation_codes, backend="eager", dynamic=True, fullgraph=True)
        for rows in (meta, meta[:, :-5]):
            torch.testing.assert_close(capture(rows), relation_codes(rows), rtol=0, atol=0)

    def test_order_sensitive_known_deck_and_stateless_memory(self):
        row = self.view.split()[0]
        e = row.entities.copy()
        peek = np.flatnonzero(e[:, 0] == 11)
        self.assertGreaterEqual(len(peek), 2)
        # Convert a synthetic arranged state to a known top with two distinct faces.
        e[peek, 9] = 4
        e[peek, 12] = e[peek, 8]
        swapped = e.copy()
        swapped[peek[:2], 2:8] = e[peek[:2][::-1], 2:8]
        # Remove source bindings so only deck order can distinguish these.
        actions = np.array([[1, 1, 0, 0], [2, 2, 0, 0]], np.int32)
        views = [View(r, actions, row.events) for r in (e, swapped)]
        tokens = encode(Visible.stack(views), self.vocab)
        self.assertTrue((tokens.meta[0, :, SERIES] == 6).any())
        self.assertTrue((tokens.meta[0, :, ORDER] == 2).any())
        # A zero-initialized mixer starts as the identity. Nonlinear attention
        # still sees the binding of face to depth.
        a = self.actor(tokens)
        self.assertGreater((a[0] - a[1]).abs().max().item(), 1e-7)
        history = np.tile(row.events[0], (64, 1))
        history[:, 8] = np.arange(64)
        older = history.copy()
        older[40, 2] = 19
        window = Visible.stack([View(e, actions, h) for h in (history, older)])
        t = encode(window, self.vocab)
        h = self.actor.body.public(t)
        self.assertTrue(torch.equal(h[0, EVENT : EVENT + 16], h[1, EVENT : EVENT + 16]))
        self.assertFalse(torch.equal(h[0, MEM:EVENT], h[1, MEM:EVENT]))
        torch.testing.assert_close(self.actor(tokens), a, rtol=0, atol=0)

    def test_critic_and_auxiliary_gradient_boundaries(self):
        critic = Critic(Vocabulary(), self.cfg)
        aux = Auxiliary(self.cfg.width)
        self.assertFalse(
            {p.data_ptr() for p in critic.parameters()} & {p.data_ptr() for p in self.actor.parameters()}
        )
        t = encode(self.view, self.vocab)
        private = read_private(self.g, [0, 1])
        z = encode_private(private, self.vocab, "cpu")
        # A fresh zero readout is intentionally insensitive to every feature.
        # First check that invariant, then use a nonzero readout to probe the
        # actual dependence on the privileged projection.
        self.assertTrue((critic(t, z) == 0).all())
        torch.nn.init.normal_(critic.value.linear.weight, std=0.05)
        teacher = critic(t, z)
        target = critic.value.targets(torch.tensor([1.0, -1.0]))
        public, pv = self.actor(t, with_value=True)
        x = self.actor.body(t)
        priors, labels = belief_data(self.engine, self.g, [0, 1], self.view)
        self.assertEqual(priors.shape, (2, 61, 6))
        prior = torch.from_numpy(priors)
        belief = aux.belief_logits(x, prior)
        torch.testing.assert_close(belief.softmax(-1), prior, atol=1e-6, rtol=1e-6)
        self.assertTrue(torch.all(prior.gather(2, torch.from_numpy(labels)[:, :, None]) > 0))
        loss = (
            distill(pv, teacher, target, torch.tensor([True, False])).mean() + public.softmax(-1)[:, 0].mean()
        )
        loss.backward()
        self.assertTrue(all(p.grad is None for p in critic.parameters()))
        self.assertEqual(self.actor.body.encoder.words.weight.grad[0].count_nonzero(), 0)
        self.actor.zero_grad(set_to_none=True)
        teacher.square().mean().backward()
        self.assertTrue(all(p.grad is None for p in self.actor.parameters()))
        changed = private.copy()
        top = np.flatnonzero(changed[0, :, 0] == 21)
        changed[0, top, 2:8] = private[0, top[::-1], 2:8]
        self.assertFalse(torch.equal(teacher, critic(t, encode_private(changed, self.vocab, "cpu"))))
        self.assertTrue(torch.equal(public, self.actor(t)))

    def test_distillation_only_uses_observed_outcomes(self):
        # The middle sample is a true draw, the last is a cutoff. They must
        # have different targets even when both placeholder scores are zero.
        head = ValueHead(64)
        actual = head.targets(torch.tensor([1.0, 0.0, 0.0])).requires_grad_()
        teacher = torch.linspace(-2, 2, 51).repeat(3, 1).requires_grad_()
        public = torch.zeros_like(teacher, requires_grad=True)
        loss = distill(public, teacher, actual, torch.tensor([True, True, False]))
        loss.sum().backward()
        # Recover the cross-entropy target from dL/dlogit = p - target.
        target = public.detach().softmax(-1) - public.grad
        critic_probs = teacher.detach().softmax(-1)
        torch.testing.assert_close(target[:2], 0.75 * critic_probs[:2] + 0.25 * actual[:2])
        torch.testing.assert_close(target[2], critic_probs[2])
        self.assertFalse(torch.equal(target[1], target[2]))
        self.assertIsNone(teacher.grad)
        self.assertIsNone(actual.grad)

    def test_neutral_value_learnable_qk_and_policy_initialization(self):
        tokens = encode(self.view, self.vocab)
        logits, values = self.actor(tokens, with_value=True)
        self.assertTrue((values == 0).all())
        torch.testing.assert_close(
            self.actor.public_value.expectation(values), torch.zeros(2), rtol=0, atol=1e-7
        )
        for q in self.actor.query.weight.chunk(3):
            torch.testing.assert_close(q.T @ q, 0.01 * torch.eye(q.shape[1]), atol=1e-7, rtol=1e-5)
        entropy = -(logits.softmax(-1) * logits.log_softmax(-1)).sum(1)
        self.assertTrue((entropy / tokens.legal.sum(1).float().log() > 0.99).all())
        (-logits.log_softmax(-1)[:, 0].mean()).backward()
        for p in (self.actor.query.weight, self.actor.key.weight):
            self.assertGreater(p.grad.norm().item(), 0.0)
        for b in (*self.actor.body.blocks, *self.actor.body.memory.blocks):
            for gain in (b.q_gain, b.k_gain):
                self.assertTrue((gain == 1).all())
                self.assertGreater(gain.grad.norm().item(), 0.0)

    def test_v1_actor_keeps_original_self_edges_and_strict_schema(self):
        for block in self.actor.body.blocks:
            torch.nn.init.uniform_(block.bias, -0.2, 0.2)
        self.actor.body.legacy_self_edges = True
        pkg = policy.actor_package(
            self.actor, self.vocab, version=8, deck="standard", roles=["sunjian", "wuzhugeliang"]
        )
        pkg["format"] = policy.PREVIOUS_FORMAT
        pkg["actor"] = {k: w for k, w in pkg["actor"].items() if not k.endswith((".q_gain", ".k_gain"))}
        loaded = policy.restore_actor(pkg, self.vocab)
        t = encode(self.view, self.vocab)
        with torch.no_grad():
            torch.testing.assert_close(self.actor(t), loaded(t), rtol=0, atol=0)
        pkg["format"] = policy.FORMAT
        with self.assertRaises(RuntimeError):
            policy.restore_actor(pkg, self.vocab)

    def test_dense_relation_path_matches_lookup_output_and_gradients(self):
        self._compare_relations()

    def test_compact_joint_relation_projection_preserves_outputs_and_gradients(self):
        for preset in ("compact", "typed"):
            self.actor = Actor(self.vocab, Architecture.preset(preset))
            self._compare_relations()

    def _compare_relations(self):
        for block in self.actor.body.blocks:
            torch.nn.init.uniform_(block.bias, -0.25, 0.25)
        t = encode(self.view, self.vocab)

        def run(training):
            self.actor.train(training)
            self.actor.zero_grad(set_to_none=True)
            logits = self.actor(t)
            (-logits.log_softmax(-1)[:, 0].mean()).backward()
            grads = {n: p.grad.clone() for n, p in self.actor.named_parameters() if p.grad is not None}
            return logits.detach(), grads

        reference, grads = run(False)
        actual, fast = run(True)
        torch.testing.assert_close(reference, actual, atol=2e-6, rtol=1e-5)
        self.assertEqual(grads.keys(), fast.keys())
        self.assertGreater(grads["body.blocks.0.bias"].abs().max().item(), 0)
        for name in grads:
            torch.testing.assert_close(grads[name], fast[name], atol=2e-6, rtol=1e-5, msg=name)

    def test_public_placement_and_remembered_depths(self):
        g = self.engine.Arena([(42, 0, 4, "wuzhugeliang", "sunjian")])
        stages = set()
        for tick in range(8):
            view = Visible.read(g, [0])
            tokens = encode(view, self.vocab)
            e = view.entities[0]
            cards = e[e[:, 0] == 11]
            length = e[0, 15] + (cards[:, 9] <= 3).sum()
            for row in cards:
                order, stage = row[8:10]
                stages.add(stage)
                address = (tokens.meta[0, :, SERIES] == 2 + stage) & (tokens.meta[0, :, ORDER] == order)
                self.assertEqual(int(address.sum()), 1)
                bag = tokens.lookup[0, address].item() - 1
                start = int(tokens.bags.offsets[bag])
                end = int(tokens.bags.offsets[bag + 1])
                knots = self.vocab.knots("depth")
                offsets = tokens.bags.indices[start:end].numpy() - self.vocab.offset["depth"]
                valid = (offsets >= 0) & (offsets < len(knots))
                decoded = knots[offsets[valid]] @ tokens.bags.weights[start:end].numpy()[valid]
                expected = 0 if stage == 1 else order if stage in (2, 4) else length + 1 - order
                self.assertAlmostEqual(decoded, expected, places=4)
            if tick < 7:
                g.step([tick % 2])
        self.assertEqual(stages, {1, 2, 3, 4, 5})

    def test_distribution_value(self):
        head = ValueHead(64)
        x = torch.tensor([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0])
        y = head.targets(x)
        self.assertEqual(y.shape, (7, 51))
        torch.testing.assert_close(y.sum(-1), torch.ones(7))
        self.assertTrue((y >= 0).all())
        torch.testing.assert_close(y, y.flip((0, 1)), rtol=1e-5, atol=2e-6)
        z = head.expectation(y.clamp_min(1e-38).log())
        self.assertLess((z[1:-1] - x[1:-1]).abs().max(), 0.01)

    @torch.no_grad()
    def test_public_package_and_vocabulary_expansion(self):
        pkg = policy.actor_package(
            self.actor, self.vocab, version=5, deck="standard", roles=["sunjian", "wuzhugeliang"]
        )
        self.assertTrue(all("critic" not in k and "aux" not in k for k in pkg["actor"]))
        self.assertNotIn("packed_privileged", inspect.getsource(policy))
        f = io.BytesIO()
        torch.save(pkg, f)
        with self.assertRaises(ValueError):
            policy.read_package(f.getvalue(), 6)
        roles, actors = policy.load_pair(f.getvalue(), 5)
        self.assertEqual(tuple(pkg["roles"]), roles)
        for name, weight in self.actor.state_dict().items():
            self.assertTrue(torch.equal(weight, actors[0].actor.state_dict()[name]), name)
        t = encode(self.view, self.vocab)
        self.assertTrue(torch.equal(actors[0].actor(t), self.actor(t)))
        vocab = Vocabulary(
            dict(self.engine.GENERAL_NAMES) | {101: "NewHero"},
            dict(self.engine.SKILL_NAMES) | {231: "NewSkill"},
        )
        expanded = policy.restore_actor(pkg, vocab)
        new = encode(self.view, vocab)
        torch.testing.assert_close(expanded(new), self.actor(t), rtol=0, atol=0)
        self.assertEqual(len(vocab), len(self.vocab) + 2)
        self.assertNotEqual(vocab.identities["E_skill"][1], self.vocab.identities["E_skill"][1])
        e = self.view.entities.copy()
        e[:, :, 2][e[:, :, 0] == 12] = 101
        e[:, :, 2][e[:, :, 0] == 3] = 231
        extended = Visible(e, self.view.actions, self.view.events)
        self.assertTrue(torch.isfinite(expanded(encode(extended, vocab))).all())
