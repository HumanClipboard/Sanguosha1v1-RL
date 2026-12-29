import React, { useLayoutEffect, useEffect, useRef, useState } from "react";
import { Play, Pause, StepForward, Swords, Activity } from "lucide-react";
import { api, pct } from "./api";
import { appearance, HeroId, heroName, profile } from "./heroes";
import { HeroSkills, skillInfo } from "./HeroSkills";
import { TableSetup } from "./TableSetup";
import { ArrangeCards, SkillChoice, skillHint } from "./SkillChoice";
import { arrangeFromGame, type ArrangeView } from "./arrange";
import {
  matchRequest,
  rememberLineup,
  swapSeats,
  type Draft,
  type TableOptions,
} from "./tableOptions";
import { Poxi, poxiSelection } from "./Poxi";
import {
  equipmentLayout,
  Game,
  Face,
  who,
  phases,
  describe,
  describeEvent,
  label,
} from "./cards";
import { clearStage, prepareStage, effects } from "./skeleton";
import type { Resolution } from "./cardEffects";
import {
  Flight,
  SkillNotice,
  Cue,
  present,
  presentFast,
  PublicCard,
} from "./Sequence";
import {
  center,
  deal,
  handOf,
  HandCard,
  Point,
  reducedMotion,
} from "./cardMotion";
import { useHandOrder } from "./handOrder";
import { FxCanvas, FxCanvasHandle } from "./FxCanvas";

import { Mixer, useTableAudio } from "./tableAudio";
import {
  FastProgress,
  PlaybackSpeed,
  PaceSettings,
  ReplayScrubber,
} from "./PlaybackControls";
import {
  defaultPace,
  fastForward,
  fastSpeed,
  isSkill,
  readPace,
  stepDelay,
  type Pace,
} from "./playback";
import {
  TopBar,
  Hero,
  Equipment,
  Deck,
  BattleLog,
  HarvestPanel,
  OpponentHand,
} from "./TableFrame";
import { harvestCards, harvestPick, type HarvestCard } from "./harvest";

type Props = {
  navigation: (menu?: boolean) => React.ReactNode;
  active: boolean;
  warn: (s: string) => void;
};
const paceKey = "sgs.table.pace";
const narrowTable = window.matchMedia(
  "(max-width: 720px), (max-height: 520px)",
);
const skins = {
  background: {
    cloud: "经典云纹",
    xinsha_bg: "十周年演武",
    ol_bg: "经典 OL 沙场",
    shengshi_bg: "江东盛世",
    zhanhuo_bg: "赤壁战火",
  },
  blank: {
    shibing1: "玄甲重兵",
    shibing2: "金戈铁卒",
    default_silhouette_male: "无名剪影",
  },
  effects: { scene: "场景特效", classic: "经典卡面" },
  music: {
    "": "关闭",
    music_danji: "单骑救主",
    music_default: "三国杀默认",
    aozhan_online: "鏖战群雄",
  },
};
const skinLabels = {
  background: "牌桌背景",
  blank: "白板形象",
  music: "背景音乐",
  effects: "锦囊动画",
};
export function Table({ navigation, active, warn }: Props) {
  const [tab, show] = useState("牌局"),
    [chosen, choose] = useState(-1);
  const [matchID, setMatchID] = useState(0);
  const [visualHand, paintHand] = useState<HandCard[] | null>(null);
  const [visualPublic, paintPublic] = useState<Game["public"] | null>(null);
  const [harvest, setHarvest] = useState<HarvestCard[]>([]);
  const [displayPlayers, paintPlayers] = useState<Game["players"] | null>(null);
  const [visualArrange, paintArrange] = useState<ArrangeView | null>(null);
  const [targets, pointAt] = useState<number[]>([]);
  const [autoTarget, setAutoTarget] = useState(false);
  const [configuring, configure] = useState(false);
  const [discard, markDiscard] = useState<number[]>([]);
  const [autoPlay, setAutoPlay] = useState(false);
  const [tools, showTools] = useState(true);
  const [game, set] = useState<Game>(),
    [winRate, setWinRate] = useState<number | null>(null),
    [running, run] = useState(false),
    [busy, wait] = useState(false),
    [speed, rate] = useState(1);
  const playbackRate = useRef(speed);
  const nextBatchAt = useRef(0);
  const sceneReady = useRef(0);
  const [pace, setPace] = useState(() => {
    try {
      return readPace(localStorage.getItem(paceKey));
    } catch {
      return defaultPace;
    }
  });
  const currentPace = useRef(pace);
  const changePace = (value: Pace) => {
    currentPace.current = value;
    setPace(value);
    try {
      localStorage.setItem(paceKey, JSON.stringify(value));
    } catch {}
  };
  const setSpeed = (v: number) => {
    playbackRate.current = v;
    rate(v);
  };
  const [options, saveOptions] = useState<{ match: TableOptions; draft: Draft }>();
  const [focus, select] = useState(0),
    [logs, log] = useState<string[]>([]),
    [history, pile] = useState<PublicCard[]>([]);
  const [portraits, setPortraits] = useState<Partial<Record<HeroId, number>>>(
    {},
  );
  const [skin, setSkin] = useState({
    background: "cloud",
    blank: "shibing1",
    music: "",
    effects: "scene",
  });
  const audio = useTableAudio(active, skin.music, playbackRate);
  const chooseMusic = (music: string) => {
    setSkin((prev) => ({ ...prev, music }));
    if (music && audio.levels.muted)
      audio.change({ ...audio.levels, muted: false });
  };
  const fx = useRef<FxCanvasHandle>(null),
    board = useRef<HTMLDivElement>(null),
    guard = useRef(false);
  const [cues, showCues] = useState<Cue[]>([]);
  const resolution = useRef<Resolution>({
    lastSlash: -1,
    slashes: 0,
  });
  const opened = useRef(0);
  function prepare() {
    if (!active || !board.current || !game || reducedMotion.matches) return;
    if (running && speed >= fastSpeed) return;
    prepareStage(board.current, game);
    if (
      matchID &&
      opened.current !== matchID &&
      !game.index &&
      board.current.querySelector("iframe")?.contentDocument?.readyState ===
        "complete"
    ) {
      if (effects(board.current, game, () => playbackRate.current).start())
        opened.current = matchID;
    }
  }
  useEffect(prepare, [active, game, matchID, skin.effects, running, speed]);
  const [folded, fold] = useState(narrowTable.matches);
  useEffect(() => {
    const resize = () => fold(narrowTable.matches);
    narrowTable.addEventListener("change", resize);
    return () => narrowTable.removeEventListener("change", resize);
  }, []);
  const controller = useRef<AbortController | null>(null);

  const order = useHandOrder(
    board,
    visualHand ?? (game ? handOf(game) : []),
    speed,
  );
  useLayoutEffect(() => {
    if (board.current && matchID && active) deal(board.current, speed);
  }, [matchID]);
  useEffect(() => {
    if (
      !history.length ||
      game?.decision !== 2 ||
      busy ||
      reducedMotion.matches
    )
      return;
    const id = setTimeout(() => pile([]), 3400 / speed);
    return () => clearTimeout(id);
  }, [history, game, busy, speed]);
  useEffect(() => {
    if (!active) {
      run(false);
      setAutoPlay(false);
      controller.current?.abort();
      fx.current?.clear();
    }
  }, [active]);
  useLayoutEffect(() => {
    nextBatchAt.current = 0;
  }, [speed, running, pace]);
  // Start the next request before the browser paints this batch.
  useLayoutEffect(() => {
    if (
      !active ||
      configuring ||
      !running ||
      busy ||
      !game ||
      (!game.ai && !autoPlay) ||
      game.result >= 0
    )
      return;
    const batch = fastForward(speed, pace);
    const advance = () => {
      const index = game.ai
        ? -1
        : Math.floor(Math.random() * game.choices.length);
      if (batch) {
        send(
          `step?revision=${game.index}&index=${index}&count=${batch.count}`,
          {},
          { batch },
        );
      } else next(index);
    };
    const delay = batch
      ? nextBatchAt.current - performance.now()
      : stepDelay(game, pace, speed);
    if (delay < 1) {
      advance();
      return;
    }
    const timer = setTimeout(advance, delay);
    return () => clearTimeout(timer);
  }, [game, running, speed, pace, active, configuring, busy, autoPlay]);
  async function send(
    path: string,
    body: object = {},
    {
      picks = [],
      pickedAt,
      harvestSlot,
      batch,
      chosenVerb,
    }: {
      picks?: (number | "Confirm")[];
      pickedAt?: Point;
      harvestSlot?: number;
      batch?: ReturnType<typeof fastForward>;
      chosenVerb?: "Top" | "Bottom";
    } = {},
  ) {
    if (guard.current) return;
    guard.current = true;
    const request = new AbortController();
    controller.current = request;
    wait(true);
    warn("");
    try {
      const started = performance.now();
      let v = await api<Game>(path, body);
      // Picks only mark cards. Recheck each reference and any final Confirm
      // against the next legal list before continuing the same selection.
      for (const ref of picks) {
        if (
          request.signal.aborted ||
          v.ai ||
          v.decision !== game?.decision ||
          v.skill !== game?.skill ||
          v.events.length
        )
          break;
        const i = v.choices.findIndex((m) =>
          ref === "Confirm"
            ? m.verb === ref
            : m.verb === "Pick" && m.ref === ref,
        );
        if (i < 0) break;
        try {
          v = await api<Game>("step?revision=" + v.index + "&index=" + i, {});
        } catch (error) {
          warn(String(error));
          run(false);
          break;
        }
      }
      const newMatch = path === "new" || path === "replay";
      const resetTable = newMatch || path.startsWith("seek");
      const nextRate = (() => {
        if (v.result >= 0) return v.result === v.sj ? 1 : v.result === 2 ? 0.5 : 0;
        if (v.estimate != null) {
          const raw =
            v.estimate.score ??
            (Number.isFinite(v.estimate.value) ? (v.estimate.value + 1) / 2 : null);
          if (raw != null && Number.isFinite(raw)) {
            const homeRate = v.actor === v.sj ? raw : 1 - raw;
            return Math.max(0, Math.min(1, homeRate));
          }
        }
        return null;
      })();
      if (resetTable) {
        setWinRate(nextRate);
        if (newMatch) {
          setMatchID((v) => v + 1);
          order.clear();
          setAutoPlay(false);
        }
        fx.current?.clear();
        clearStage(board.current);
        audio.stopEffects();
        showCues([]);
        paintArrange(null);
        resolution.current = { lastSlash: -1, slashes: 0 };
        sceneReady.current = 0;
        log([]);
        pile([]);
      } else if (nextRate != null) {
        setWinRate(nextRate);
      }

      const taken =
        !resetTable && !batch && harvest.length
          ? harvestPick(harvest, v.events, harvestSlot)
          : undefined;
      if (taken && board.current) {
        const el = board.current.querySelector(
          `[data-harvest="${taken.index}"] .face`,
        );
        if (el) pickedAt = center(board.current, el);
        setHarvest(taken.slots);
      }
      if (batch && game) {
        // Charge only completed actions, including time spent on inference.
        nextBatchAt.current = started + (v.index - game.index) * batch.stepMs;
        let turn = game.turn;
        const lines: string[] = [];
        for (const [i, event] of v.events.entries()) {
          if (event[0] === "turn") turn = event[4];
          if (i >= v.events.length - 90)
            lines.push(`第 ${turn} 回合  ·  ${describeEvent(v, event)}`);
        }
        if (lines.length) {
          lines.reverse();
          log((prev) => [...lines, ...prev].slice(0, 90));
        }
        if (history.length) pile([]);
        resolution.current = { lastSlash: -1, slashes: 0 };
        if (
          board.current &&
          !request.signal.aborted &&
          !reducedMotion.matches
        ) {
          const fresh = presentFast(board.current, v, fx.current, sceneReady);
          if (fresh.length) {
            const skill = fresh.some((cue) => isSkill(cue.event[0]));
            showCues((prev) =>
              [
                ...prev.filter((cue) => !skill || !isSkill(cue.event[0])),
                ...fresh,
              ].slice(-16),
            );
          }
        }
      } else if (
        path.startsWith("step?") &&
        game &&
        board.current &&
        !request.signal.aborted
      ) {
        await present(board.current, game, v, {
          fx: fx.current,
          getSpeed: () => playbackRate.current,
          getHitDelay: () => currentPace.current.hit,
          playSound: (event, source, chained) =>
            audio.play(
              event,
              source,
              currentPace.current.ranked,
              chained,
              event[1] === game.sj
                ? appearance(game.hero, portraits).voice
                : game.rival
                  ? appearance(game.rival, portraits).voice
                  : "",
            ),
          sound: audio.sound,
          resolution: resolution.current,
          show: (cue) => showCues((prev) => [...prev, cue]),
          write: (lines) => log((prev) => [...lines, ...prev].slice(0, 90)),
          reveal: (cards) =>
            pile((prev) => (cards.length ? [...prev, ...cards] : [])),
          markJudgment: (id, success) =>
            pile((prev) =>
              prev.map((c) =>
                c.id === id ? { ...c, turning: false, success } : c,
              ),
            ),
          paintHand,
          paintPublic,
          paintPlayers,
          paintArrange,
          pointAt,
          removePlayed: (id) => pile((prev) => prev.filter((c) => c.id !== id)),
          signal: request.signal,
          pickedAt,
          chosenVerb,
        });
      }
      const nextHarvest = harvestCards(
        v,
        resetTable || batch ? [] : (taken?.slots ?? harvest),
      );
      if (
        nextHarvest.length &&
        !harvest.length &&
        narrowTable.matches &&
        !v.watch
      )
        fold(true);
      setHarvest(nextHarvest);
      set(v);
      markDiscard([]);
      select(0);
      choose(-1);
      if (newMatch) {
        show("牌局");
        fold(narrowTable.matches && !v.watch);
      }
      if (v.result >= 0 || v.index === v.total) run(false);
      return true;
    } catch (e) {
      warn(String(e));
      if (path !== "new") {
        setAutoPlay(false);
        run(false);
      }
    } finally {
      paintHand(null);
      paintPublic(null);
      paintPlayers(null);
      paintArrange(null);
      pointAt([]);
      wait(false);
      guard.current = false;
    }
  }
  async function start(next: TableOptions, draft: Draft) {
    const match = matchRequest(next);
    if (await send("new", match)) {
      const saved = { ...next, seed: match.seed };
      // Rematches follow the same experiments. Each new game pins its own weights.
      saveOptions({ match: saved, draft: { ...draft, seed: match.seed } });
      rememberLineup(saved);
      configure(false);
      run(active && !match.watch);
      if (active) window.scrollTo(0, 0);
    }
  }
  function next(index = -1, pickedAt?: Point, harvestSlot?: number) {
    if (game && game.index === game.total) return;
    const verb = game?.choices[index]?.verb;
    const chosenVerb =
      verb === "Top" || verb === "Bottom" ? verb : undefined;
    send(
      "step?revision=" + game?.index + "&index=" + index,
      {},
      { pickedAt, harvestSlot, chosenVerb },
    );
  }
  const setup = (!game || configuring) && (
    <>
      {navigation()}
      <TableSetup
        active={active}
        current={options?.draft}
        busy={busy}
        start={start}
        cancel={() => {
          warn("");
          configure(false);
          window.scrollTo(0, 0);
        }}
      />
    </>
  );
  if (!game) return setup;
  const g = visualPublic ? { ...game, public: visualPublic } : game,
    end = g.result >= 0;
  const x = g.players[g.actor].max - g.players[g.actor].hp;
  const stageName = g.skill ? skillInfo[g.skill]?.name ?? g.skill : phases[g.decision];
  const prompt = end
    ? g.result < 2
      ? who(g, g.result) + " 获胜"
      : g.result === 2
        ? "平局"
        : "保护截断"
    : who(g, g.actor) +
      " · " +
      stageName +
      (g.skill === "Yinghun"
        ? "　X = " + x
        : g.decision === 3
          ? "　还需 " + g.remaining + " 张"
          : "");
  const canMove = !g.ai && !autoPlay && !end && !busy;
  const arrange = g.choice === "Arrange";
  const activeArrange =
    visualArrange ?? (arrange && !end ? arrangeFromGame(g) : null);
  const placeArrange = (verb: "Top" | "Bottom") => {
    const idx = g.choices.findIndex((m) => m.verb === verb && m.ref === focus);
    if (idx >= 0) next(idx);
  };
  const inspect = g.skill === "Poxi";
  const exchange = g.choice === "PickMany" && !inspect;
  const skillChoice = arrange ||
    (g.choice === "Invoke" && g.skill !== "Jieying") ||
    (g.choice === "Effect" && g.skill !== "Yinghun");
  const moves = g.choices.map((m, i) => ({ m, i }));
  const selected = moves.filter(({ m }) => focus && m.ref === focus);
  const pass = moves.find(({ m }) => m.verb === "Pass");
  const responsePass = g.decision !== 2 && pass;
  const direct = moves.filter(
    ({ m }) => !focus && (!m.ref || !g.refs.includes(m.ref)),
  );
  const poxi = inspect ? poxiSelection(g, discard) : null;
  const multi = ([3, 16, 18].includes(g.decision) || g.choice === "PickMany") && !g.ai;
  const needed = exchange
    ? moves.filter(({ m }) => m.verb === "Pick").length
    : g.decision === 3 || inspect
      ? g.remaining
      : g.decision === 18
        ? 2 - g.context.length
        : 2 - [...g.home, ...g.public].filter((c) => c[9]).length;
  const panel = !g.ai && [5, 15].includes(g.decision);
  const pickingHarvest = g.decision === 10 && harvest.length > 0;
  const recast = selected.find(({ m }) => m.verb === "Recast");
  const alternatives = focus
    ? selected.filter(({ m }) => m.verb === "Store" && selected.length > 1)
    : direct.filter(
        ({ m }) =>
          !["Pass", "Invoke"].includes(m.verb) && !multi,
      );
  const both = selected.find(({ m }) => m.verb === "Play" && m.mode === 1);
  const targetActions = selected.filter(
    ({ m }) =>
      m.verb === "Play" &&
      !m.mode &&
      (m.target !== g.actor || [41, 42].includes(m.card![2])) &&
      ![21, 22].includes(m.card![2]),
  );
  const target =
    targetActions.length && g.choices[chosen]?.verb === "Play"
      ? g.choices[chosen]
      : null;
  const canAim = (seat: number) =>
    canMove && targetActions.some(({ m }) => m.target === seat);
  const hero = (seat: number) => (
    <Hero
      g={displayPlayers ? { ...g, players: displayPlayers } : g}
      seat={seat}
      portrait={
        seat === g.sj
          ? appearance(g.hero, portraits).portrait
          : g.rival
            ? appearance(g.rival, portraits).portrait
            : "/art/" + skin.blank + ".jpg"
      }
      aim={canAim(seat)}
      chosen={!busy && !!target && (!!target.mode || target.target === seat)}
      targeted={targets.includes(seat)}
      pick={() => {
        if (target && !target.mode && target.target === seat) {
          choose(-1);
          return;
        }
        if (target && !target.mode && both) {
          choose(both.i);
          return;
        }
        const wanted = target?.mode ? 1 - seat : seat;
        choose(targetActions.find(({ m }) => m.target === wanted)!.i);
      }}
    />
  );
  const finishCue = (id: string) =>
    showCues((prev) => prev.filter((c) => c.id !== id));
  const hand = order.cards;
  const stored = hand.filter((c) => c.card[0] === 7).length;
  const mode = g.total != null ? "录像回放" : g.watch ? "观战模式" : "武将练习";
  const settings = (skin: boolean) => {
    if (!skin) {
      configure(true);
      window.scrollTo(0, 0);
      return;
    }
    fold(false);
    show("设置");
  };
  const gear = g.public.filter(
    (c) => c[0] === 5 && c[1] === (g.sj === g.actor ? 1 : 2),
  );
  const instruction: Record<number, string> = {
    5: "请选择目标角色的一张牌",
    6: "是否将木牛流马移交给对手？",
    7: g.context[0]?.[2] === 22 ? "请打出一张闪" : "请打出一张杀",
    8: "请选一张手牌展示",
    9: "请弃置一张相同花色的手牌，或点取消",
    10: "五谷丰登，请选择一张牌",
    11: "是否发动朱雀羽扇？",
    13: "是否再使用一张杀？",
    14: "是否发动寒冰剑？",
    15: "请选择要弃置的坐骑",
    17: "请使用桃或酒自救",
  };
  const skillTip = poxi?.hint ?? skillHint(g, discard.length);
  const tip = end
    ? prompt
    : skillTip
      ? skillTip
      : multi
        ? (g.decision === 18
            ? "丈八蛇矛，请选择"
            : g.decision === 16
              ? "贯石斧，请弃置"
              : "弃置") +
          (needed - discard.length) +
          "张牌"
        : both && chosen < 0
          ? recast
            ? "直接重铸，或选择一至两名角色作为铁索连环的目标"
            : "选择一至两名角色作为铁索连环的目标"
          : focus || chosen >= 0
            ? chosen >= 0
              ? "确认" + describe(g, g.choices[chosen])
              : targetActions.length
                ? "请选择目标角色"
                : "请选择用法"
            : g.skill === "Yinghun"
              ? g.ai
                ? prompt
                : "是否发动「英魂」，令对手摸牌后弃牌？"
              : g.decision === 2 && !g.ai
                ? "出牌阶段，请选择一张卡牌"
                : g.decision === 12 && !g.ai
                  ? "成为杀的目标，请使用一张闪"
                  : g.decision === 4 && !g.ai
                    ? "是否使用无懈可击？"
                    : (!g.ai && instruction[g.decision]) || prompt;
  const reset = () => {
    markDiscard([]);
    select(0);
    choose(-1);
  };
  const clickCard = (ref: number) => {
    if (multi) {
      markDiscard((prev) =>
        prev.includes(ref)
          ? prev.filter((x) => x !== ref)
          : [...prev, ref].slice(-needed),
      );
      return;
    }
    if (focus === ref) {
      reset();
      return;
    }
    select(ref);
    const valid = moves.filter(({ m }) => m.ref === ref);
    const uses = valid.filter(({ m }) => m.verb === "Play");
    const primary = uses.length ? uses : valid;
    const first = primary[0]?.m;
    const selfUse = first?.target === g.actor && first.card?.[2] !== 41;
    const automatic =
      first?.verb !== "Play" ||
      autoTarget ||
      selfUse ||
      [21, 22].includes(first.card?.[2] ?? 0);
    choose(primary.length === 1 && automatic ? primary[0].i : -1);
  };
  const confirm = () => {
    if (!canMove) return;
    if (exchange && !discard.length) {
      const action = moves.find(({ m }) => m.verb === "Confirm");
      if (action) next(action.i);
    } else if (multi && (exchange || discard.length === needed)) {
      const i = g.choices.findIndex((m) => m.ref === discard[0]);
      if (i >= 0)
        send(
          "step?revision=" + g.index + "&index=" + i,
          {},
          {
            picks: exchange
              ? [...discard.slice(1), "Confirm"]
              : discard.slice(1),
          },
        );
    } else if (chosen >= 0) next(chosen);
    else if (recast) next(recast.i);
  };
  const cancel = () => {
    if (!canMove) return;
    if (focus || discard.length || chosen >= 0) reset();
    else if (responsePass) next(responsePass.i);
  };
  const campAction = moves.find(({ m }) => m.verb === "Invoke" && m.skill === "Jieying");
  const opening = !end && g.skill === "Yinghun" && !g.ai;
  const phase = end
    ? "对局结束"
    : g.skill === "Yinghun"
      ? "准备阶段"
      : g.decision === 2
        ? "出牌阶段"
        : g.decision === 3
          ? "弃置牌"
          : g.decision === 0
            ? "对方行动"
            : stageName;
  const table = (
    <main
      hidden={configuring}
      className={
        "duel" + (folded ? " folded" : "") + (speed >= fastSpeed ? " fast" : "")
      }
      data-effects={skin.effects}
      ref={board}
      onContextMenu={(e) => {
        if (
          canMove &&
          !(e.target as Element).closest("aside, input,select") &&
          (focus || discard.length || chosen >= 0)
        ) {
          e.preventDefault();
          reset();
        }
      }}
    >
      <div
        className={
          skin.background === "cloud" ? "landscape cloud" : "landscape"
        }
        style={{
          backgroundImage:
            skin.background === "cloud"
              ? "url(/table/cloud.webp)"
              : "url(/art/" + skin.background + ".jpg)",
        }}
      />
      <TopBar
        match={matchID}
        active={active && !configuring && !end}
        mode={mode}
        mixer={
          <Mixer audio={audio}>
            <select
              aria-label="背景音乐曲目"
              value={skin.music}
              onChange={(e) => chooseMusic(e.target.value)}
            >
              {Object.entries(skins.music).map(([id, text]) => (
                <option key={id} value={id}>
                  {id ? text : "背景音乐关闭"}
                </option>
              ))}
            </select>
          </Mixer>
        }
        settings={settings}
        navigation={navigation(true)}
      />
      <link rel="preload" href="/art/back.png" as="image" />
      <div className="desk">
        <Deck g={g} />
        {hero(1 - g.sj)}
        {!!harvest.length && (
          <HarvestPanel
            g={g}
            slots={harvest}
            canMove={canMove && pickingHarvest}
            pick={(action, slot) => next(action, undefined, slot)}
          />
        )}
        {g.watch && <OpponentHand g={g} />}
        {activeArrange && (
          <ArrangeCards
            game={g}
            view={activeArrange}
            focus={focus}
            select={clickCard}
            place={canMove ? placeArrange : undefined}
            disabled={!canMove || !!visualArrange}
          />
        )}
        <div className="resolution">
          <div className="skillNotices">
            {cues
              .filter((c) => isSkill(c.event[0]))
              .map((cue) => (
                <SkillNotice key={cue.id} cue={cue} game={g} done={finishCue} />
              ))}
          </div>
          <div
            style={
              {
                "--speed": speed,
                "--gaps": Math.max(1, history.length - 1),
              } as React.CSSProperties
            }
            className={"used" + (!busy && g.decision === 2 ? " settled" : "")}
            aria-label="最近公开牌"
          >
            {(!opening || busy) &&
              history.map(({ face, caption, id, turning, success }) => (
                <div className="played" data-motion={id} key={id}>
                  {turning ? (
                    <span className="judgeFlip" aria-hidden="true">
                      <Face />
                      <Face card={face} />
                    </span>
                  ) : (
                    <Face card={face} />
                  )}
                  <span className="caption" data-success={success}>
                    {success == null
                      ? caption
                      : success
                        ? "判定成功"
                        : "判定失败"}
                  </span>
                </div>
              ))}
          </div>
          {!!g.context.length &&
            !busy &&
            !history.some((h) => label(h.face) === label(g.context[0])) && (
              <div className="revealed">{g.context.map(label).join(" ")}</div>
            )}
        </div>
        <div className="orders">
          {inspect && !end && (
            <Poxi
              game={g}
              picks={discard}
              pick={clickCard}
              disabled={!canMove}
            />
          )}
          <strong aria-live="polite">
            {busy && !(running && (autoPlay || g.ai))
              ? "结算中…"
              : autoPlay && !end && !g.ai
                ? "随机托管中 · " + prompt
                : g.ai && !end
                  ? prompt
                  : tip}
          </strong>
          {!g.ai && !end && (
            <div className="redline" key={g.index} aria-hidden="true" />
          )}
          <div
            onPointerDownCapture={(e) => {
              if (
                !canMove ||
                reducedMotion.matches ||
                !(e.target as Element).closest("button:disabled")
              )
                return;
              const tip = board.current?.querySelector(".orders strong");
              tip?.getAnimations().forEach((a) => a.cancel());
              tip?.animate([{ color: "#fff" }, { color: "#f1564e" }], {
                duration: 170,
                iterations: 4,
                direction: "alternate",
              });
            }}
            className={
              "ordersRow" + (end ? " matchEnd" : opening || g.choice === "Effect" ? " chooseSkill" : "")
            }
          >
            {end ? (
              <>
                <button
                  onClick={() => options && start(options.match, options.draft)}
                  disabled={busy}
                >
                  再来一局
                </button>
                <button
                  title="交换先后手，再来一局"
                  disabled={busy || !options}
                  onClick={() => {
                    if (!options) return;
                    const { match, draft } = swapSeats(options.match, options.draft);
                    start(match, draft);
                  }}
                >
                  换先后手
                </button>
                <button onClick={() => settings(false)} disabled={busy}>
                  重新选将
                </button>
                <button
                  disabled={busy}
                  onClick={() => {
                    run(false);
                    send("replay", {});
                  }}
                >
                  回放本局
                </button>
              </>
            ) : g.ai || pickingHarvest ? null : skillChoice ? (
              <SkillChoice
                game={g}
                focus={focus}
                play={next}
                disabled={!canMove}
              />
            ) : campAction && pass ? (
              <>
                <button disabled={!canMove} onClick={() => next(campAction.i)}>
                  移营给{who(g, 1 - g.actor)}
                </button>
                <button
                  disabled={!canMove}
                  className="skip"
                  onClick={() => next(pass.i)}
                >
                  保留营
                </button>
              </>
            ) : opening ? (
              direct.map(({ m, i }) => (
                <button
                  key={i}
                  disabled={!canMove}
                  className={m.verb === "Pass" ? "skip" : ""}
                  onClick={() => next(i)}
                >
                  {m.verb === "Pass"
                    ? "跳过"
                    : m.verb === "DrawMany"
                      ? "摸 " + x + " 弃一"
                      : "摸一弃 " + x}
                </button>
              ))
            ) : (
              <>
                {recast && !target && (
                  <button
                    className="recast"
                    disabled={!canMove}
                    onClick={() => next(recast.i)}
                  >
                    重铸
                  </button>
                )}
                {!!alternatives.length && (!busy || (panel && !visualHand)) && (
                  <div className={panel ? "methods chooser" : "methods"}>
                    {alternatives.map(({ m, i }) => (
                      <button
                        key={i}
                        disabled={!canMove}
                        className={chosen === i ? "picked" : ""}
                        aria-pressed={chosen === i}
                        title={describe(g, m)}
                        onClick={(e) =>
                          panel
                            ? next(
                                i,
                                center(
                                  board.current!,
                                  e.currentTarget.querySelector(".face"),
                                ),
                              )
                            : choose(chosen === i ? -1 : i)
                        }
                      >
                        {panel ? (
                          <>
                            <Face card={m.card} />
                            <span>
                              {m.verb === "Hidden"
                                ? "随机手牌"
                                : m.card?.[0] === 5
                                  ? "装备区"
                                  : "判定区"}
                            </span>
                          </>
                        ) : m.verb === "Store" ? (
                          "木牛流马"
                        ) : m.verb === "Activate" ? (
                          "发动" +
                          (g.decision === 2 || m.target !== g.actor
                            ? "丈八蛇矛"
                            : [7, 12].includes(g.decision)
                              ? "八卦阵"
                              : phases[g.decision])
                        ) : (
                          describe(g, m)
                        )}
                      </button>
                    ))}
                  </div>
                )}
                <button
                  disabled={
                    !canMove ||
                    (exchange && !discard.length && !moves.some(({ m }) => m.verb === "Confirm")) ||
                    (!exchange &&
                      (multi
                        ? discard.length !== needed
                        : chosen < 0 && !recast))
                  }
                  onClick={confirm}
                >
                  {inspect
                    ? "确定弃置"
                    : g.skill === "Zhiheng" ? "确认制衡"
                    : exchange
                      ? discard.length || g.remaining
                        ? "确认置换"
                        : "不置换"
                      : "确定"}
                </button>
                <button
                  className="cancel"
                  disabled={
                    !canMove ||
                    (!focus && !responsePass && !discard.length && chosen < 0)
                  }
                  onClick={cancel}
                >
                  {inspect && !discard.length ? "不弃牌" : "取消"}
                </button>
                {g.decision === 2 && !focus && chosen < 0 && (
                  <button
                    className="skip finish"
                    disabled={!canMove || !pass}
                    onClick={() => pass && next(pass.i)}
                  >
                    结束
                  </button>
                )}
              </>
            )}
          </div>
        </div>
      </div>
      <div className="rack">
        <div className="quickTools">
          {(tools || autoPlay) && (
            <>
              {!g.watch && !end && (
                <button
                  title={autoPlay ? "取消随机托管" : "托管后将随机选择合法动作"}
                  aria-label={autoPlay ? "取消托管" : "随机托管"}
                  className={autoPlay ? "release" : "trust"}
                  onClick={() => {
                    reset();
                    setAutoPlay(!autoPlay);
                    run(true);
                  }}
                />
              )}
              <button className="quickSettings" onClick={() => settings(false)}>
                选将
              </button>
            </>
          )}
          {!autoPlay && (
            <button
              className={tools ? "collapse" : "expand"}
              title={tools ? "收起工具" : "展开工具"}
              onClick={() => showTools(!tools)}
            />
          )}
        </div>
        <div className="phase" data-stage={end ? 0 : g.decision}>
          {phase}
        </div>
        <div
          style={{ "--speed": speed } as React.CSSProperties}
          className={"equipment" + equipmentLayout(gear)}
        >
          {["武器", "防具", "进攻马", "防御马", "宝物"].map((slot, i) => {
            const c = gear.find((c) => c[6] === i);
            const action =
              c &&
              moves.find(
                ({ m }) =>
                  m.card?.[0] === 5 && m.card[1] === 1 && m.card[6] === i,
              );
            return (
              <button
                key={slot}
                data-slot={i}
                disabled={!canMove || !action}
                className={
                  c
                    ? "owned" +
                      (action &&
                      (focus === action.m.ref || discard.includes(action.m.ref))
                        ? " picked"
                        : "")
                    : ""
                }
                title={c ? label(c) : slot}
                aria-label={c ? label(c) : slot}
                onClick={() => clickCard(action!.m.ref)}
              >
                {c && <Equipment key={label(c)} card={c} />}
              </button>
            );
          })}
        </div>
        <div
          className="mycards"
          {...order.handlers}
          data-locked={busy || autoPlay || g.watch}
          style={
            {
              "--gaps": Math.max(1, hand.length - 1),
              "--stash-count": stored,
            } as React.CSSProperties
          }
        >
          {stored > 0 && <span className="stash" aria-label="木牛流马" />}
          {hand.map(({ card: c, index: i, id }, pos) => {
            const ref = g.refs[i],
              raised =
                (!!ref && (focus === ref || discard.includes(ref))) || !!c[9];
            const usable =
              canMove &&
              (poxi
                ? poxi.canPick(ref, c)
                : moves.some(({ m }) => m.ref === ref));
            return (
              <button
                title={label(c)}
                key={id}
                aria-label={label(c)}
                data-index={i}
                data-motion={"hand-" + i}
                aria-pressed={raised}
                disabled={!usable}
                className={
                  "handCard " +
                  (pos === stored - 1 ? "lastStored " : "") +
                  (raised
                    ? "lift"
                    : usable
                      ? "ready"
                      : g.watch || busy || g.ai || opening || autoPlay
                        ? ""
                        : "dim")
                }
                onClick={() => {
                  if (!order.dragged.current) clickCard(ref);
                }}
              >
                <Face card={c} />
              </button>
            );
          })}
          {!hand.length && <small>暂无手牌</small>}
        </div>
        <div className="abilities">
          {order.canSort && !g.watch && (
            <button className="sortHand" disabled={busy} onClick={order.sort}>
              整理手牌
            </button>
          )}
          <HeroSkills game={g} canMove={canMove} play={next} />
        </div>
      </div>
      {hero(g.sj)}
      <button
        className="fold"
        title={folded ? "展开战报" : "收起战报"}
        onClick={() => fold(!folded)}
      />
      <aside className="ledger" hidden={folded}>
        <div className="seats">
          {[0, 1].map((seat) => (
            <span
              key={seat}
              className={!end && g.actor === seat ? "acting" : ""}
              title={who(g, seat)}
            >
              <b>{seat === 0 ? "先" : "后"}</b>
              {seat === g.sj ? heroName(g.hero) : g.rival ? heroName(g.rival) : "白板"}
            </span>
          ))}
        </div>
        {g.watch && (winRate != null || g.versions?.some((v) => v != null)) && (
          <div
            className="winGauge"
            title="辅助价值头估计的第一视角实时胜率（平局计半分）"
            aria-label={who(g, g.sj) + "实时胜率"}
          >
            <div className="winGaugeHead">
              <span>{who(g, g.sj)}胜率</span>
              <b>{winRate != null ? pct(winRate) : "—"}</b>
              <b className="awayRate">{winRate != null ? pct(1 - winRate) : "—"}</b>
            </div>
            <div className="winGaugeTrack" aria-hidden="true">
              <i style={{ width: (winRate ?? 0.5) * 100 + "%" }} />
            </div>
          </div>
        )}
        {(g.ai || g.total != null || autoPlay) && (
          <section className="playback" aria-label="演播控制">
            {g.total != null && (
              <ReplayScrubber
                key={matchID}
                index={g.index}
                total={g.total}
                busy={busy}
                pause={() => run(false)}
                jump={(n) => send("seek?position=" + n)}
              />
            )}

            {!end && !autoPlay && (
              <div className="playActions">
                <button
                  onClick={() => {
                    setAutoPlay(false);
                    run(!running);
                  }}
                  disabled={g.index === g.total}
                >
                  {running ? <Pause /> : <Play />}
                  {running ? "暂停" : "自动演播"}
                </button>
                <button
                  disabled={busy || g.index === g.total}
                  onClick={() => {
                    setAutoPlay(false);
                    run(false);
                    next();
                  }}
                >
                  <StepForward />
                  单步
                </button>
              </div>
            )}
            {!end && <PlaybackSpeed speed={speed} change={setSpeed} />}
            {!end && speed >= fastSpeed && (
              <FastProgress key={speed} index={g.index} running={running} />
            )}
          </section>
        )}
        <div className="tabs">
          {["牌局", "节奏", "设置"].map((t) => (
            <button
              className={tab === t ? "on" : ""}
              key={t}
              onClick={() => show(t)}
            >
              {t}
            </button>
          ))}
        </div>
        <div className={tab === "牌局" ? "book logBook" : "book"} key={tab}>
          {tab === "节奏" ? (
            <PaceSettings pace={pace} change={changePace} speed={speed} />
          ) : tab === "设置" ? (
            <>
              <section className="panel">
                <button
                  className="primary full"
                  onClick={() => settings(false)}
                >
                  <Swords /> 开局设置
                </button>
                <h3>操作</h3>
                <label className="targetPref">
                  <input
                    type="checkbox"
                    checked={autoTarget}
                    onChange={(e) => setAutoTarget(e.target.checked)}
                  />
                  自动选择唯一目标
                </label>
                <h3>画面与音乐</h3>
                <div className="grid2">
                  {[...new Set([g.hero, g.rival])].map(
                    (id) =>
                      id && (
                        <label key={id}>
                          {heroName(id)}形象
                          <select
                            value={portraits[id] ?? 0}
                            onChange={(e) =>
                              setPortraits({
                                ...portraits,
                                [id]: +e.target.value,
                              })
                            }
                          >
                            {profile(id).skins.map((s, i) => (
                              <option key={s.portrait} value={i}>
                                {s.name}
                              </option>
                            ))}
                          </select>
                        </label>
                      ),
                  )}
                  {(Object.keys(skins) as (keyof typeof skins)[])
                    .filter((k) => !g.rival || k !== "blank")
                    .map((k) => (
                      <label key={k}>
                        {skinLabels[k]}
                        <select
                          value={skin[k]}
                          onChange={(e) =>
                            k === "music"
                              ? chooseMusic(e.target.value)
                              : setSkin({ ...skin, [k]: e.target.value })
                          }
                        >
                          {Object.entries(skins[k]).map(([id, label]) => (
                            <option key={id} value={id}>
                              {label}
                            </option>
                          ))}
                        </select>
                      </label>
                    ))}
                </div>
              </section>
            </>
          ) : (
            <>
              <BattleLog key={matchID} g={g} logs={logs} prompt={prompt} />
              <section className="decisionPanel" aria-label="当前决策">
                <h3>
                  <Activity />
                  当前决策 <small>{g.choices.length} 项</small>
                </h3>
                <div className="decisions" key={g.index}>
                  {g.choice !== "Arrange" &&
                    [4, 5].map((stage) => {
                      const remembered = g.viewed.filter(
                        ({ card }) => card[9] === stage,
                      );
                      return (
                        remembered.length > 0 && (
                          <p className="remembered" key={stage}>
                            {stage === 4 ? "已知牌顶" : "已知牌底"}　
                            {remembered
                              .map(({ card }) => label(card))
                              .join(" · ")}
                          </p>
                        )
                      );
                    })}
                  {!g.choices.length && <p>{end ? prompt : "等待对方操作"}</p>}
                  {[...g.choices]
                    .sort((a, b) => Number(!!b.preferred) - Number(!!a.preferred) || (b.probability ?? 0) - (a.probability ?? 0))
                    .map((m, i) => (
                      <div
                        className={
                          "prob" +
                          (g.ai &&
                          m.probability != null &&
                          i === 0 &&
                          g.policy === "argmax"
                            ? " best"
                            : "")
                        }
                        key={i}
                        style={{
                          backgroundSize: pct(m.probability ?? 0) + " 100%",
                        }}
                      >
                        <span>{describe(g, m).replace("X", String(x))}</span>
                        <b>
                          {m.probability == null
                            ? g.total != null
                              ? "回放"
                              : g.ai
                                ? "随机"
                                : "手动"
                            : pct(m.probability)}
                        </b>
                      </div>
                    ))}
                </div>
              </section>
            </>
          )}
        </div>
      </aside>
      {active && !reducedMotion.matches && (
        <iframe
          className="skeletonStage"
          onLoad={prepare}
          title="对局动画"
          aria-hidden="true"
          tabIndex={-1}
          src="/table/fx/stage.html"
        />
      )}
      <FxCanvas ref={fx} speedMult={speed >= fastSpeed ? 5 : speed} />
      <div className="flights">
        {cues
          .filter((c) => !isSkill(c.event[0]))
          .map((cue) => (
            <Flight key={cue.id} cue={cue} done={finishCue} />
          ))}
      </div>
    </main>
  );
  return (
    <>
      {setup}
      {table}
    </>
  );
}
