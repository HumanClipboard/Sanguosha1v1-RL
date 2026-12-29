import { EventRow, Game } from "./cards";
import { delayedClip } from "./judgment";
import { gear, isSlashHit, type EquipmentCue } from "./cardEffects";
import { center, dealPoint, Point, reducedMotion } from "./cardMotion";

type Stage = Window & {
  clips?: {
    clear(): void;
    prepare(names: string[]): void;
    play(
      name: string,
      x: number,
      y: number,
      scale: number,
      speed: number,
      action: string | number,
      damage?: number,
    ): Promise<void>;
  };
};
function layer(arena: HTMLElement | null) {
  const el = arena?.querySelector<HTMLIFrameElement>(".skeletonStage");
  return (el?.contentWindow as Stage | null)?.clips;
}
export function clearStage(arena: HTMLElement | null) {
  layer(arena)?.clear();
}

// Card kinds from the engine. Animation index zero matters: huosha01 starts at play3.
const basic: Record<number, string> = {
  2: "shan01",
  3: "taozi01",
  33: "huosha01",
  34: "leisha01",
  35: "jiu01",
};
const tricks: Record<number, string> = {
  19: "wugufengdeng01",
  20: "taoyuanjieyi01",
  23: "juedou01",
  24: "wuzhongshengyou01",
  25: "shunshouqianyang01",
  26: "guohechaiqiao01",
  27: "jiedaosharen",
  28: "wuxiekeji01",
  41: "huogong01",
  42: "tiesuolianhuan01",
};
// SceneFrontEffect2, separate from the small label on the playing seat.
const scenes: Record<number, string[]> = {
  19: ["EF_Plot_WGFD_01"],
  20: ["EF_Plot_TYJY_01", "EF_Plot_TYJY_02"],
  23: ["EF_Plot_juedou"],
  26: ["Plot_guohechaiqiao_01"],
  41: ["OL_PaiJu_FireAttack"],
  24: ["EF_Plot_wuzhongshengyou"],
  27: ["Plot_jiedaosharen"],
  28: ["EF_Plot_WuXieKeJi"],
  42: ["Plot_tiesuolianhuan"],
};
const onSeat: Record<number, string> = {
  19: "EF_Plot_WGFD_03",
  23: "EF_Plot_juedou_shengli",
};
function word(card: number[]) {
  const id = card[2];
  const name = id === 1 ? (card[3] >= 3 ? "hongsha01" : "heisha01") : basic[id];
  return name
    ? "skill/base/" + name
    : tricks[id]
      ? "skill/card/" + tricks[id]
      : null;
}
export function prepareStage(arena: HTMLElement | null, game: Game | null) {
  const stage = layer(arena);
  if (!arena || !game || !stage || reducedMotion.matches) return;
  const classic = arena.dataset.effects === "classic";
  const names = new Set<string>();
  for (const c of [...game.home, ...game.public, ...game.context]) {
    const file = word(c),
      id = c[2];
    if (file && (classic || !scenes[id])) names.add(file);
    if (gear[id] && c[0] === 5) names.add("skill/equip/" + gear[id].clip);
    const clip = delayedClip(id, classic);
    if (clip) names.add(clip);
    if (!classic && onSeat[id]) names.add("neweffect/" + onSeat[id]);
    if (classic && id === 42) names.add("skill/jinnang/tiesuo02");
    if (id === 11) names.add("effect/lianxuchusha");
    if (id === 3) names.add("neweffect/EFF_tao");
  }
  for (const file of [
    "fight/huihe",
    "fight/shouji",
    "fight/kouxue",
    "fight/panding",
  ])
    names.add(file);
  // Only warm large scene atlases for cards in hand or being resolved.
  if (!classic)
    for (const c of [...game.home, ...game.context])
      for (const file of scenes[c[2]] || []) names.add("neweffect/" + file);
  stage.prepare([...names]);
}
export function effects(arena: HTMLElement, g: Game, getSpeed: () => number) {
  const classic = arena.dataset.effects === "classic";
  const seat = (i: number) =>
    arena.querySelector<HTMLElement>('[data-seat="' + i + '"]');
  const at = (i: number) => center(arena, seat(i));
  const size = () => seat(g.sj)?.offsetWidth || 152;
  const anchor = (i: number) => {
    const p = at(i);
    if (i === g.sj) p.x -= size() / 2;
    else p.y += (size() * 86) / 152;
    return p;
  };
  const play = (
    file: string,
    p: Point,
    action: number | string = 0,
    scale = size() / 152,
    damage?: number,
    rate = 1,
  ) => {
    const stage = layer(arena);
    if (!stage || reducedMotion.matches) return false;
    stage
      .play(file, p.x, p.y, scale, getSpeed() * rate, action, damage)
      .catch((err) => console.warn("动画加载失败", file, err));
    return true;
  };
  const scene = (file: string, action: string | number = 0) =>
    play(
      file,
      dealPoint(arena),
      action,
      Math.min(size() / 152, arena.clientHeight / 720),
    );
  return {
    equip({ id, seat, burn }: EquipmentCue, slashes: number) {
      // On narrow screens the log overlays the desk instead of reserving
      // a column. Keep both players' equipment effects in the visible area.
      const right =
        arena.clientWidth -
        (arena.querySelector<HTMLElement>(".ledger")?.offsetWidth ?? 0);
      const margin = Math.min(right / 2, size() * 0.68);
      const scale = Math.min(size() / 152, right / 208);
      const p = anchor(seat);
      p.x = Math.min(p.x, right - margin);
      if (seat === g.sj) p.y -= size() * 0.55;
      play("skill/equip/" + gear[id].clip, p, burn ? "play2" : "play", scale);
      if (id === 11 && slashes >= 2) {
        const count = at(seat);
        count.x = Math.min(count.x - 46 * scale, right - margin);
        count.y -= 56 * scale;
        play(
          "effect/lianxuchusha",
          count,
          slashes === 2 ? "play3" : slashes === 3 ? "play2" : "play",
          scale,
          slashes >= 4 ? Math.min(99, slashes) : undefined,
        );
      }
    },
    start: () => scene("fight/kaizhanzi01"),
    applyDelayed(kind: number, target: number) {
      const clip = delayedClip(kind, classic);
      if (clip) play(clip, classic ? anchor(target) : at(target));
    },
    // PlayJudgeAnimate(3/4) anchors the stamp to the revealed card.
    judge(el: HTMLElement, success: boolean) {
      return play(
        "fight/panding",
        center(arena, el),
        success ? "play" : "play2",
        el.offsetWidth / 93,
      );
    },
    event([kind, a, b, card, n]: EventRow, source: number | undefined) {
      if (kind === "turn") return play("fight/huihe", at(a));
      if (!classic && kind === "take") {
        if (source === 19 || g.decision === 10)
          return play("neweffect/" + onSeat[19], at(b));
      }
      if (kind === "heal") {
        return play("neweffect/EFF_tao", at(b));
      }
      if (["damage", "thunder", "fire"].includes(kind)) {
        const slash = isSlashHit(a, b, source);
        if (!classic && source === 23) {
          // Victory and defeat stamps are authored 368 units above the root.
          const p = dealPoint(arena),
            scale = Math.min(size() / 152, arena.clientHeight / 720);
          p.y += 368 * scale;
          play(
            "neweffect/" + onSeat[23],
            p,
            a === g.sj ? "play" : "play2",
            scale,
          );
        }
        if (slash) play("fight/shouji", at(b));
        if (n > 1 && n < 1000)
          play(
            "fight/baojishuzhi",
            at(b),
            n <= 3 ? "play" : n <= 9 ? "play2" : n <= 99 ? "play3" : "play4",
            size() / 152,
            n,
          );
        return play("fight/kouxue", at(b));
      }
      if (card && (kind === "play" || kind === "respond")) {
        const id = card[2];
        const file = word(card);
        // ShowGameCardEffects: never overlay the classic card title on its scene.
        if (!classic && scenes[id]) {
          for (const fx of scenes[id]) scene("neweffect/" + fx);
          return true;
        }
        return file
          ? play(
              file,
              tricks[id]
                ? center(arena, arena.querySelector(".resolution"))
                : anchor(a),
            )
          : false;
      }
      return false;
    },
    chain(seat: number, linked: boolean, element?: string) {
      if (classic) {
        play(
          "skill/jinnang/tiesuo02",
          at(seat),
          linked
            ? "play"
            : element === "fire"
              ? "play4"
              : element === "thunder"
                ? "play5"
                : "play6",
        );
      } else if (element === "fire" || element === "thunder") {
        play(
          "neweffect/EF_Plot_tiesuo_02_" + (element === "fire" ? "H" : "L"),
          at(seat),
        );
      } else {
        play(
          "neweffect/Plot_tiesuolianhuan",
          at(seat),
          linked ? "play2" : "play5",
          size() / 152,
          undefined,
          linked ? 1.2 : 1,
        );
      }
    },
    finish(after: Game) {
      if (after.result >= 0 && after.result < 3)
        scene(
          "fight/" +
            (after.result === 2
              ? "pingju"
              : after.result === g.sj
                ? "shengli"
                : "shibai"),
        );
      else if (after.result < 0)
        after.players.forEach((p, i) => {
          if (p.hp <= 0 && g.players[i].hp > 0) play("fight/jiuwo", at(i));
        });
    },
  };
}
