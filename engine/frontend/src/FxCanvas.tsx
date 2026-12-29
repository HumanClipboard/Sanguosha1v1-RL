import React, {
  useEffect,
  useImperativeHandle,
  useRef,
  forwardRef,
} from "react";

const direction = new Image();
direction.src = "/table/seatui_directline.webp";

export interface FxPoint {
  x: number;
  y: number;
}

export interface FxCommand {
  kind:
    | "beam"
    | "slash"
    | "fire"
    | "thunder"
    | "shield"
    | "heal"
    | "bagua"
    | "wuxie"
    | "popup";
  from?: FxPoint;
  to: FxPoint;
  color?: string;
  text?: string;
  subtext?: string;
  durationMs?: number;
}

export interface FxCanvasHandle {
  emit: (cmd: FxCommand) => void;
  clear: () => void;
}

interface FxCanvasProps {
  /** Global playback speed multiplier — all canvas animations scale uniformly with this! */
  speedMult?: number;
  /** When paused during replay, freeze active VFX smoothly */
  paused?: boolean;
}

interface ActiveFx {
  cmd: FxCommand;
  elapsed: number;
  duration: number;
  seed: number;
  particles: {
    x: number;
    y: number;
    vx: number;
    vy: number;
    size: number;
    color: string;
  }[];
}

export const FxCanvas = forwardRef<FxCanvasHandle, FxCanvasProps>(
  function FxCanvas({ speedMult = 1, paused = false }, ref) {
    const canvasRef = useRef<HTMLCanvasElement | null>(null);
    const fxListRef = useRef<ActiveFx[]>([]);
    const rafRef = useRef<number>(0);
    const requestFrame = useRef(() => {});
    const speedRef = useRef(speedMult);
    speedRef.current = speedMult;
    const pausedRef = useRef(paused);
    pausedRef.current = paused;

    useImperativeHandle(ref, () => ({
      clear: () => {
        fxListRef.current = [];
        requestFrame.current();
      },
      emit: (cmd: FxCommand) => {
        const tx = cmd.to.x;
        const ty = cmd.to.y;

        const defaultDur: Record<FxCommand["kind"], number> = {
          beam: 1000,
          slash: 480,
          fire: 700,
          thunder: 660,
          shield: 540,
          heal: 760,
          bagua: 760,
          wuxie: 720,
          popup: 980,
        };
        const duration = cmd.durationMs ?? defaultDur[cmd.kind];

        const particles: ActiveFx["particles"] = [];
        const count =
          cmd.kind === "fire"
            ? 30
            : cmd.kind === "heal"
              ? 20
              : cmd.kind === "slash"
                ? 14
                : 0;

        for (let i = 0; i < count; i++) {
          const ang = Math.random() * Math.PI * 2;
          const spd = 1.4 + Math.random() * 4.2;
          if (cmd.kind === "fire") {
            particles.push({
              x: tx + (Math.random() - 0.5) * 56,
              y: ty + (Math.random() - 0.5) * 38,
              vx: (Math.random() - 0.5) * 2.4,
              vy: -(2.0 + Math.random() * 4.2),
              size: 3 + Math.random() * 6,
              color: i % 2 === 0 ? "#ff6b1a" : "#ffd25a",
            });
          } else if (cmd.kind === "heal") {
            particles.push({
              x: tx + (Math.random() - 0.5) * 80,
              y: ty + 30 + Math.random() * 24,
              vx: (Math.random() - 0.5) * 1.0,
              vy: -(1.4 + Math.random() * 2.6),
              size: 3 + Math.random() * 4.5,
              color: i % 3 === 0 ? "#ffe58f" : "#3de085",
            });
          } else if (cmd.kind === "slash") {
            particles.push({
              x: tx,
              y: ty,
              vx: Math.cos(ang) * spd * 1.5,
              vy: Math.sin(ang) * spd * 1.5,
              size: 2 + Math.random() * 3.5,
              color: i % 2 === 0 ? "#ff3b30" : "#ffd57a",
            });
          }
        }

        if (fxListRef.current.length > 28) {
          fxListRef.current.splice(0, fxListRef.current.length - 20);
        }
        requestFrame.current();
        fxListRef.current.push({
          cmd,
          elapsed: 0,
          duration,
          seed: Math.random() * 1000,
          particles,
        });
      },
    }));

    useEffect(() => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      const resize = () => {
        const parent = canvas.parentElement;
        if (!parent) return;
        const w = parent.clientWidth;
        const h = parent.clientHeight;
        const dpr = Math.min(
          window.devicePixelRatio || 1,
          2,
          1920 / w,
          1080 / h,
        );
        canvas.width = Math.max(1, Math.floor(w * dpr));
        canvas.height = Math.max(1, Math.floor(h * dpr));
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      };

      resize();
      const ro = new ResizeObserver(resize);
      if (canvas.parentElement) ro.observe(canvas.parentElement);

      let lastNow = performance.now();

      const tick = (now: number) => {
        const rawDt = Math.min(60, Math.max(0, now - lastNow));
        lastNow = now;
        const effScale = pausedRef.current ? 0 : speedRef.current;
        const dt = rawDt * effScale;

        const w = canvas.clientWidth;
        const h = canvas.clientHeight;
        ctx.clearRect(0, 0, w, h);

        const alive: ActiveFx[] = [];
        for (const fx of fxListRef.current) {
          // A fast impact may last less than a display refresh. Give it a
          // visible first frame without holding up the next engine decision.
          const delta =
            fx.elapsed === 0 ? Math.min(dt, fx.duration * 0.35) : dt;
          fx.elapsed += delta;
          const t = fx.elapsed / fx.duration;
          if (t >= 1) continue;
          alive.push(fx);
          drawFx(ctx, fx, t, delta / 16.667, w, h);
        }
        fxListRef.current = alive;
        rafRef.current = alive.length ? requestAnimationFrame(tick) : 0;
      };
      requestFrame.current = () => {
        if (!rafRef.current) {
          lastNow = performance.now();
          rafRef.current = requestAnimationFrame(tick);
        }
      };
      return () => {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = 0;
        requestFrame.current = () => {};
        ro.disconnect();
      };
    }, []);

    return <canvas ref={canvasRef} className="fx-canvas" />;
  },
);

function drawFx(
  ctx: CanvasRenderingContext2D,
  fx: ActiveFx,
  t: number,
  stepFactor: number,
  w: number,
  h: number,
) {
  const { cmd } = fx;
  const sx = cmd.from?.x ?? w * 0.5;
  const sy = cmd.from?.y ?? h * 0.5;
  const tx = cmd.to.x;
  const ty = cmd.to.y;

  ctx.save();

  if (cmd.kind === "beam") {
    // Zii.startLineTween / qii.UpdateWidth: grow, then retract the tail.
    const progress = Math.min(1, 1.2 * Math.sin((t % 0.5) * Math.PI));
    const length = Math.hypot(tx - sx, ty - sy);
    const tail = t < 0.5 ? 0 : progress * length;
    const width = t < 0.5 ? progress * length : length - tail;
    const height = Math.max(6, Math.min(w / 1600, h / 908) * 12);
    ctx.translate(sx, sy);
    ctx.rotate(Math.atan2(ty - sy, tx - sx));
    if (direction.naturalWidth && width > 0)
      ctx.drawImage(direction, tail, -height / 2, width, height);
  } else if (cmd.kind === "slash") {
    const prog = Math.min(1, t / 0.34);
    const alpha = t < 0.5 ? 1 : (1 - t) / 0.5;
    ctx.globalAlpha = alpha;
    const len = 132;
    const x1 = tx - len * 0.52;
    const y1 = ty - len * 0.44;
    const x2 = x1 + len * prog;
    const y2 = y1 + len * 0.86 * prog;

    ctx.strokeStyle = "#ff2f26";
    ctx.shadowColor = "#ff2f26";
    ctx.shadowBlur = 22;
    ctx.lineWidth = 9 * (1 - t * 0.45);
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();

    ctx.strokeStyle = "#fff9e8";
    ctx.lineWidth = 3 * (1 - t * 0.35);
    ctx.stroke();

    for (const p of fx.particles) {
      p.x += p.vx * stepFactor;
      p.y += p.vy * stepFactor;
      const damp = Math.pow(0.94, stepFactor);
      p.vx *= damp;
      p.vy *= damp;
      ctx.fillStyle = p.color;
      ctx.globalAlpha = Math.max(0, 1 - t * 1.2);
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.size * (1 - t * 0.6), 0, Math.PI * 2);
      ctx.fill();
    }
  } else if (cmd.kind === "fire") {
    const alpha = t < 0.6 ? 1 : (1 - t) / 0.4;
    const rad = 22 + t * 84;
    const g = ctx.createRadialGradient(tx, ty, 6, tx, ty, rad);
    g.addColorStop(0, `rgba(255,244,180,${alpha * 0.9})`);
    g.addColorStop(0.45, `rgba(255,95,22,${alpha * 0.72})`);
    g.addColorStop(1, "rgba(180,20,0,0)");
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(tx, ty, rad, 0, Math.PI * 2);
    ctx.fill();

    for (const p of fx.particles) {
      p.x += p.vx * stepFactor;
      p.y += p.vy * stepFactor;
      ctx.globalAlpha = Math.max(0, 1 - t);
      ctx.fillStyle = p.color;
      ctx.shadowColor = "#ff5500";
      ctx.shadowBlur = 10;
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.size * (1 - t * 0.7), 0, Math.PI * 2);
      ctx.fill();
    }
  } else if (cmd.kind === "thunder") {
    const flash = t < 0.16 ? (1 - t / 0.16) * 0.2 : 0;
    if (flash > 0) {
      ctx.fillStyle = `rgba(170, 220, 255, ${flash})`;
      ctx.fillRect(0, 0, w, h);
    }
    const alpha = t < 0.45 ? 1 : (1 - t) / 0.55;
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = "#7ce8ff";
    ctx.shadowColor = "#42b8ff";
    ctx.shadowBlur = 22;
    ctx.lineWidth = 4.5;
    ctx.beginPath();
    let bx = tx + Math.sin(fx.seed) * 32;
    let by = 0;
    ctx.moveTo(bx, by);
    const segs = 9;
    for (let i = 1; i <= segs; i++) {
      const frac = i / segs;
      const jitter = i === segs ? 0 : Math.sin(fx.seed * 7 + i * 19.3) * 30;
      bx = tx + jitter;
      by = ty * frac;
      ctx.lineTo(bx, by);
    }
    ctx.stroke();

    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.strokeStyle = "#9aefff";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.arc(tx, ty, 16 + t * 68, 0, Math.PI * 2);
    ctx.stroke();
  } else if (cmd.kind === "shield") {
    const alpha = 1 - t;
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = "#62d6ff";
    ctx.shadowColor = "#3ab4ff";
    ctx.shadowBlur = 16;
    ctx.lineWidth = 5 * (1 - t * 0.5);
    ctx.beginPath();
    ctx.arc(tx, ty, 30 + t * 50, -Math.PI * 0.8, Math.PI * 0.8);
    ctx.stroke();
  } else if (cmd.kind === "heal") {
    const alpha = t < 0.65 ? 1 : (1 - t) / 0.35;
    const g = ctx.createRadialGradient(tx, ty, 4, tx, ty, 74);
    g.addColorStop(0, `rgba(110,255,168,${alpha * 0.48})`);
    g.addColorStop(1, "rgba(40,180,95,0)");
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(tx, ty, 74, 0, Math.PI * 2);
    ctx.fill();

    for (const p of fx.particles) {
      p.x += p.vx * stepFactor;
      p.y += p.vy * stepFactor;
      ctx.globalAlpha = Math.max(0, 1 - t);
      ctx.fillStyle = p.color;
      ctx.shadowColor = "#42e687";
      ctx.shadowBlur = 8;
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.size * (1 - t * 0.5), 0, Math.PI * 2);
      ctx.fill();
    }
  } else if (cmd.kind === "bagua") {
    const alpha = t < 0.7 ? 0.95 : (1 - t) / 0.3;
    ctx.translate(tx, ty);
    ctx.rotate(t * Math.PI * 2.5);
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = "#f5cf7b";
    ctx.shadowColor = "#d9a853";
    ctx.shadowBlur = 16;
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.arc(0, 0, 44, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    for (let i = 0; i < 8; i++) {
      const a = (i * Math.PI) / 4;
      const px = Math.cos(a) * 56;
      const py = Math.sin(a) * 56;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.stroke();
  } else if (cmd.kind === "wuxie") {
    const alpha = 1 - t;
    const rad = 26 + t * 96;
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = "#f5cf7b";
    ctx.shadowColor = "#d9a853";
    ctx.shadowBlur = 20;
    ctx.lineWidth = 4;
    ctx.beginPath();
    for (let i = 0; i < 6; i++) {
      const a = (i * Math.PI) / 3 + t * 0.5;
      const px = tx + Math.cos(a) * rad;
      const py = ty + Math.sin(a) * rad;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.stroke();
  } else if (cmd.kind === "popup" && cmd.text) {
    const lift = t * 52;
    const scale =
      t < 0.18
        ? 0.62 + (t / 0.18) * 0.62
        : t < 0.35
          ? 1.24 - ((t - 0.18) / 0.17) * 0.24
          : 1;
    const alpha = t < 0.65 ? 1 : (1 - t) / 0.35;
    ctx.translate(tx, ty - 14 - lift);
    ctx.scale(scale, scale);
    ctx.globalAlpha = alpha;
    ctx.font = "900 38px 'STKaiti', 'KaiTi', 'Noto Serif SC', serif";
    ctx.textAlign = "center";
    ctx.lineWidth = 6;
    ctx.strokeStyle = "rgba(12, 6, 4, 0.92)";
    ctx.strokeText(cmd.text, 0, 0);
    ctx.fillStyle = cmd.color || "#ff4d42";
    ctx.shadowColor = cmd.color || "#ff4d42";
    ctx.shadowBlur = 14;
    ctx.fillText(cmd.text, 0, 0);
    if (cmd.subtext) {
      ctx.font = "700 13px 'Microsoft YaHei', sans-serif";
      ctx.lineWidth = 3;
      ctx.strokeText(cmd.subtext, 0, 20);
      ctx.fillStyle = "#fceac4";
      ctx.fillText(cmd.subtext, 0, 20);
    }
  }

  ctx.restore();
}
