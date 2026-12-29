// Keep Laya's global input, resize and canvas management inside this frame.
(() => {
  const L = window.Laya;
  L.Config.isAlpha = true;
  L.Config.isAntialias = false;
  L.Config.useWebGL2 = false;
  // Keep CSS coordinates on the table, cap the transparent render target on 4K screens.
  const viewport = () => {
    const k = Math.min(1, 1920 / innerWidth, 1080 / innerHeight);
    return [
      Math.max(1, Math.round(innerWidth * k)),
      Math.max(1, Math.round(innerHeight * k)),
    ];
  };
  L.init(...viewport(), L.WebGL);
  L.stage.bgColor = "none";
  L.stage.scaleMode = L.Stage.SCALE_EXACTFIT;
  window.addEventListener("resize", () => L.stage.size(...viewport()));
  L.stage.screenMode = L.Stage.SCREEN_NONE;
  L.stage.renderingEnabled = false;
  // Keep the loader's URL, events and retry handling, but finish PNG
  // decoding asynchronously before texImage2D runs on the UI thread.
  const imageLoader = L.Loader.prototype._loadHtmlImage;
  if (imageLoader && HTMLImageElement.prototype.decode) {
    L.Loader.prototype._loadHtmlImage = function (
      url,
      caller,
      complete,
      failCaller,
      fail,
    ) {
      imageLoader.call(
        this,
        url,
        caller,
        (img) =>
          img.decode().then(
            () => complete.call(caller, img),
            () => fail.call(failCaller),
          ),
        failCaller,
        fail,
      );
    };
  }
  const templates = new Map();
  let generation = 0;
  // Leave one blank frame after the final clip. Avoid clearing a full-size
  // WebGL canvas every frame while the player is thinking.
  function rest() {
    L.timer.frameOnce(2, null, () => {
      if (!L.stage.numChildren) L.stage.renderingEnabled = false;
    });
  }

  function load(name) {
    if (!templates.has(name)) {
      const spine = name === "neweffect/EFF_NanManRuQing";
      const model = spine
        ? new L.SpineTemplet(L.SpineVersion.v4_0)
        : new L.Templet();
      templates.set(
        name,
        new Promise((resolve, reject) => {
          model.once(L.Event.COMPLETE, model, () => resolve(model));
          model.once(L.Event.ERROR, model, (err) => {
            templates.delete(name);
            reject(err);
          });
          model.loadAni(name + (spine ? ".json" : ".sk"));
        }),
      );
    }
    return templates.get(name);
  }

  // playBaojiHurtEffect replaces each number in both passes of the flash.
  const digits = new Map();
  function digit(value) {
    if (!digits.has(value)) {
      const url = "../" + value + ".webp";
      digits.set(
        value,
        new Promise((resolve) =>
          L.loader.load(
            url,
            L.Handler.create(null, resolve),
            null,
            L.Loader.IMAGE,
          ),
        ),
      );
    }
    return digits.get(value);
  }
  const queue = new Set();
  let warming = false;
  const idle = window.requestIdleCallback || ((cb) => setTimeout(cb, 40));
  function warmNext() {
    if (!queue.size) {
      warming = false;
      return;
    }
    warming = true;
    idle(() => {
      if (!queue.size) {
        warming = false;
        return;
      }
      // Don't make the GPU synchronise a new texture upload with an active clip.
      if (L.stage.numChildren) {
        setTimeout(warmNext, 80);
        return;
      }
      const name = queue.values().next().value;
      queue.delete(name);
      load(name)
        .catch(() => {})
        .finally(warmNext);
    });
  }
  window.clips = {
    prepare(names) {
      // A new hand supersedes speculative loads from the previous decision.
      queue.clear();
      for (const name of names) if (!templates.has(name)) queue.add(name);
      if (!warming) warmNext();
    },
    clear() {
      generation++;
      queue.clear();
      L.stage.destroyChildren();
      rest();
    },
    async play(name, x, y, scale, speed, action, damage) {
      const id = generation;
      const combo = name === "effect/lianxuchusha";
      const [model, numbers] = await Promise.all([
        load(name),
        damage
          ? Promise.all(
              [...String(damage)].map((v) =>
                digit((combo ? "FX_Hong_" : "baoji_") + v),
              ),
            )
          : null,
      ]);
      if (generation !== id) return;
      // Only mutable number slots need private frame graphics.
      const arm = model.buildArmature(numbers ? 1 : 0);
      if (numbers)
        numbers.forEach((texture, i) => {
          if (combo) arm.setSlotSkin(i ? "tihuan2" : "tihuan", texture);
          else
            for (const offset of [10, 13])
              arm.setSlotSkin("1shuzi/1shuzi_" + (offset + i), texture);
        });
      const k = L.stage.width / innerWidth;
      L.stage.renderingEnabled = true;
      L.stage.addChild(arm);
      arm.pos(x * k, (y * L.stage.height) / innerHeight);
      arm.scale(scale * k, scale * k);
      arm.once(L.Event.STOPPED, arm, () => {
        arm.destroy();
        rest();
      });
      arm.play(action, false, true, 0, 0, !numbers);
      arm.playbackRate(speed);
    },
  };
})();
