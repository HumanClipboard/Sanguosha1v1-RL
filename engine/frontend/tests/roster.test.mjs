import test from "node:test";
import assert from "node:assert/strict";
import { api } from "../src/api.ts";
import { heroIds, profile } from "../src/heroes.ts";

for (const path of ["new", "battle/start"]) {
  test(path + " checks the active engine before starting a match", async (t) => {
    const catalog = Object.fromEntries(heroIds.map(id => [id, profile(id)]));
    let response = new Response(null, { status: 404 });
    const starts = [];
    t.mock.method(globalThis, "fetch", async (url, options) => {
      if (url === "/api/roster") return response;
      starts.push([url, options.method]);
      return Response.json({});
    });
    await assert.rejects(api(path, {}), /旧版引擎/);
    const stale = { ...catalog };
    delete stale[heroIds.at(-1)];
    response = Response.json(stale);
    await assert.rejects(api(path, {}), /武将表不一致/);
    response = Response.json({ ...catalog, [heroIds[0]]: { ...profile(heroIds[0]), hp: 999 } });
    await assert.rejects(api(path, {}), /武将表不一致/);
    assert.deepEqual(starts, []);
    response = Response.json(catalog);
    await api(path, {});
    assert.deepEqual(starts, [["/api/" + path, "POST"]]);
  });
}
