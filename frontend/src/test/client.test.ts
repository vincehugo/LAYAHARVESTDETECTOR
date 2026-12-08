import { afterEach, expect, it, vi } from "vitest";
import { analyze, analyzeOutline, combinedHealth, detect, health, errorMessage } from "../api/client";
afterEach(() => vi.unstubAllGlobals());
it("posts a multipart file with cancellation to the same origin", async () => {
  const fetch = vi.fn().mockResolvedValue(Response.json({ items: [] }));
  vi.stubGlobal("fetch", fetch);
  const signal = new AbortController().signal;
  await analyze(new Blob(["image"]), signal, "tomato");
  expect(fetch).toHaveBeenCalledWith(
    "/api/analyze",
    expect.objectContaining({ method: "POST", signal }),
  );
  expect(fetch.mock.calls[0][1].body.get("file")).toBeInstanceOf(Blob);
});
it.each([400, 413, 415, 500])(
  "maps HTTP %d to actionable copy",
  async (status) => {
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockResolvedValue(
          Response.json({ error: "internal details" }, { status }),
        ),
    );
    await expect(
      detect(new Blob(), new AbortController().signal, "chili"),
    ).rejects.toThrow(errorMessage(status));
  },
);
it("handles unreachable backend", async () => {
  vi.stubGlobal(
    "fetch",
    vi.fn().mockRejectedValue(new TypeError("fetch failed")),
  );
  await expect(health(new AbortController().signal)).rejects.toThrow("hotspot");
});

it("sends the original file and review controls to combined detection", async () => {
  const fetch = vi.fn().mockResolvedValue(Response.json({ detections: [] }));
  vi.stubGlobal("fetch", fetch);
  const signal = new AbortController().signal;
  const file = new File(["image"], "pepper.webp", { type: "image/webp" });
  await analyzeOutline(file, signal, "sam", 0.4, 0.65);
  expect(fetch).toHaveBeenCalledWith("/api/detect?outline=sam&conf_main=0.4&check_conf=0.65&damaged_conf=0.75&defect_mode=both",
    expect.objectContaining({ method: "POST", signal }));
  expect(fetch.mock.calls[0][1].body.get("file").name).toBe("pepper.webp");
});

it("uses root health for review and keeps the CUDA memory message readable", async () => {
  const fetch = vi.fn()
    .mockResolvedValueOnce(Response.json({ status: "ok", models_loaded: true, device: "cpu" }))
    .mockResolvedValueOnce(Response.json({ error: "The GPU ran out of memory." }, { status: 503 }));
  vi.stubGlobal("fetch", fetch);
  const signal = new AbortController().signal;
  expect(await combinedHealth(signal)).toMatchObject({ models_loaded: true });
  expect(fetch.mock.calls[0][0]).toBe("/health");
  await expect(analyzeOutline(new File(["image"], "tomato.jpg"), signal, "ellipse", 0.4, 0.65))
    .rejects.toThrow("The GPU ran out of memory.");
});
