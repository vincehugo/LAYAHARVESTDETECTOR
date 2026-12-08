import type {
  Analysis,
  Box,
  Detection,
  Health,
  Item,
  Overall,
  State,
  Veggie,
} from "../types/detection";
export const mockPhotos = {
  tomato: "/tomato.jpg",
  chili: "/chili.jpg",
  mixed: "/mixed.jpg",
  damaged_tomato: "/mixed.jpg",
  all_damaged: "/mixed.jpg",
  retake: "/retake.jpg",
};
export type Scene = keyof typeof mockPhotos;
const tomato: Box = [0.2395, 0.2266, 0.7605, 0.7969],
  chili: Box = [0.4797, 0.55, 0.5375, 0.8484];
export const mockHealth: Health = {
  status: "ok",
  model_loaded: true,
  classes: ["tomato_ripe", "chili_unripe", "tomato_damaged", "chili_damaged"],
  ollama_reachable: true,
  ollama_model_available: true,
};
export function sample(scene: Scene): Analysis {
  const twoVegetables = mockPhotos[scene] === mockPhotos.mixed;
  const width = twoVegetables ? 1280 : 640;
  function item(
    veggie: Veggie,
    box: Box,
    state: State,
    uncertain = false,
  ): Item {
    const norm = box.map((n, i) =>
      twoVegetables && i % 2 === 0
        ? (n + (veggie === "chili" ? 1 : 0)) / 2
        : n,
    ) as Box;
    const detection: Detection = {
      veggie,
      state,
      confidence: uncertain ? 0.55 : 0.91,
      box_norm: norm,
      box_px: norm.map((n, i) => n * (i % 2 ? 640 : width)) as Box,
    };
    return {
      ...detection,
      ready: state === "ripe",
      damaged: state === "damaged",
      low_confidence: uncertain,
    };
  }
  const items: Item[] = [];
  if (scene === "tomato" || scene === "mixed")
    items.push(item("tomato", tomato, "ripe"));
  if (scene === "chili" || scene === "mixed" || scene === "damaged_tomato")
    items.push(item("chili", chili, "unripe", scene === "mixed"));
  if (scene === "damaged_tomato" || scene === "all_damaged")
    items.unshift(item("tomato", tomato, "damaged"));
  if (scene === "all_damaged")
    items.push(item("chili", chili, "damaged", true));
  const overall: Record<Scene, Overall> = {
    tomato: "ready",
    chili: "not_ready",
    mixed: "mixed",
    damaged_tomato: "not_ready",
    all_damaged: "damaged",
    retake: "retake",
  };
  const texts = {
    tomato: "The tomato is fully red and ready to pick.",
    chili: "The chili is still green. Wait unless you sell green chili.",
    mixed: "The tomato is ready to pick. The chili is still green.",
    damaged_tomato: "Set the damaged tomato aside. The green chili should wait.",
    all_damaged: "The tomato and chili look damaged. Set them aside.",
    retake: "No vegetable found. Move closer, use good light, and try again.",
  };
  return {
    image: { width, height: 640 },
    overall: overall[scene],
    items,
    damaged_count: items.filter((item) => item.damaged).length,
    per_veggie: Object.fromEntries(
      items.map((i) => [
        i.veggie,
        { total: 1, ready: Number(i.ready), not_ready: Number(i.state === "unripe"), damaged: Number(i.damaged) },
      ]),
    ),
    summary: texts[scene],
    summary_source: scene === "tomato" ? "llm" : "template",
    inference_ms: 0,
    llm_ms: 0,
  };
}
