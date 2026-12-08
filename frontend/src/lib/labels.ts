import type { Item, Overall, State, Veggie, VeggieCounts } from "../types/detection";
export const vegetables: Record<Veggie, string> = {
  tomato: "Tomato",
  chili: "Chili",
  pepper: "Bell pepper",
};
export const verdicts: Record<Overall, string> = {
  ready: "Ready to harvest",
  not_ready: "Not ready yet",
  mixed: "Mixed",
  damaged: "Damaged",
  retake: "Retake photo",
};

const itemVerdicts: Record<State, string> = {
  ripe: "Ready",
  unripe: "Not ready",
  damaged: verdicts.damaged,
};

export function itemVerdict(item: Item): string {
  return itemVerdicts[item.state] + (item.low_confidence ? " · Not sure" : "");
}

export function vegetableCount(veggie: Veggie, counts: VeggieCounts): string {
  return `${vegetables[veggie]}: ${counts.ready} ready, ${counts.not_ready} not ready, ${counts.damaged} damaged`;
}

export function damagedCount(count: number): string {
  return `${count} damaged ${count === 1 ? "vegetable" : "vegetables"}`;
}
