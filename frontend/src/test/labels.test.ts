import { expect, it } from "vitest";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { damagedCount, itemVerdict, vegetableCount, vegetables, verdicts } from "../lib/labels";
import { sample } from "../api/mock";
import { VerdictBadge } from "../components/VerdictBadge";

it("names bell peppers and harvest outcomes", () => {
  expect(vegetables.pepper).toBe("Bell pepper");
  expect(Object.values(verdicts)).toEqual([
    "Ready to harvest",
    "Not ready yet",
    "Mixed",
    "Damaged",
    "Retake photo",
  ]);
});
it("provides the existing demo outcomes and an uncertain item", () => {
  expect(
    [sample("tomato"), sample("chili"), sample("mixed"), sample("retake")].map(
      (s) => s.overall,
    ),
  ).toEqual(["ready", "not_ready", "mixed", "retake"]);
  expect(sample("mixed").items.some((i) => i.low_confidence)).toBe(true);
});

it("uses shared wording for damage and keeps it separate from unripe counts", () => {
  const result = sample("damaged_tomato");
  expect(result.overall).toBe("not_ready");
  expect(result.damaged_count).toBe(1);
  expect(result.per_veggie.tomato).toEqual({ total: 1, ready: 0, not_ready: 0, damaged: 1 });
  expect(vegetableCount("tomato", { total: 4, ready: 2, not_ready: 1, damaged: 1 }))
    .toBe("Tomato: 2 ready, 1 not ready, 1 damaged");
  expect(damagedCount(1)).toBe("1 damaged vegetable");
  expect(itemVerdict(result.items[0])).toBe("Damaged");
});

it("pairs every field verdict with visible text and an icon", () => {
  for (const verdict of ["ready", "not_ready", "damaged", "retake"] as const) {
    const markup = renderToStaticMarkup(createElement(VerdictBadge, { verdict }));
    expect(markup).toContain("<svg");
    expect(markup).toContain({ready:"Ready to harvest", not_ready:"Not ready", damaged:"Damaged", retake:"Retake photo"}[verdict]);
  }
});
