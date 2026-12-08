import { useEffect, useRef } from "react";
import type { Analysis, Veggie } from "../types/detection";
import {
  damagedCount, itemVerdict, vegetableCount, vegetables, verdicts,
} from "../lib/labels";
import { Icon } from "./Icon";
export function ResultPanel({
  result,
  selected,
  select,
}: {
  result: Analysis;
  selected: number | null;
  select: (i: number) => void;
}) {
  const rows = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (selected !== null)
      rows.current?.children[selected]?.scrollIntoView({ block: "nearest" });
  }, [selected]);
  if (result.overall === "retake")
    return (
      <section>
        <h1>{verdicts.retake}</h1>
        <p>{result.summary}</p>
      </section>
    );
  return (
    <section>
      <h1 aria-live="polite">{verdicts[result.overall]}</h1>
      {result.damaged_count > 0 && (
        <p className="damage-count">
          <Icon name="warning" size={20} />
          {damagedCount(result.damaged_count)}
        </p>
      )}
      <div className="summary">
        <strong>
          {result.summary_source === "llm" ? "AI summary" : "Basic summary"}
        </strong>
        <p>{result.summary}</p>
      </div>
      <h2>Vegetables in frame</h2>
      {Object.entries(result.per_veggie).map(([v, c]) => (
        <p key={v} className="count">
          {vegetableCount(v as Veggie, c)}
        </p>
      ))}
      <div ref={rows}>
        {result.items.map((item, i) => (
          <button
            key={i}
            className={"item" + (item.damaged ? " damaged" : "") + (selected === i ? " chosen" : "")}
            aria-pressed={selected === i}
            onClick={() => select(i)}
          >
            <span>
              {i + 1}. {vegetables[item.veggie]}
            </span>
            <strong>{itemVerdict(item)}</strong>
            <Icon
              name={item.damaged ? "warning" : item.ready ? "check" : "info"}
              size={item.damaged ? 20 : 16}
            />
          </button>
        ))}
      </div>
    </section>
  );
}
