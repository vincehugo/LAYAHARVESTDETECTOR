import { fruitVerdicts } from "../api/phone";
import { verdictInfo } from "../lib/constants";
import type { AnalyzePayload } from "../types/api";

const score = (value?: number | null) => value == null ? "—" : value.toFixed(2);
export function DetectionDetails({report}: {report: AnalyzePayload}) {
  const analysis = report.detection;
  const thresholds = analysis?.thresholds;
  const verdicts = fruitVerdicts(report);
  return <details className="detection-details"><summary>Details</summary>
    {thresholds && <p>Thresholds used · Fruit {score(thresholds.conf_main)} · Check {score(thresholds.check_conf)} · Damaged {score(thresholds.damaged_conf)}</p>}
    {report.fruits.length ? <ul>{report.fruits.map((fruit, index) => {
      const row = analysis?.detections[index];
      return <li key={row?.id ?? index}>{row?.id ?? index+1}. <code>{[fruit.label,fruit.stage].filter(Boolean).join("_")}</code>
        {" · "}{verdictInfo[verdicts[index]].label}<div>Confidence {score(fruit.conf)} · Damage confidence {score(row?.damage_conf)}</div>
        {fruit.defects.map((defect,i) => <div key={i}>Spot {i+1} · {defect.label} · {score(defect.conf)}</div>)}</li>;
    })}</ul> : <p>No detections to show.</p>}
    {report.defect_boxes.length > 0 && <p>{report.defect_boxes.length} unlinked damage {report.defect_boxes.length === 1 ? "spot" : "spots"}.</p>}
  </details>;
}
