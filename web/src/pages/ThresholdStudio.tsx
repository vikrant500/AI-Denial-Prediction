import { useMemo, useState } from "react"
import { useQuery } from "@tanstack/react-query"
import { SlidersHorizontal } from "lucide-react"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Skeleton } from "@/components/ui/skeleton"
import { api } from "@/lib/api"
import { cn, formatPercent } from "@/lib/utils"

export function ThresholdStudio() {
  const { data, isLoading } = useQuery({ queryKey: ["score-distribution"], queryFn: api.scoreDistribution })
  const [threshold, setThreshold] = useState(0.5)
  const [lowCut, setLowCut] = useState(0.33)
  const [highCut, setHighCut] = useState(0.66)

  const stats = useMemo(() => {
    if (!data) return null
    let tp = 0, fp = 0, tn = 0, fn = 0
    let low = 0, med = 0, high = 0
    const { proba, actual } = data
    for (let i = 0; i < proba.length; i++) {
      const p = proba[i]
      const denied = p >= threshold
      const truth = actual[i] === 1
      if (denied && truth) tp++
      else if (denied && !truth) fp++
      else if (!denied && truth) fn++
      else tn++
      if (p >= highCut) high++
      else if (p >= lowCut) med++
      else low++
    }
    const total = proba.length
    const precision = tp + fp ? tp / (tp + fp) : 0
    const recall = tp + fn ? tp / (tp + fn) : 0
    const f1 = precision + recall ? (2 * precision * recall) / (precision + recall) : 0
    const accuracy = total ? (tp + tn) / total : 0
    return { tp, fp, tn, fn, total, precision, recall, f1, accuracy, low, med, high }
  }, [data, threshold, lowCut, highCut])

  return (
    <div className="flex flex-col gap-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight flex items-center gap-2">
          <SlidersHorizontal className="size-6 text-primary" />
          <span className="text-gradient">Threshold studio</span>
        </h1>
        <p className="text-sm text-muted-foreground">
          Move the decision threshold and risk-band cutoffs to see the cost trade-off live, across all{" "}
          {data ? data.count.toLocaleString() : "—"} scored claims.
        </p>
      </div>

      {isLoading || !data || !stats ? (
        <Skeleton className="h-96" />
      ) : (
        <>
          <Card>
            <CardHeader>
              <CardTitle>Decision threshold · {threshold.toFixed(2)}</CardTitle>
            </CardHeader>
            <CardContent className="flex flex-col gap-3">
              <input
                type="range" min={0.05} max={0.95} step={0.01} value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
                className="w-full accent-[var(--color-primary)]"
              />
              <p className="text-xs text-muted-foreground">
                Claims with a predicted probability ≥ {threshold.toFixed(2)} are flagged as denials.
                Lower it to catch more denials (higher recall, more false positives); raise it for fewer false alarms.
              </p>
            </CardContent>
          </Card>

          <div className="grid gap-6 grid-cols-1 lg:grid-cols-2">
            {/* Confusion matrix */}
            <Card>
              <CardHeader><CardTitle>Confusion matrix</CardTitle></CardHeader>
              <CardContent>
                <div className="grid grid-cols-[auto_1fr_1fr] gap-2 text-sm">
                  <div />
                  <div className="text-center text-xs font-medium text-muted-foreground">Pred. Denied</div>
                  <div className="text-center text-xs font-medium text-muted-foreground">Pred. Approved</div>

                  <div className="flex items-center text-xs font-medium text-muted-foreground">Actual Denied</div>
                  <Cell label="True Positive" value={stats.tp} tone="good" />
                  <Cell label="False Negative" value={stats.fn} tone="bad" />

                  <div className="flex items-center text-xs font-medium text-muted-foreground">Actual Approved</div>
                  <Cell label="False Positive" value={stats.fp} tone="bad" />
                  <Cell label="True Negative" value={stats.tn} tone="good" />
                </div>
              </CardContent>
            </Card>

            {/* Derived metrics */}
            <Card>
              <CardHeader><CardTitle>Metrics at this threshold</CardTitle></CardHeader>
              <CardContent className="grid grid-cols-2 gap-4">
                <Metric label="Precision" value={formatPercent(stats.precision)} />
                <Metric label="Recall" value={formatPercent(stats.recall)} />
                <Metric label="F1 score" value={stats.f1.toFixed(3)} />
                <Metric label="Accuracy" value={formatPercent(stats.accuracy)} />
                <Metric label="Flagged as denied" value={(stats.tp + stats.fp).toLocaleString()} />
                <Metric label="Actually denied" value={(stats.tp + stats.fn).toLocaleString()} />
              </CardContent>
            </Card>
          </div>

          {/* Risk-band cutoffs */}
          <Card>
            <CardHeader>
              <CardTitle>Risk-band cutoffs · low &lt; {lowCut.toFixed(2)} · high ≥ {highCut.toFixed(2)}</CardTitle>
            </CardHeader>
            <CardContent className="flex flex-col gap-4">
              <div className="grid gap-4 sm:grid-cols-2">
                <label className="flex flex-col gap-1 text-sm">
                  <span className="text-muted-foreground">Low / medium boundary · {lowCut.toFixed(2)}</span>
                  <input type="range" min={0.05} max={highCut - 0.01} step={0.01} value={lowCut}
                    onChange={(e) => setLowCut(Number(e.target.value))}
                    className="accent-emerald-500" />
                </label>
                <label className="flex flex-col gap-1 text-sm">
                  <span className="text-muted-foreground">Medium / high boundary · {highCut.toFixed(2)}</span>
                  <input type="range" min={lowCut + 0.01} max={0.95} step={0.01} value={highCut}
                    onChange={(e) => setHighCut(Number(e.target.value))}
                    className="accent-red-500" />
                </label>
              </div>
              <div className="flex h-8 w-full overflow-hidden rounded-md text-xs font-medium text-white">
                <div className="flex items-center justify-center bg-emerald-500" style={{ width: `${(stats.low / stats.total) * 100}%` }}>
                  {stats.low / stats.total > 0.08 ? formatPercent(stats.low / stats.total) : ""}
                </div>
                <div className="flex items-center justify-center bg-amber-500" style={{ width: `${(stats.med / stats.total) * 100}%` }}>
                  {stats.med / stats.total > 0.05 ? formatPercent(stats.med / stats.total) : ""}
                </div>
                <div className="flex items-center justify-center bg-red-500" style={{ width: `${(stats.high / stats.total) * 100}%` }}>
                  {stats.high / stats.total > 0.08 ? formatPercent(stats.high / stats.total) : ""}
                </div>
              </div>
              <div className="flex gap-4 text-xs text-muted-foreground">
                <span><span className="mr-1 inline-block size-2.5 rounded-sm bg-emerald-500 align-middle" />Low {stats.low.toLocaleString()}</span>
                <span><span className="mr-1 inline-block size-2.5 rounded-sm bg-amber-500 align-middle" />Medium {stats.med.toLocaleString()}</span>
                <span><span className="mr-1 inline-block size-2.5 rounded-sm bg-red-500 align-middle" />High {stats.high.toLocaleString()}</span>
              </div>
            </CardContent>
          </Card>
        </>
      )}
    </div>
  )
}

function Cell({ label, value, tone }: { label: string; value: number; tone: "good" | "bad" }) {
  return (
    <div
      className={cn(
        "rounded-lg border p-3 text-center",
        tone === "good"
          ? "border-emerald-500/30 bg-emerald-500/10"
          : "border-red-500/30 bg-red-500/10"
      )}
    >
      <div className="text-lg font-semibold tabular-nums">{value.toLocaleString()}</div>
      <div className="text-[11px] text-muted-foreground">{label}</div>
    </div>
  )
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <div className="text-xs text-muted-foreground">{label}</div>
      <div className="text-xl font-semibold tabular-nums tracking-tight">{value}</div>
    </div>
  )
}
