import { useQuery } from "@tanstack/react-query"
import {
  Bar, BarChart, CartesianGrid, Cell, Line, LineChart, ResponsiveContainer,
  Tooltip, XAxis, YAxis,
} from "recharts"
import { Brain, GitCompare, Scale, Target } from "lucide-react"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Badge } from "@/components/ui/badge"
import { Skeleton } from "@/components/ui/skeleton"
import { api } from "@/lib/api"
import { cn } from "@/lib/utils"
import type { ComponentType } from "react"

const MODEL_LABELS: Record<string, string> = {
  dummy_most_frequent: "Dummy (majority)",
  dummy_stratified: "Dummy (stratified)",
  logreg_onehot: "Logistic Regression",
  random_forest_label: "Random Forest",
  xgboost_label: "XGBoost (prod)",
  xgboost_onehot: "XGBoost (one-hot)",
}

const CURVE_COLORS: Record<string, string> = {
  raw: "var(--color-chart-1)",
  isotonic: "var(--color-chart-2)",
  sigmoid: "var(--color-chart-4)",
}

export function ModelInsights() {
  const { data, isLoading } = useQuery({ queryKey: ["model-insights"], queryFn: api.modelInsights })

  if (isLoading || !data) {
    return (
      <div className="grid gap-4 grid-cols-1 md:grid-cols-4">
        {Array.from({ length: 4 }).map((_, i) => <Skeleton key={i} className="h-28" />)}
      </div>
    )
  }

  const cmp = data.comparison
  const cal = data.calibration
  const fair = data.fairness

  const bestAuc = cmp ? Math.max(...Object.values(cmp.results).map((r) => r.roc_auc)) : null
  const gap = cmp?.summary.xgboost_minus_logreg_roc_auc ?? null
  const rawEce = cal?.methods.raw?.ece ?? null
  const maxFairGap =
    fair
      ? Math.max(
          ...Object.values(fair.attributes).map((a) => a.gaps.demographic_parity ?? 0)
        )
      : null

  const cmpData = cmp
    ? Object.entries(cmp.results)
        .map(([k, v]) => ({ name: MODEL_LABELS[k] ?? k, roc_auc: v.roc_auc }))
        .sort((a, b) => a.roc_auc - b.roc_auc)
    : []

  return (
    <div className="flex flex-col gap-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight flex items-center gap-2">
          <Brain className="size-6 text-primary" />
          <span className="text-gradient">Model insights</span>
        </h1>
        <p className="text-sm text-muted-foreground">
          How the model was chosen, calibrated, and audited — the evidence behind the predictions.
        </p>
      </div>

      {/* headline metrics */}
      <div className="grid gap-4 grid-cols-1 md:grid-cols-2 lg:grid-cols-4">
        <Stat icon={Target} tone="brand" label="Best ROC-AUC" value={bestAuc?.toFixed(4) ?? "—"} hint="XGBoost (production)" />
        <Stat icon={GitCompare} tone="brand" label="XGBoost − LogReg" value={gap != null ? `+${gap.toFixed(4)}` : "—"} hint="near-linearly separable" />
        <Stat icon={Scale} tone="emerald" label="Calibration ECE (raw)" value={rawEce?.toFixed(4) ?? "—"} hint={`isotonic → ${cal?.methods.isotonic?.ece.toFixed(4) ?? "—"}`} />
        <Stat icon={Scale} tone="emerald" label="Max fairness gap" value={maxFairGap != null ? maxFairGap.toFixed(3) : "—"} hint="demographic parity" />
      </div>

      <div className="grid gap-6 grid-cols-1 lg:grid-cols-2">
        {/* Model comparison */}
        <Card>
          <CardHeader>
            <CardTitle>Model comparison (ROC-AUC)</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={cmpData} layout="vertical" margin={{ left: 30, right: 40 }}>
                  <CartesianGrid strokeDasharray="3 3" className="stroke-border" horizontal={false} />
                  <XAxis type="number" domain={[0.4, 1]} fontSize={11} tickFormatter={(v) => v.toFixed(2)} />
                  <YAxis type="category" dataKey="name" width={130} fontSize={11} />
                  <Tooltip formatter={(v) => Number(v).toFixed(4)} />
                  <Bar dataKey="roc_auc" radius={[0, 4, 4, 0]}>
                    {cmpData.map((d, i) => (
                      <Cell key={i} fill={d.name.startsWith("XGBoost (prod") ? "var(--color-chart-1)" : "var(--color-chart-3)"} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
            <p className="mt-2 text-xs text-muted-foreground">
              Logistic regression nearly matches XGBoost — the denial boundary is near-linearly separable.
            </p>
          </CardContent>
        </Card>

        {/* Reliability diagram */}
        <Card>
          <CardHeader>
            <CardTitle>Reliability diagram (calibration)</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart margin={{ left: 0, right: 12, top: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" className="stroke-border" />
                  <XAxis type="number" dataKey="mean_pred" domain={[0, 1]} fontSize={11}
                    tickFormatter={(v) => v.toFixed(1)} label={{ value: "Predicted", position: "insideBottom", offset: -2, fontSize: 11 }} />
                  <YAxis type="number" domain={[0, 1]} fontSize={11} tickFormatter={(v) => v.toFixed(1)} />
                  <Tooltip formatter={(v) => Number(v).toFixed(3)} />
                  <Line data={[{ mean_pred: 0, frac_pos: 0 }, { mean_pred: 1, frac_pos: 1 }]}
                    dataKey="frac_pos" stroke="var(--color-muted-foreground)" strokeDasharray="5 4"
                    dot={false} isAnimationActive={false} name="ideal" />
                  {cal &&
                    Object.entries(cal.reliability_curves).map(([method, pts]) => (
                      <Line key={method} data={pts} dataKey="frac_pos" name={method}
                        stroke={CURVE_COLORS[method] ?? "var(--color-chart-5)"} strokeWidth={2}
                        dot={{ r: 2 }} isAnimationActive={false} />
                    ))}
                </LineChart>
              </ResponsiveContainer>
            </div>
            <div className="mt-2 flex flex-wrap gap-3 text-xs text-muted-foreground">
              {cal &&
                Object.keys(cal.reliability_curves).map((m) => (
                  <span key={m} className="flex items-center gap-1.5">
                    <span className="size-2.5 rounded-sm" style={{ background: CURVE_COLORS[m] ?? "var(--color-chart-5)" }} />
                    {m} · Brier {cal.methods[m]?.brier.toFixed(3)}
                  </span>
                ))}
            </div>
          </CardContent>
        </Card>
      </div>

      {/* Feature importance */}
      <Card>
        <CardHeader>
          <CardTitle>Feature importance (XGBoost)</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.feature_importance.slice().reverse().map((f) => ({
                name: f.feature.replaceAll("_", " "), importance: f.importance,
              }))} layout="vertical" margin={{ left: 30, right: 40 }}>
                <CartesianGrid strokeDasharray="3 3" className="stroke-border" horizontal={false} />
                <XAxis type="number" fontSize={11} tickFormatter={(v) => `${Math.round(v * 100)}%`} />
                <YAxis type="category" dataKey="name" width={180} fontSize={11} />
                <Tooltip formatter={(v) => `${(Number(v) * 100).toFixed(1)}%`} />
                <Bar dataKey="importance" fill="var(--color-chart-1)" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <p className="mt-2 text-xs text-muted-foreground">
            The top four submission-quality flags account for ~94% of importance.
          </p>
        </CardContent>
      </Card>

      {/* Fairness */}
      {fair && (
        <Card>
          <CardHeader>
            <CardTitle>Fairness audit — predicted vs actual denial rate by group</CardTitle>
          </CardHeader>
          <CardContent className="grid gap-6 grid-cols-1 md:grid-cols-2">
            {Object.entries(fair.attributes).map(([attr, a]) => {
              const rows = Object.entries(a.groups).map(([g, m]) => ({
                name: g, predicted: m.selection_rate * 100, actual: m.actual_rate * 100,
              }))
              return (
                <div key={attr}>
                  <div className="mb-2 flex items-center justify-between">
                    <span className="text-sm font-medium">{attr.replaceAll("_", " ")}</span>
                    <span className="flex gap-1.5">
                      <Badge variant="outline">DP {a.gaps.demographic_parity?.toFixed(3)}</Badge>
                      <Badge variant="outline">FPR {a.gaps.equalized_odds_fpr?.toFixed(3)}</Badge>
                    </span>
                  </div>
                  <div className="h-44">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={rows} margin={{ left: -10, right: 8 }}>
                        <CartesianGrid strokeDasharray="3 3" className="stroke-border" vertical={false} />
                        <XAxis dataKey="name" fontSize={10} interval={0} angle={-12} textAnchor="end" height={42} />
                        <YAxis fontSize={10} unit="%" />
                        <Tooltip formatter={(v) => `${Number(v).toFixed(1)}%`} />
                        <Bar dataKey="actual" name="Actual" fill="var(--color-muted-foreground)" radius={[3, 3, 0, 0]} />
                        <Bar dataKey="predicted" name="Predicted" fill="var(--color-chart-1)" radius={[3, 3, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )
            })}
          </CardContent>
        </Card>
      )}
    </div>
  )
}

const TONES: Record<string, string> = {
  brand: "bg-primary/10 text-primary",
  emerald: "bg-emerald-500/10 text-emerald-600 dark:text-emerald-400",
}

function Stat({
  icon: Icon, label, value, hint, tone = "brand",
}: {
  icon: ComponentType<{ className?: string }>
  label: string
  value: string
  hint?: string
  tone?: string
}) {
  return (
    <Card className="card-hover">
      <CardContent className="flex items-start justify-between gap-3 pt-0">
        <div className="min-w-0">
          <p className="text-sm font-medium text-muted-foreground">{label}</p>
          <div className="mt-1 text-2xl font-semibold tabular-nums tracking-tight">{value}</div>
          {hint && <div className="mt-1 text-xs text-muted-foreground">{hint}</div>}
        </div>
        <div className={cn("grid size-10 shrink-0 place-items-center rounded-xl", TONES[tone] ?? TONES.brand)}>
          <Icon className="size-5" />
        </div>
      </CardContent>
    </Card>
  )
}
