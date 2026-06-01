import type { ComponentType } from "react"
import { useQuery } from "@tanstack/react-query"
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts"
import { AlertTriangle, CheckCircle2, Layers, Percent } from "lucide-react"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Skeleton } from "@/components/ui/skeleton"
import { api } from "@/lib/api"
import { cn, formatPercent } from "@/lib/utils"

const RISK_COLORS: Record<string, string> = {
  low: "#10b981",
  medium: "#f59e0b",
  high: "#ef4444",
}

export function Dashboard() {
  const { data, isLoading, error } = useQuery({
    queryKey: ["dashboard"],
    queryFn: api.dashboard,
  })

  if (error) {
    return (
      <div className="rounded-md border border-destructive/40 bg-destructive/5 p-4 text-sm">
        Failed to load dashboard metrics. Is the API running on port 8000?
      </div>
    )
  }

  if (isLoading || !data) {
    return (
      <div className="grid gap-4 grid-cols-1 md:grid-cols-2 lg:grid-cols-4">
        {Array.from({ length: 4 }).map((_, i) => (
          <Skeleton key={i} className="h-28" />
        ))}
      </div>
    )
  }

  const riskData = (["low", "medium", "high"] as const).map((k) => ({
    name: k,
    value: data.risk_band_counts[k] ?? 0,
  }))

  return (
    <div className="flex flex-col gap-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">
          <span className="text-gradient">Portfolio overview</span>
        </h1>
        <p className="text-sm text-muted-foreground">
          Risk across {data.total_claims.toLocaleString()} claims, scored by the model.
        </p>
      </div>

      <div className="grid gap-4 grid-cols-1 md:grid-cols-2 lg:grid-cols-4">
        <Kpi label="Total claims" value={data.total_claims.toLocaleString()} icon={Layers} tone="brand" />
        <Kpi
          label="Predicted denial rate"
          value={formatPercent(data.predicted_denial_rate)}
          icon={Percent}
          tone="brand"
        />
        <Kpi
          label="Actual denial rate"
          value={formatPercent(data.actual_denial_rate)}
          hint="from ground-truth labels"
          icon={CheckCircle2}
          tone="emerald"
        />
        <Kpi
          label="High-risk claims"
          value={(data.risk_band_counts.high ?? 0).toLocaleString()}
          hint={`${formatPercent((data.risk_band_counts.high ?? 0) / data.total_claims)} of total`}
          icon={AlertTriangle}
          tone="red"
        />
      </div>

      <div className="grid gap-4 grid-cols-1 lg:grid-cols-3">
        <Card className="lg:col-span-1">
          <CardHeader>
            <CardTitle>Risk distribution</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={riskData}
                    dataKey="value"
                    nameKey="name"
                    innerRadius={60}
                    outerRadius={90}
                    paddingAngle={2}
                  >
                    {riskData.map((entry) => (
                      <Cell key={entry.name} fill={RISK_COLORS[entry.name]} />
                    ))}
                  </Pie>
                  <Tooltip
                    formatter={(value) => Number(value).toLocaleString()}
                  />
                </PieChart>
              </ResponsiveContainer>
            </div>
            <div className="mt-2 flex justify-center gap-4 text-xs">
              {riskData.map((entry) => (
                <div key={entry.name} className="flex items-center gap-1.5">
                  <span
                    className="inline-block size-2.5 rounded-sm"
                    style={{ backgroundColor: RISK_COLORS[entry.name] }}
                  />
                  <span className="capitalize">{entry.name}</span>
                  <span className="text-muted-foreground">
                    {entry.value.toLocaleString()}
                  </span>
                </div>
              ))}
            </div>
          </CardContent>
        </Card>

        <Card className="lg:col-span-2">
          <CardHeader>
            <CardTitle>Top denial drivers</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={data.top_denial_drivers.map((d) => ({
                    name: `${d.feature.replaceAll("_", " ")} = ${d.bad_state}`,
                    rate: d.predicted_denial_rate,
                  }))}
                  layout="vertical"
                  margin={{ left: 20, right: 24 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--color-border)" />
                  <XAxis
                    type="number"
                    domain={[0, 1]}
                    tickFormatter={(v) => `${Math.round(v * 100)}%`}
                    fontSize={11}
                  />
                  <YAxis
                    type="category"
                    dataKey="name"
                    width={240}
                    fontSize={11}
                  />
                  <Tooltip
                    formatter={(v) => `${(Number(v) * 100).toFixed(1)}%`}
                  />
                  <Bar dataKey="rate" fill="#ef4444" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader>
          <CardTitle>Denial rate by department</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.department_denial_rates}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--color-border)" />
                <XAxis dataKey="department" fontSize={11} />
                <YAxis
                  tickFormatter={(v) => `${Math.round(v * 100)}%`}
                  fontSize={11}
                />
                <Tooltip formatter={(v) => `${(Number(v) * 100).toFixed(1)}%`} />
                <Bar
                  dataKey="predicted_denial_rate"
                  fill="var(--color-chart-1)"
                  radius={[4, 4, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </CardContent>
      </Card>
    </div>
  )
}

const TONES: Record<string, string> = {
  brand: "bg-primary/10 text-primary",
  emerald: "bg-emerald-500/10 text-emerald-600 dark:text-emerald-400",
  red: "bg-red-500/10 text-red-600 dark:text-red-400",
}

function Kpi({
  label,
  value,
  hint,
  icon: Icon,
  tone = "brand",
}: {
  label: string
  value: string
  hint?: string
  icon: ComponentType<{ className?: string }>
  tone?: keyof typeof TONES | string
}) {
  return (
    <Card className="card-hover">
      <CardContent className="flex items-start justify-between gap-3 pt-0">
        <div className="min-w-0">
          <p className="text-sm font-medium text-muted-foreground">{label}</p>
          <div className="mt-1 text-2xl font-semibold tracking-tight tabular-nums">{value}</div>
          {hint && <div className="mt-1 text-xs text-muted-foreground">{hint}</div>}
        </div>
        <div className={cn("grid size-10 shrink-0 place-items-center rounded-xl", TONES[tone] ?? TONES.brand)}>
          <Icon className="size-5" />
        </div>
      </CardContent>
    </Card>
  )
}
