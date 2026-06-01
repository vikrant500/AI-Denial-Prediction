import { useQuery } from "@tanstack/react-query"
import {
  CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis, Legend,
} from "recharts"
import { Activity, ThumbsDown, ThumbsUp } from "lucide-react"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Skeleton } from "@/components/ui/skeleton"
import { api } from "@/lib/api"
import { formatPercent } from "@/lib/utils"

export function Monitoring() {
  const driftQuery = useQuery({ queryKey: ["drift"], queryFn: api.drift })
  const fbQuery = useQuery({ queryKey: ["feedback-summary"], queryFn: api.feedbackSummary })

  const drift = driftQuery.data
  const fb = fbQuery.data

  const chartData = (drift?.points ?? []).map((p) => ({
    period: p.period,
    predicted: p.predicted_denial_rate * 100,
    actual: p.actual_denial_rate === null ? null : p.actual_denial_rate * 100,
  }))

  return (
    <div className="flex flex-col gap-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight flex items-center gap-2">
          <Activity className="size-6 text-primary" />
          <span className="text-gradient">Model monitoring</span>
        </h1>
        <p className="text-sm text-muted-foreground">
          Tracks calibration drift over time and human-in-the-loop reviewer feedback —
          the signals that decide when the model should be retrained.
        </p>
      </div>

      <div className="grid gap-4 grid-cols-1 md:grid-cols-3">
        <Card className="card-hover">
          <CardHeader><CardTitle>Mean calibration gap</CardTitle></CardHeader>
          <CardContent>
            <div className="text-3xl font-semibold tabular-nums">
              {drift ? (drift.overall_gap === null ? "—" : formatPercent(Math.abs(drift.overall_gap))) : <Skeleton className="h-9 w-20" />}
            </div>
            <p className="text-xs text-muted-foreground mt-1">
              Mean |predicted − actual| denial rate per month
            </p>
          </CardContent>
        </Card>
        <Card className="card-hover">
          <CardHeader><CardTitle>Reviewer agreement</CardTitle></CardHeader>
          <CardContent>
            <div className="text-3xl font-semibold tabular-nums">
              {fb ? (fb.agreement_rate === null ? "—" : formatPercent(fb.agreement_rate)) : <Skeleton className="h-9 w-20" />}
            </div>
            <p className="text-xs text-muted-foreground mt-1">
              {fb ? `${fb.total_reviewed} prediction(s) reviewed` : "—"}
            </p>
          </CardContent>
        </Card>
        <Card className="card-hover">
          <CardHeader><CardTitle>Feedback tally</CardTitle></CardHeader>
          <CardContent>
            {!fb ? (
              <Skeleton className="h-9 w-28" />
            ) : (
              <div className="flex items-center gap-4 text-2xl font-semibold tabular-nums">
                <span className="flex items-center gap-1.5 text-emerald-600 dark:text-emerald-400">
                  <ThumbsUp className="size-5" /> {fb.agree}
                </span>
                <span className="flex items-center gap-1.5 text-red-600 dark:text-red-400">
                  <ThumbsDown className="size-5" /> {fb.disagree}
                </span>
              </div>
            )}
            <p className="text-xs text-muted-foreground mt-1">Agree vs disagree, all-time</p>
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader>
          <CardTitle>Predicted vs actual denial rate over time</CardTitle>
        </CardHeader>
        <CardContent>
          {!drift ? (
            <Skeleton className="h-80" />
          ) : (
            <div className="h-80">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={chartData} margin={{ left: 0, right: 20, top: 10 }}>
                  <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
                  <XAxis dataKey="period" fontSize={11} />
                  <YAxis fontSize={11} unit="%" domain={[0, "auto"]} />
                  <Tooltip formatter={(v) => (v === null ? "—" : `${Number(v).toFixed(1)}%`)} />
                  <Legend />
                  <Line type="monotone" dataKey="predicted" name="Predicted" stroke="#6366f1"
                    strokeWidth={2} dot={false} connectNulls />
                  <Line type="monotone" dataKey="actual" name="Actual" stroke="#94a3b8"
                    strokeWidth={2} dot={false} strokeDasharray="5 4" connectNulls />
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
          <p className="text-xs text-muted-foreground mt-3">
            Predicted and actual curves tracking closely indicates the model remains
            well-calibrated; a sustained divergence is the trigger to retrain.
          </p>
        </CardContent>
      </Card>
    </div>
  )
}
