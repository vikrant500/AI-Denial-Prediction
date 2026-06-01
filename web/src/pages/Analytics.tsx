import { useState } from "react"
import { useQuery } from "@tanstack/react-query"
import {
  Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts"
import { BarChart3 } from "lucide-react"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"
import {
  Table, TableBody, TableCell, TableHead, TableHeader, TableRow,
} from "@/components/ui/table"
import { api } from "@/lib/api"
import { formatCurrencyLKR, formatPercent } from "@/lib/utils"

const DIMENSIONS = [
  "Department", "Province", "Insurance_Provider", "Diagnosis",
  "Treatment_Type", "Room_Type", "Payment_Method", "Patient_Gender", "Age_Band",
]

export function Analytics() {
  const [dimension, setDimension] = useState("Department")
  const { data, isLoading } = useQuery({
    queryKey: ["analytics", dimension],
    queryFn: () => api.analytics(dimension),
  })

  const chartData = (data?.rows ?? []).map((r) => ({
    name: r.value,
    predicted: r.predicted_denial_rate * 100,
    actual: r.actual_denial_rate === null ? null : r.actual_denial_rate * 100,
  }))

  return (
    <div className="flex flex-col gap-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight flex items-center gap-2">
          <BarChart3 className="size-6 text-primary" />
          <span className="text-gradient">Analytics explorer</span>
        </h1>
        <p className="text-sm text-muted-foreground">
          Slice denial rates and volume across any dimension of the portfolio.
        </p>
      </div>

      <div className="flex flex-wrap gap-1.5">
        {DIMENSIONS.map((d) => (
          <Button
            key={d}
            size="sm"
            variant={dimension === d ? "default" : "outline"}
            onClick={() => setDimension(d)}
          >
            {d.replaceAll("_", " ")}
          </Button>
        ))}
      </div>

      <Card>
        <CardHeader>
          <CardTitle>Denial rate by {dimension.replaceAll("_", " ")}</CardTitle>
        </CardHeader>
        <CardContent>
          {isLoading || !data ? (
            <Skeleton className="h-80" />
          ) : (
            <div className="h-80">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} margin={{ left: -8, right: 8, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" className="stroke-border" vertical={false} />
                  <XAxis dataKey="name" fontSize={10} interval={0} angle={-18} textAnchor="end" height={70} />
                  <YAxis fontSize={11} unit="%" />
                  <Tooltip formatter={(v) => (v === null ? "—" : `${Number(v).toFixed(1)}%`)} />
                  <Bar dataKey="actual" name="Actual" fill="var(--color-muted-foreground)" radius={[3, 3, 0, 0]} />
                  <Bar dataKey="predicted" name="Predicted" fill="var(--color-chart-1)" radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Breakdown</CardTitle>
        </CardHeader>
        <CardContent className="px-0">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>{dimension.replaceAll("_", " ")}</TableHead>
                <TableHead className="text-right">Claims</TableHead>
                <TableHead className="text-right">Predicted denial</TableHead>
                <TableHead className="text-right">Actual denial</TableHead>
                <TableHead className="text-right">Avg bill</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {isLoading &&
                Array.from({ length: 6 }).map((_, i) => (
                  <TableRow key={i}>
                    {Array.from({ length: 5 }).map((__, j) => (
                      <TableCell key={j}><Skeleton className="h-4 w-16" /></TableCell>
                    ))}
                  </TableRow>
                ))}
              {data?.rows.map((r) => (
                <TableRow key={r.value}>
                  <TableCell className="font-medium">{r.value}</TableCell>
                  <TableCell className="text-right tabular-nums">{r.n.toLocaleString()}</TableCell>
                  <TableCell className="text-right tabular-nums">{formatPercent(r.predicted_denial_rate)}</TableCell>
                  <TableCell className="text-right tabular-nums text-muted-foreground">{formatPercent(r.actual_denial_rate)}</TableCell>
                  <TableCell className="text-right tabular-nums">{formatCurrencyLKR(r.avg_bill)}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </CardContent>
      </Card>
    </div>
  )
}
