import { useState } from "react"
import { useQuery } from "@tanstack/react-query"
import { Link } from "react-router-dom"
import { ChevronLeft, ChevronRight, ListChecks } from "lucide-react"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"
import { RiskBadge } from "@/components/RiskBadge"
import { api } from "@/lib/api"
import { formatCurrencyLKR, formatPercent } from "@/lib/utils"
import type { RiskBand } from "@/types"

const PAGE = 20

const BAND_FILTERS: { value: RiskBand | "all"; label: string }[] = [
  { value: "all", label: "All" },
  { value: "high", label: "High" },
  { value: "medium", label: "Medium" },
  { value: "low", label: "Low" },
]

export function ClaimsQueue() {
  const [band, setBand] = useState<RiskBand | "all">("all")
  const [page, setPage] = useState(0)

  const { data, isLoading } = useQuery({
    queryKey: ["claims", band, page],
    queryFn: () =>
      api.claims({
        limit: PAGE,
        offset: page * PAGE,
        risk_band: band === "all" ? undefined : band,
        sort: "predicted_proba",
        order: "desc",
      }),
  })

  const total = data?.total ?? 0
  const totalPages = Math.max(1, Math.ceil(total / PAGE))

  return (
    <div className="flex flex-col gap-6">
      <div className="flex items-end justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight flex items-center gap-2">
            <ListChecks className="size-6 text-primary" />
            <span className="text-gradient">Claims Queue</span>
          </h1>
          <p className="text-sm text-muted-foreground">
            Sorted by predicted denial risk (highest first).
          </p>
        </div>
        <div className="flex gap-1">
          {BAND_FILTERS.map((f) => (
            <Button
              key={f.value}
              variant={band === f.value ? "default" : "outline"}
              size="sm"
              onClick={() => {
                setBand(f.value)
                setPage(0)
              }}
            >
              {f.label}
            </Button>
          ))}
        </div>
      </div>

      <Card>
        <CardHeader>
          <CardTitle>
            {total.toLocaleString()} claim{total === 1 ? "" : "s"}
          </CardTitle>
        </CardHeader>
        <CardContent className="px-0">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead className="w-16">ID</TableHead>
                <TableHead>Diagnosis</TableHead>
                <TableHead>Department</TableHead>
                <TableHead>Insurance</TableHead>
                <TableHead className="text-right">Bill (LKR)</TableHead>
                <TableHead className="text-right">Denial risk</TableHead>
                <TableHead>Status</TableHead>
                <TableHead>Actual</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {isLoading &&
                Array.from({ length: 8 }).map((_, i) => (
                  <TableRow key={i}>
                    {Array.from({ length: 8 }).map((__, j) => (
                      <TableCell key={j}>
                        <Skeleton className="h-4 w-20" />
                      </TableCell>
                    ))}
                  </TableRow>
                ))}
              {data?.items.map((claim) => (
                <TableRow key={claim.id} className="cursor-pointer transition-colors hover:bg-muted/50">
                  <TableCell className="font-mono text-xs">
                    <Link to={`/claims/${claim.id}`} className="hover:underline">
                      #{claim.id}
                    </Link>
                  </TableCell>
                  <TableCell>
                    <Link to={`/claims/${claim.id}`} className="hover:underline">
                      {claim.Diagnosis ?? "—"}
                    </Link>
                  </TableCell>
                  <TableCell className="text-muted-foreground">
                    {claim.Department ?? "—"}
                  </TableCell>
                  <TableCell className="text-muted-foreground">
                    {claim.Insurance_Provider ?? "—"}
                  </TableCell>
                  <TableCell className="text-right tabular-nums">
                    {formatCurrencyLKR(claim.Total_Bill_LKR)}
                  </TableCell>
                  <TableCell className="text-right tabular-nums font-medium">
                    {formatPercent(claim.predicted_proba)}
                  </TableCell>
                  <TableCell>
                    <RiskBadge band={claim.risk_band} />
                  </TableCell>
                  <TableCell className="text-xs text-muted-foreground">
                    {claim.Claim_Status ?? "—"}
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </CardContent>
      </Card>

      <div className="flex items-center justify-between text-sm">
        <span className="text-muted-foreground">
          Page {page + 1} of {totalPages.toLocaleString()}
        </span>
        <div className="flex gap-2">
          <Button
            variant="outline"
            size="sm"
            disabled={page === 0}
            onClick={() => setPage((p) => Math.max(0, p - 1))}
          >
            <ChevronLeft className="size-4" /> Prev
          </Button>
          <Button
            variant="outline"
            size="sm"
            disabled={page >= totalPages - 1}
            onClick={() => setPage((p) => p + 1)}
          >
            Next <ChevronRight className="size-4" />
          </Button>
        </div>
      </div>
    </div>
  )
}
