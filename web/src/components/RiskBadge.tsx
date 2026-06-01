import { Badge } from "@/components/ui/badge"
import { cn } from "@/lib/utils"
import type { RiskBand } from "@/types"

const COPY: Record<
  RiskBand,
  { label: string; variant: "success" | "warning" | "destructive"; dot: string }
> = {
  low: { label: "Low risk", variant: "success", dot: "bg-emerald-500" },
  medium: { label: "Medium risk", variant: "warning", dot: "bg-amber-500" },
  high: { label: "High risk", variant: "destructive", dot: "bg-red-500" },
}

export function RiskBadge({ band }: { band: RiskBand | null }) {
  if (!band) return <Badge variant="outline">—</Badge>
  const c = COPY[band]
  return (
    <Badge variant={c.variant} className="gap-1.5">
      <span className={cn("size-1.5 rounded-full", c.dot)} />
      {c.label}
    </Badge>
  )
}
