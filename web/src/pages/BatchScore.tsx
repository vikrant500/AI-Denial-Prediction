import { useRef, useState, type ChangeEvent } from "react"
import { useMutation } from "@tanstack/react-query"
import { Download, FileSpreadsheet, Loader2, Upload } from "lucide-react"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import {
  Table, TableBody, TableCell, TableHead, TableHeader, TableRow,
} from "@/components/ui/table"
import { RiskBadge } from "@/components/RiskBadge"
import { api } from "@/lib/api"
import { formatPercent } from "@/lib/utils"
import type { ClaimOut, RiskBand } from "@/types"

const NUMERIC_FIELDS = new Set([
  "Patient_Age", "Lab_Tests_Conducted", "Medication_Cost_LKR", "Room_Charges_LKR",
  "Lab_Charges_LKR", "Doctor_Fee_LKR", "Total_Bill_LKR", "Length_of_Stay_Days", "Year", "Month",
])

// A small, dependency-free CSV parser that copes with quoted fields.
function parseCSV(text: string): Record<string, string>[] {
  const rows: string[][] = []
  let field = ""
  let row: string[] = []
  let inQuotes = false
  for (let i = 0; i < text.length; i++) {
    const ch = text[i]
    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') { field += '"'; i++ } else inQuotes = false
      } else field += ch
    } else if (ch === '"') inQuotes = true
    else if (ch === ",") { row.push(field); field = "" }
    else if (ch === "\n" || ch === "\r") {
      if (ch === "\r" && text[i + 1] === "\n") i++
      if (field !== "" || row.length) { row.push(field); rows.push(row); row = []; field = "" }
    } else field += ch
  }
  if (field !== "" || row.length) { row.push(field); rows.push(row) }
  if (rows.length < 2) return []
  const headers = rows[0].map((h) => h.trim())
  return rows.slice(1).map((r) =>
    Object.fromEntries(headers.map((h, i) => [h, (r[i] ?? "").trim()]))
  )
}

function toClaims(records: Record<string, string>[]): Partial<ClaimOut>[] {
  return records.map((rec) => {
    const claim: Record<string, unknown> = {}
    for (const [k, v] of Object.entries(rec)) {
      if (v === "") continue
      claim[k] = NUMERIC_FIELDS.has(k) ? Number(v) : v
    }
    return claim as Partial<ClaimOut>
  })
}

const SAMPLE_CSV = `Diagnosis,Department,Treatment_Type,Room_Type,Insurance_Provider,Payment_Method,Province,Patient_Age,Total_Bill_LKR,Surgery_Performed,Preauthorization_Required,Preauthorization_Obtained,Eligibility_Verified,Documents_Submitted,Coding_Accuracy_Flag
Hypertension,Cardiology,Medication Therapy,Semi-Private,Ceylinco Insurance,Insurance,Western,52,185000,No,No,No,Yes,Complete,Correct
Fracture,Orthopedics,Major Surgery,Private,HNB Assurance,Insurance,Central,71,920000,Yes,Yes,No,No,Incomplete,Incorrect
Asthma,General Medicine,Observation,General Ward,Softlogic Life,Card,Southern,33,64000,No,No,No,Yes,Complete,Correct
COVID-19,Emergency,ICU Admission,ICU,Sri Lanka Insurance,Insurance,Northern,60,540000,No,Yes,Yes,Yes,Complete,Incorrect`

export function BatchScore() {
  const [claims, setClaims] = useState<Partial<ClaimOut>[]>([])
  const [fileName, setFileName] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const fileInput = useRef<HTMLInputElement>(null)

  const mutation = useMutation({ mutationFn: (c: Partial<ClaimOut>[]) => api.predictBatch(c) })

  const ingest = (text: string, name: string) => {
    setError(null)
    const records = parseCSV(text)
    if (!records.length) { setError("Couldn't parse any rows. Check the CSV has a header and data."); return }
    const parsed = toClaims(records)
    setClaims(parsed)
    setFileName(name)
    mutation.mutate(parsed)
  }

  const onFile = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return
    file.text().then((t) => ingest(t, file.name))
  }

  const downloadResults = () => {
    if (!mutation.data) return
    const cols = ["Diagnosis", "Department", "Insurance_Provider", "Total_Bill_LKR"]
    const header = [...cols, "predicted_proba", "predicted_class", "risk_band"]
    const lines = [header.join(",")]
    mutation.data.results.forEach((res, i) => {
      const c = claims[i] as Record<string, unknown>
      const vals = cols.map((col) => c[col] ?? "")
      lines.push([...vals, res.predicted_proba.toFixed(4), res.predicted_class, res.risk_band].join(","))
    })
    const blob = new Blob([lines.join("\n")], { type: "text/csv" })
    const url = URL.createObjectURL(blob)
    const a = document.createElement("a")
    a.href = url
    a.download = "scored_claims.csv"
    a.click()
    URL.revokeObjectURL(url)
  }

  const data = mutation.data

  return (
    <div className="flex flex-col gap-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight flex items-center gap-2">
          <FileSpreadsheet className="size-6 text-primary" />
          <span className="text-gradient">Batch scoring</span>
        </h1>
        <p className="text-sm text-muted-foreground">
          Upload a CSV of claims to score them all at once. Columns follow the Dataset5 schema.
        </p>
      </div>

      <Card>
        <CardContent className="flex flex-wrap items-center gap-3 pt-0">
          <input ref={fileInput} type="file" accept=".csv,text/csv" className="hidden" onChange={onFile} />
          <Button onClick={() => fileInput.current?.click()}>
            <Upload className="size-4" /> Upload CSV
          </Button>
          <Button variant="outline" onClick={() => ingest(SAMPLE_CSV, "sample.csv")}>
            Load sample
          </Button>
          {fileName && <span className="text-sm text-muted-foreground">{fileName} · {claims.length} rows</span>}
          {mutation.isPending && <Loader2 className="size-4 animate-spin text-muted-foreground" />}
          <div className="ml-auto">
            <Button variant="outline" disabled={!data} onClick={downloadResults}>
              <Download className="size-4" /> Download results
            </Button>
          </div>
        </CardContent>
      </Card>

      {error && (
        <div className="rounded-md border border-destructive/40 bg-destructive/5 p-4 text-sm text-destructive">
          {error}
        </div>
      )}
      {mutation.isError && (
        <div className="rounded-md border border-destructive/40 bg-destructive/5 p-4 text-sm text-destructive">
          Scoring failed — is the API running on port 8000?
        </div>
      )}

      {data && (
        <>
          <div className="grid gap-4 grid-cols-1 sm:grid-cols-3">
            <Mini label="Claims scored" value={data.count.toLocaleString()} />
            <Mini label="Predicted denied" value={data.denied.toLocaleString()} tone="red" />
            <Mini label="Denial rate" value={formatPercent(data.count ? data.denied / data.count : 0)} />
          </div>

          <Card>
            <CardHeader>
              <CardTitle>Results</CardTitle>
            </CardHeader>
            <CardContent className="px-0">
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead className="w-12">#</TableHead>
                    <TableHead>Diagnosis</TableHead>
                    <TableHead>Department</TableHead>
                    <TableHead>Insurance</TableHead>
                    <TableHead className="text-right">Denial risk</TableHead>
                    <TableHead>Band</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {data.results.map((res) => {
                    const c = claims[res.index] as Record<string, unknown>
                    return (
                      <TableRow key={res.index}>
                        <TableCell className="font-mono text-xs text-muted-foreground">{res.index + 1}</TableCell>
                        <TableCell>{String(c?.Diagnosis ?? "—")}</TableCell>
                        <TableCell className="text-muted-foreground">{String(c?.Department ?? "—")}</TableCell>
                        <TableCell className="text-muted-foreground">{String(c?.Insurance_Provider ?? "—")}</TableCell>
                        <TableCell className="text-right tabular-nums font-medium">
                          {formatPercent(res.predicted_proba)}
                        </TableCell>
                        <TableCell><RiskBadge band={res.risk_band as RiskBand} /></TableCell>
                      </TableRow>
                    )
                  })}
                </TableBody>
              </Table>
            </CardContent>
          </Card>
        </>
      )}
    </div>
  )
}

function Mini({ label, value, tone }: { label: string; value: string; tone?: "red" }) {
  return (
    <Card className="card-hover">
      <CardContent className="pt-0">
        <p className="text-sm font-medium text-muted-foreground">{label}</p>
        <div className={cnTone(tone)}>{value}</div>
      </CardContent>
    </Card>
  )
}

function cnTone(tone?: "red") {
  return tone === "red"
    ? "mt-1 text-2xl font-semibold tabular-nums tracking-tight text-red-600 dark:text-red-400"
    : "mt-1 text-2xl font-semibold tabular-nums tracking-tight"
}
