import { useMemo, useState } from "react"
import { useQuery } from "@tanstack/react-query"
import {
  Bar, BarChart, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts"
import {
  AlertTriangle, CheckCircle2, Lightbulb, Loader2, RotateCcw, Sparkles,
} from "lucide-react"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Separator } from "@/components/ui/separator"
import { Button } from "@/components/ui/button"
import { RiskBadge } from "@/components/RiskBadge"
import { api } from "@/lib/api"
import { cn, formatPercent } from "@/lib/utils"
import type { ClaimOut } from "@/types"
import {
  CODING, DEFAULT_CLAIM, DEPARTMENTS, DIAGNOSES, DISTRICTS, DOCS, GENDERS,
  INSURERS, PAYMENT_METHODS, PROVINCES, ROOM_TYPES, TREATMENT_TYPES, YES_NO,
} from "@/lib/options"

type Draft = Partial<ClaimOut>

// The four flags the model leans on hardest (≈94% of importance) plus the
// preauth requirement that gates one of them — the levers of the what-if panel.
const QUALITY_FLAGS = [
  { key: "Documents_Submitted", label: "Documents submitted", options: DOCS, bad: "Incomplete" },
  { key: "Eligibility_Verified", label: "Eligibility verified", options: YES_NO, bad: "No" },
  { key: "Coding_Accuracy_Flag", label: "Coding accuracy", options: CODING, bad: "Incorrect" },
  { key: "Preauthorization_Required", label: "Preauth required", options: YES_NO, bad: null },
  { key: "Preauthorization_Obtained", label: "Preauth obtained", options: YES_NO, bad: "No" },
] as const

export function PredictClaim() {
  const [draft, setDraft] = useState<Draft>({ ...DEFAULT_CLAIM })

  const set = (key: keyof Draft, value: string | number) =>
    setDraft((d) => ({ ...d, [key]: value }))

  // Live scoring: the query key embeds the whole draft, so editing any field
  // (especially flipping a quality flag) re-scores against the model instantly.
  const { data: explanation, isError, isFetching } = useQuery({
    queryKey: ["predict-explain", draft],
    queryFn: () => api.explain(draft),
    staleTime: Infinity,
  })

  const chartData = useMemo(
    () =>
      (explanation?.top_features ?? [])
        .slice()
        .reverse()
        .map((f) => ({
          name: `${f.feature.replaceAll("_", " ")} = ${f.value ?? "—"}`,
          shap: f.shap_value,
        })),
    [explanation]
  )

  const proba = explanation?.predicted_proba ?? null

  return (
    <div className="flex flex-col gap-6">
      <div className="flex items-start justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight flex items-center gap-2">
            <Sparkles className="size-6 text-primary" />
            <span className="text-gradient">Score a claim</span>
          </h1>
          <p className="text-sm text-muted-foreground">
            Enter claim details to get a live denial prediction. Toggle the
            submission-quality flags on the right to run what-if scenarios.
          </p>
        </div>
        <Button variant="outline" onClick={() => setDraft({ ...DEFAULT_CLAIM })}>
          <RotateCcw className="size-4" /> Reset
        </Button>
      </div>

      <div className="grid gap-6 grid-cols-1 lg:grid-cols-5">
        {/* ---- Left: descriptive claim fields ---- */}
        <div className="lg:col-span-3 flex flex-col gap-6">
          <Card>
            <CardHeader>
              <CardTitle>Clinical &amp; billing details</CardTitle>
            </CardHeader>
            <CardContent>
              <div className="grid gap-4 grid-cols-1 sm:grid-cols-2">
                <SelectField label="Diagnosis" value={draft.Diagnosis} options={DIAGNOSES}
                  onChange={(v) => set("Diagnosis", v)} />
                <SelectField label="Department" value={draft.Department} options={DEPARTMENTS}
                  onChange={(v) => set("Department", v)} />
                <SelectField label="Treatment type" value={draft.Treatment_Type} options={TREATMENT_TYPES}
                  onChange={(v) => set("Treatment_Type", v)} />
                <SelectField label="Room type" value={draft.Room_Type} options={ROOM_TYPES}
                  onChange={(v) => set("Room_Type", v)} />
                <SelectField label="Surgery performed" value={draft.Surgery_Performed} options={YES_NO}
                  onChange={(v) => set("Surgery_Performed", v)} />
                <NumberField label="Length of stay (days)" value={draft.Length_of_Stay_Days}
                  onChange={(v) => set("Length_of_Stay_Days", v)} />
                <NumberField label="Total bill (LKR)" value={draft.Total_Bill_LKR} step={1000}
                  onChange={(v) => set("Total_Bill_LKR", v)} />
                <NumberField label="Patient age" value={draft.Patient_Age}
                  onChange={(v) => set("Patient_Age", v)} />
                <SelectField label="Patient gender" value={draft.Patient_Gender} options={GENDERS}
                  onChange={(v) => set("Patient_Gender", v)} />
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Coverage &amp; location</CardTitle>
            </CardHeader>
            <CardContent>
              <div className="grid gap-4 grid-cols-1 sm:grid-cols-2">
                <SelectField label="Insurance provider" value={draft.Insurance_Provider} options={INSURERS}
                  onChange={(v) => set("Insurance_Provider", v)} />
                <SelectField label="Payment method" value={draft.Payment_Method} options={PAYMENT_METHODS}
                  onChange={(v) => set("Payment_Method", v)} />
                <SelectField label="Province" value={draft.Province} options={PROVINCES}
                  onChange={(v) => set("Province", v)} />
                <SelectField label="District" value={draft.District} options={DISTRICTS}
                  onChange={(v) => set("District", v)} />
              </div>
            </CardContent>
          </Card>
        </div>

        {/* ---- Right: live prediction + what-if levers ---- */}
        <div className="lg:col-span-2 flex flex-col gap-6">
          <Card className="lg:sticky lg:top-6">
            <CardHeader>
              <CardTitle className="flex items-center justify-between">
                <span>Live prediction</span>
                {isFetching && <Loader2 className="size-4 animate-spin text-muted-foreground" />}
              </CardTitle>
            </CardHeader>
            <CardContent>
              {isError ? (
                <p className="text-sm text-destructive">Could not score this claim — is the API running?</p>
              ) : (
                <>
                  <div className="flex items-end justify-between">
                    <div>
                      <div className="text-4xl font-semibold tabular-nums">
                        {proba === null ? "—" : formatPercent(proba)}
                      </div>
                      <p className="text-xs text-muted-foreground mt-1">
                        Predicted probability of denial
                      </p>
                    </div>
                    {explanation && <RiskBadge band={explanation.risk_band} />}
                  </div>
                  {/* probability bar */}
                  <div className="mt-3 h-2 w-full rounded-full bg-muted overflow-hidden">
                    <div
                      className={cn(
                        "h-full transition-all duration-300",
                        (proba ?? 0) >= 0.66 ? "bg-red-500"
                          : (proba ?? 0) >= 0.33 ? "bg-amber-500" : "bg-emerald-500"
                      )}
                      style={{ width: `${Math.round((proba ?? 0) * 100)}%` }}
                    />
                  </div>
                  <p className="mt-2 text-sm">
                    {explanation?.predicted_class === "Denied"
                      ? "Model predicts this claim will be denied."
                      : "Model predicts this claim will be approved."}
                  </p>
                </>
              )}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Submission-quality flags (what-if)</CardTitle>
            </CardHeader>
            <CardContent className="flex flex-col gap-4">
              {QUALITY_FLAGS.map((flag) => (
                <div key={flag.key}>
                  <p className="text-sm font-medium mb-1.5">{flag.label}</p>
                  <SegToggle
                    options={flag.options}
                    value={draft[flag.key as keyof Draft] as string | undefined}
                    badValue={flag.bad}
                    onChange={(v) => set(flag.key as keyof Draft, v)}
                  />
                </div>
              ))}
            </CardContent>
          </Card>
        </div>
      </div>

      {/* ---- SHAP + suggestions, full width ---- */}
      <div className="grid gap-6 grid-cols-1 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle>Why? Feature contributions (SHAP)</CardTitle>
          </CardHeader>
          <CardContent>
            {chartData.length === 0 ? (
              <p className="text-sm text-muted-foreground">No explanation yet.</p>
            ) : (
              <>
                <div className="h-72">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={chartData} layout="vertical" margin={{ left: 20, right: 40 }}>
                      <XAxis type="number" fontSize={11} />
                      <YAxis type="category" dataKey="name" width={240} fontSize={11} />
                      <Tooltip formatter={(v) => Number(v).toFixed(3)} labelFormatter={(l) => l} />
                      <Bar dataKey="shap" radius={[0, 4, 4, 0]}>
                        {chartData.map((d, i) => (
                          <Cell key={i} fill={d.shap > 0 ? "#ef4444" : "#10b981"} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <Separator className="my-4" />
                <div className="flex flex-wrap gap-4 text-xs text-muted-foreground">
                  <span className="flex items-center gap-1.5">
                    <span className="size-2.5 rounded-sm bg-red-500" /> Increases denial risk
                  </span>
                  <span className="flex items-center gap-1.5">
                    <span className="size-2.5 rounded-sm bg-emerald-500" /> Decreases denial risk
                  </span>
                  {explanation && (
                    <span className="ml-auto">Base value: {explanation.base_value.toFixed(3)}</span>
                  )}
                </div>
              </>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Lightbulb className="size-4 text-amber-500" /> Suggested fixes
            </CardTitle>
          </CardHeader>
          <CardContent>
            {!explanation ? (
              <p className="text-sm text-muted-foreground">No explanation yet.</p>
            ) : explanation.suggested_fixes.length === 0 ? (
              <div className="flex items-center gap-2 text-sm text-emerald-700 dark:text-emerald-400">
                <CheckCircle2 className="size-4" />
                No issues detected — this claim appears submission-ready.
              </div>
            ) : (
              <ul className="space-y-2">
                {explanation.suggested_fixes.map((fix, i) => (
                  <li key={i} className="flex items-start gap-2 text-sm">
                    <AlertTriangle className="size-4 mt-0.5 text-amber-500 shrink-0" />
                    <span>{fix}</span>
                  </li>
                ))}
              </ul>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  )
}

// ---- small field components (native controls, styled to match the vendored UI) ----

const inputCls =
  "h-9 w-full rounded-md border border-input bg-transparent px-3 py-1 text-sm shadow-sm " +
  "focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"

function SelectField({
  label, value, options, onChange,
}: {
  label: string
  value: string | null | undefined
  options: readonly string[]
  onChange: (v: string) => void
}) {
  return (
    <label className="flex flex-col gap-1.5">
      <span className="text-sm font-medium">{label}</span>
      <select className={inputCls} value={value ?? ""} onChange={(e) => onChange(e.target.value)}>
        {options.map((o) => (
          <option key={o} value={o}>{o}</option>
        ))}
      </select>
    </label>
  )
}

function NumberField({
  label, value, onChange, step = 1,
}: {
  label: string
  value: number | null | undefined
  onChange: (v: number) => void
  step?: number
}) {
  return (
    <label className="flex flex-col gap-1.5">
      <span className="text-sm font-medium">{label}</span>
      <input
        type="number"
        className={inputCls}
        value={value ?? ""}
        step={step}
        onChange={(e) => onChange(Number(e.target.value))}
      />
    </label>
  )
}

function SegToggle({
  options, value, badValue, onChange,
}: {
  options: readonly string[]
  value: string | undefined
  badValue: string | null
  onChange: (v: string) => void
}) {
  return (
    <div className="inline-flex rounded-md border p-0.5 bg-muted/50">
      {options.map((o) => {
        const active = value === o
        const isBad = o === badValue
        return (
          <button
            key={o}
            type="button"
            onClick={() => onChange(o)}
            className={cn(
              "px-3 py-1 text-sm rounded transition-colors",
              active
                ? isBad
                  ? "bg-red-500 text-white"
                  : "bg-emerald-500 text-white"
                : "text-muted-foreground hover:text-foreground"
            )}
          >
            {o}
          </button>
        )
      })}
    </div>
  )
}
