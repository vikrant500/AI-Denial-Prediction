import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { Link, useParams } from "react-router-dom"
import {
  ArrowLeft, CheckCircle2, AlertTriangle, Lightbulb, ThumbsDown, ThumbsUp,
} from "lucide-react"
import { Button } from "@/components/ui/button"
import {
  Bar,
  BarChart,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Skeleton } from "@/components/ui/skeleton"
import { Separator } from "@/components/ui/separator"
import { RiskBadge } from "@/components/RiskBadge"
import { api } from "@/lib/api"
import { formatCurrencyLKR, formatPercent } from "@/lib/utils"

export function ClaimDetail() {
  const { id } = useParams<{ id: string }>()
  const claimId = Number(id)

  const claimQuery = useQuery({
    queryKey: ["claim", claimId],
    queryFn: () => api.claim(claimId),
    enabled: !Number.isNaN(claimId),
  })

  const explanationQuery = useQuery({
    queryKey: ["claim-explanation", claimId],
    queryFn: () => api.explanation(claimId),
    enabled: !Number.isNaN(claimId),
  })

  const queryClient = useQueryClient()
  const feedbackMutation = useMutation({
    mutationFn: (feedback: "agree" | "disagree") => api.submitFeedback(claimId, feedback),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["claim", claimId] })
      queryClient.invalidateQueries({ queryKey: ["feedback-summary"] })
    },
  })

  const claim = claimQuery.data
  const explanation = explanationQuery.data

  return (
    <div className="flex flex-col gap-6">
      <div>
        <Link
          to="/claims"
          className="inline-flex items-center gap-2 text-sm text-muted-foreground hover:text-foreground"
        >
          <ArrowLeft className="size-4" /> Back to queue
        </Link>
      </div>

      <div className="flex items-start justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">
            Claim #{claimId}
          </h1>
          {claim && (
            <p className="text-sm text-muted-foreground">
              {claim.Diagnosis} · {claim.Department} ·{" "}
              {claim.Insurance_Provider ?? "No insurer on file"}
            </p>
          )}
        </div>
        {claim && <RiskBadge band={claim.risk_band} />}
      </div>

      <div className="grid gap-4 grid-cols-1 md:grid-cols-3">
        <Card>
          <CardHeader>
            <CardTitle>Predicted denial probability</CardTitle>
          </CardHeader>
          <CardContent>
            {claim ? (
              <div className="text-3xl font-semibold tabular-nums">
                {formatPercent(claim.predicted_proba)}
              </div>
            ) : (
              <Skeleton className="h-9 w-24" />
            )}
            <p className="text-xs text-muted-foreground mt-1">
              {claim?.predicted_class === "Denied"
                ? "Model predicts this claim will be denied."
                : "Model predicts this claim will be approved."}
            </p>
          </CardContent>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle>Total bill</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="text-3xl font-semibold tabular-nums">
              {claim ? formatCurrencyLKR(claim.Total_Bill_LKR) : <Skeleton className="h-9 w-32" />}
            </div>
            {claim && (
              <p className="text-xs text-muted-foreground mt-1">
                Length of stay: {claim.Length_of_Stay_Days ?? "—"} days
              </p>
            )}
          </CardContent>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle>Ground truth</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="text-3xl font-semibold tabular-nums">
              {claim?.Claim_Status ?? "—"}
            </div>
            <p className="text-xs text-muted-foreground mt-1">
              From the source labeled dataset
            </p>
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader>
          <CardTitle>Reviewer feedback</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="flex flex-wrap items-center gap-3">
            <span className="text-sm text-muted-foreground">
              Do you agree with the model's prediction?
            </span>
            <Button
              variant={claim?.reviewer_feedback === "agree" ? "default" : "outline"}
              size="sm"
              disabled={feedbackMutation.isPending}
              onClick={() => feedbackMutation.mutate("agree")}
            >
              <ThumbsUp className="size-4" /> Agree
            </Button>
            <Button
              variant={claim?.reviewer_feedback === "disagree" ? "destructive" : "outline"}
              size="sm"
              disabled={feedbackMutation.isPending}
              onClick={() => feedbackMutation.mutate("disagree")}
            >
              <ThumbsDown className="size-4" /> Disagree
            </Button>
            {claim?.reviewer_feedback && (
              <span className="text-xs text-muted-foreground">
                Recorded — feeds the retraining signal on the Monitoring page.
              </span>
            )}
          </div>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Feature contributions (SHAP)</CardTitle>
        </CardHeader>
        <CardContent>
          {!explanation ? (
            <Skeleton className="h-72" />
          ) : (
            <>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={explanation.top_features
                      .slice()
                      .reverse()
                      .map((f) => ({
                        name: `${f.feature.replaceAll("_", " ")} = ${f.value ?? "—"}`,
                        shap: f.shap_value,
                      }))}
                    layout="vertical"
                    margin={{ left: 20, right: 40 }}
                  >
                    <XAxis type="number" fontSize={11} />
                    <YAxis type="category" dataKey="name" width={280} fontSize={11} />
                    <Tooltip
                      formatter={(v) => Number(v).toFixed(3)}
                      labelFormatter={(l) => l}
                    />
                    <Bar dataKey="shap" radius={[0, 4, 4, 0]}>
                      {explanation.top_features
                        .slice()
                        .reverse()
                        .map((f, i) => (
                          <Cell
                            key={i}
                            fill={f.shap_value > 0 ? "#ef4444" : "#10b981"}
                          />
                        ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <Separator className="my-4" />
              <div className="flex flex-wrap gap-4 text-xs text-muted-foreground">
                <span className="flex items-center gap-1.5">
                  <span className="size-2.5 rounded-sm bg-red-500" />
                  Increases denial risk
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="size-2.5 rounded-sm bg-emerald-500" />
                  Decreases denial risk
                </span>
                <span className="ml-auto">
                  Base value: {explanation.base_value.toFixed(3)}
                </span>
              </div>
            </>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <Lightbulb className="size-4 text-amber-500" />
            Suggested fixes
          </CardTitle>
        </CardHeader>
        <CardContent>
          {!explanation ? (
            <Skeleton className="h-20" />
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

      {claim && (
        <Card>
          <CardHeader>
            <CardTitle>Claim details</CardTitle>
          </CardHeader>
          <CardContent>
            <dl className="grid gap-x-6 gap-y-2 grid-cols-1 md:grid-cols-2 lg:grid-cols-3 text-sm">
              <Field label="Patient age" value={claim.Patient_Age} />
              <Field label="Patient gender" value={claim.Patient_Gender} />
              <Field label="District" value={claim.District} />
              <Field label="Province" value={claim.Province} />
              <Field label="Doctor specialty" value={claim.Doctor_Specialty} />
              <Field label="Room type" value={claim.Room_Type} />
              <Field label="Treatment" value={claim.Treatment_Type} />
              <Field label="Surgery performed" value={claim.Surgery_Performed} />
              <Field label="Lab tests" value={claim.Lab_Tests_Conducted} />
              <Field
                label="Medication cost"
                value={formatCurrencyLKR(claim.Medication_Cost_LKR)}
              />
              <Field
                label="Room charges"
                value={formatCurrencyLKR(claim.Room_Charges_LKR)}
              />
              <Field
                label="Doctor fee"
                value={formatCurrencyLKR(claim.Doctor_Fee_LKR)}
              />
              <Field
                label="Preauth required"
                value={claim.Preauthorization_Required}
              />
              <Field
                label="Preauth obtained"
                value={claim.Preauthorization_Obtained}
              />
              <Field
                label="Eligibility verified"
                value={claim.Eligibility_Verified}
              />
              <Field
                label="Documents"
                value={claim.Documents_Submitted}
                bad={claim.Documents_Submitted === "Incomplete"}
              />
              <Field
                label="Coding accuracy"
                value={claim.Coding_Accuracy_Flag}
                bad={claim.Coding_Accuracy_Flag === "Incorrect"}
              />
              <Field label="Payment method" value={claim.Payment_Method} />
            </dl>
          </CardContent>
        </Card>
      )}
    </div>
  )
}

function Field({
  label,
  value,
  bad,
}: {
  label: string
  value: string | number | null | undefined
  bad?: boolean
}) {
  return (
    <div className="flex justify-between gap-2 border-b py-1.5 last:border-0">
      <dt className="text-muted-foreground">{label}</dt>
      <dd className={bad ? "font-medium text-red-600 dark:text-red-400" : "font-medium"}>
        {value ?? "—"}
      </dd>
    </div>
  )
}
