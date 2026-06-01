import axios from "axios"
import type {
  AnalyticsResponse,
  BatchPredictOut,
  ClaimListResponse,
  ClaimOut,
  ClaimsQuery,
  DashboardMetrics,
  DriftResponse,
  ExplanationOut,
  FeedbackSummary,
  ModelInsights,
  PredictionOut,
  ScoreDistribution,
} from "@/types"

const http = axios.create({
  baseURL: "",
  headers: { "Content-Type": "application/json" },
})

export const api = {
  health: async () => (await http.get<{ status: string }>("/health")).data,

  dashboard: async (): Promise<DashboardMetrics> =>
    (await http.get<DashboardMetrics>("/api/dashboard/metrics")).data,

  claims: async (params: ClaimsQuery = {}): Promise<ClaimListResponse> =>
    (await http.get<ClaimListResponse>("/api/claims", { params })).data,

  claim: async (id: number): Promise<ClaimOut> =>
    (await http.get<ClaimOut>(`/api/claims/${id}`)).data,

  explanation: async (id: number): Promise<ExplanationOut> =>
    (await http.get<ExplanationOut>(`/api/claims/${id}/explanation`)).data,

  predict: async (claim: Partial<ClaimOut>): Promise<PredictionOut> =>
    (await http.post<PredictionOut>("/api/predict", claim)).data,

  explain: async (claim: Partial<ClaimOut>): Promise<ExplanationOut> =>
    (await http.post<ExplanationOut>("/api/explain", claim)).data,

  drift: async (): Promise<DriftResponse> =>
    (await http.get<DriftResponse>("/api/dashboard/drift")).data,

  feedbackSummary: async (): Promise<FeedbackSummary> =>
    (await http.get<FeedbackSummary>("/api/dashboard/feedback-summary")).data,

  submitFeedback: async (id: number, feedback: "agree" | "disagree"): Promise<ClaimOut> =>
    (await http.post<ClaimOut>(`/api/claims/${id}/feedback`, { feedback })).data,

  modelInsights: async (): Promise<ModelInsights> =>
    (await http.get<ModelInsights>("/api/model/insights")).data,

  predictBatch: async (claims: Partial<ClaimOut>[]): Promise<BatchPredictOut> =>
    (await http.post<BatchPredictOut>("/api/predict/batch", { claims })).data,

  analytics: async (dimension: string): Promise<AnalyticsResponse> =>
    (await http.get<AnalyticsResponse>("/api/analytics", { params: { dimension } })).data,

  scoreDistribution: async (): Promise<ScoreDistribution> =>
    (await http.get<ScoreDistribution>("/api/dashboard/score-distribution")).data,
}
