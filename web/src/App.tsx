import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { BrowserRouter, Route, Routes } from "react-router-dom"
import { ThemeProvider } from "@/components/ThemeProvider"
import { Layout } from "@/components/Layout"
import { Dashboard } from "@/pages/Dashboard"
import { ClaimsQueue } from "@/pages/ClaimsQueue"
import { ClaimDetail } from "@/pages/ClaimDetail"
import { PredictClaim } from "@/pages/PredictClaim"
import { Monitoring } from "@/pages/Monitoring"
import { ModelInsights } from "@/pages/ModelInsights"
import { BatchScore } from "@/pages/BatchScore"
import { Analytics } from "@/pages/Analytics"
import { ThresholdStudio } from "@/pages/ThresholdStudio"

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      refetchOnWindowFocus: false,
      staleTime: 60_000,
    },
  },
})

function App() {
  return (
    <ThemeProvider>
      <QueryClientProvider client={queryClient}>
        <BrowserRouter>
          <Routes>
            <Route element={<Layout />}>
              <Route index element={<Dashboard />} />
              <Route path="/predict" element={<PredictClaim />} />
              <Route path="/batch" element={<BatchScore />} />
              <Route path="/claims" element={<ClaimsQueue />} />
              <Route path="/claims/:id" element={<ClaimDetail />} />
              <Route path="/analytics" element={<Analytics />} />
              <Route path="/insights" element={<ModelInsights />} />
              <Route path="/threshold" element={<ThresholdStudio />} />
              <Route path="/monitoring" element={<Monitoring />} />
            </Route>
          </Routes>
        </BrowserRouter>
      </QueryClientProvider>
    </ThemeProvider>
  )
}

export default App
