import { NavLink, Outlet, useLocation } from "react-router-dom"
import {
  Activity, BarChart3, Brain, FileSpreadsheet, LayoutDashboard, ListChecks,
  ShieldCheck, SlidersHorizontal, Sparkles,
} from "lucide-react"
import { ThemeToggle } from "@/components/ThemeToggle"
import { cn } from "@/lib/utils"

const NAV_SECTIONS = [
  {
    title: "Workspace",
    items: [
      { to: "/", label: "Dashboard", icon: LayoutDashboard, end: true },
      { to: "/predict", label: "Score a Claim", icon: Sparkles, end: false },
      { to: "/batch", label: "Batch Scoring", icon: FileSpreadsheet, end: false },
      { to: "/claims", label: "Claims Queue", icon: ListChecks, end: false },
    ],
  },
  {
    title: "Insights",
    items: [
      { to: "/analytics", label: "Analytics", icon: BarChart3, end: false },
      { to: "/insights", label: "Model Insights", icon: Brain, end: false },
      { to: "/threshold", label: "Threshold Studio", icon: SlidersHorizontal, end: false },
      { to: "/monitoring", label: "Monitoring", icon: Activity, end: false },
    ],
  },
]

const ALL_ITEMS = NAV_SECTIONS.flatMap((s) => s.items)

function currentTitle(pathname: string): string {
  if (pathname.startsWith("/claims/")) return "Claim Detail"
  const match = ALL_ITEMS.find((n) =>
    n.end ? pathname === n.to : pathname.startsWith(n.to) && n.to !== "/"
  )
  return match?.label ?? "Dashboard"
}

export function Layout() {
  const { pathname } = useLocation()

  return (
    <div className="flex min-h-screen bg-background">
      {/* Sidebar */}
      <aside className="hidden w-64 shrink-0 flex-col border-r bg-sidebar text-sidebar-foreground md:flex">
        <div className="flex h-16 items-center gap-3 border-b px-5">
          <div className="grid size-9 place-items-center rounded-xl bg-brand-gradient shadow-lg shadow-primary/30">
            <ShieldCheck className="size-5 text-white" />
          </div>
          <div className="leading-tight">
            <div className="text-sm font-semibold tracking-tight">Denial Prediction</div>
            <div className="text-[11px] text-muted-foreground">Reviewer workspace</div>
          </div>
        </div>

        <nav className="flex flex-1 flex-col gap-1 overflow-y-auto p-3">
          {NAV_SECTIONS.map((section) => (
            <div key={section.title} className="flex flex-col gap-1">
              <p className="px-3 pb-1 pt-3 text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
                {section.title}
              </p>
              {section.items.map(({ to, label, icon: Icon, end }) => (
                <NavLink
                  key={to}
                  to={to}
                  end={end}
                  className={({ isActive }) =>
                    cn(
                      "group relative flex items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium transition-all",
                      isActive
                        ? "bg-accent text-accent-foreground"
                        : "text-muted-foreground hover:bg-accent/60 hover:text-foreground"
                    )
                  }
                >
                  {({ isActive }) => (
                    <>
                      <span
                        className={cn(
                          "absolute left-0 top-1/2 h-5 -translate-y-1/2 rounded-r-full bg-brand-gradient transition-all",
                          isActive ? "w-1 opacity-100" : "w-0 opacity-0"
                        )}
                      />
                      <Icon
                        className={cn(
                          "size-4 transition-colors",
                          isActive ? "text-primary" : "text-muted-foreground group-hover:text-foreground"
                        )}
                      />
                      {label}
                    </>
                  )}
                </NavLink>
              ))}
            </div>
          ))}

          <div className="mt-auto rounded-lg border bg-card/50 p-3 text-[11px] text-muted-foreground">
            <p className="font-medium text-foreground">XGBoost · SHAP</p>
            <p className="mt-0.5">ROC-AUC 0.94 · 50k claims</p>
          </div>
        </nav>
      </aside>

      {/* Main */}
      <main className="flex flex-1 flex-col overflow-auto bg-dotted">
        <header className="sticky top-0 z-20 flex h-16 items-center justify-between border-b px-5 glass md:px-8">
          <div className="flex items-center gap-3">
            <div className="grid size-8 place-items-center rounded-lg bg-brand-gradient shadow-md shadow-primary/30 md:hidden">
              <ShieldCheck className="size-4 text-white" />
            </div>
            <div>
              <h2 className="text-sm font-semibold leading-tight">{currentTitle(pathname)}</h2>
              <p className="text-[11px] text-muted-foreground">Insurance claim review</p>
            </div>
          </div>
          <ThemeToggle />
        </header>

        <div key={pathname} className="animate-page p-5 md:p-8">
          <Outlet />
        </div>
      </main>
    </div>
  )
}
