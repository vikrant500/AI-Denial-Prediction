import { createContext, useContext, useEffect, useState, type ReactNode } from "react"

type Theme = "light" | "dark" | "system"

interface ThemeContextValue {
  theme: Theme // the user's selection (may be "system")
  resolvedTheme: "light" | "dark" // what's actually applied
  setTheme: (t: Theme) => void
  toggle: () => void // cycle light → dark
}

const ThemeContext = createContext<ThemeContextValue | null>(null)

const STORAGE_KEY = "theme"

function systemPrefersDark(): boolean {
  return window.matchMedia("(prefers-color-scheme: dark)").matches
}

function resolve(theme: Theme): "light" | "dark" {
  if (theme === "system") return systemPrefersDark() ? "dark" : "light"
  return theme
}

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [theme, setThemeState] = useState<Theme>(() => {
    const stored = localStorage.getItem(STORAGE_KEY) as Theme | null
    return stored ?? "system"
  })
  const [resolvedTheme, setResolvedTheme] = useState<"light" | "dark">(() => resolve(theme))

  // Apply the resolved theme to <html> and keep it in sync.
  useEffect(() => {
    const applied = resolve(theme)
    setResolvedTheme(applied)
    document.documentElement.classList.toggle("dark", applied === "dark")
  }, [theme])

  // Follow OS changes while in "system" mode.
  useEffect(() => {
    if (theme !== "system") return
    const mq = window.matchMedia("(prefers-color-scheme: dark)")
    const onChange = () => {
      const applied = systemPrefersDark() ? "dark" : "light"
      setResolvedTheme(applied)
      document.documentElement.classList.toggle("dark", applied === "dark")
    }
    mq.addEventListener("change", onChange)
    return () => mq.removeEventListener("change", onChange)
  }, [theme])

  const setTheme = (t: Theme) => {
    if (t === "system") localStorage.removeItem(STORAGE_KEY)
    else localStorage.setItem(STORAGE_KEY, t)
    setThemeState(t)
  }

  const toggle = () => setTheme(resolve(theme) === "dark" ? "light" : "dark")

  return (
    <ThemeContext.Provider value={{ theme, resolvedTheme, setTheme, toggle }}>
      {children}
    </ThemeContext.Provider>
  )
}

// eslint-disable-next-line react-refresh/only-export-components
export function useTheme(): ThemeContextValue {
  const ctx = useContext(ThemeContext)
  if (!ctx) throw new Error("useTheme must be used within ThemeProvider")
  return ctx
}
