import { useTheme } from "../../context/ThemeContext";
import { useHealth } from "../../hooks/useBackend";
import Icon from "../ui/Icon";

function BackendStatus() {
  const { data, isLoading, isError } = useHealth();
  let tone = "bg-muted";
  let label = "Checking backend…";
  if (isError) {
    tone = "bg-danger";
    label = "Backend unreachable";
  } else if (data) {
    tone = data.status === "ok" ? "bg-success" : "bg-warning";
    label = data.status === "ok" ? "Backend healthy" : "Backend degraded";
  }
  return (
    <span className="flex items-center gap-2 text-xs text-muted" aria-live="polite">
      <span className={`h-2 w-2 rounded-full ${isLoading ? "animate-pulse" : ""} ${tone}`} />
      {label}
    </span>
  );
}

export default function Topbar({ navOpen = false, onToggleNav = () => {} }) {
  const { theme, toggle } = useTheme();
  return (
    <header className="flex h-14 items-center justify-end gap-4 border-b border-border bg-surface px-4 md:px-6">
      <button
        type="button"
        onClick={onToggleNav}
        className="mr-auto rounded-md p-2 text-muted hover:bg-surface-2 hover:text-fg md:hidden"
        aria-label="Menu"
        aria-expanded={navOpen}
        aria-controls="main-navigation"
      >
        <Icon name="menu" />
      </button>
      <BackendStatus />
      <button
        type="button"
        onClick={toggle}
        className="rounded-md p-2 text-muted hover:bg-surface-2 hover:text-fg"
        aria-label={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
      >
        <Icon name={theme === "dark" ? "sun" : "moon"} />
      </button>
    </header>
  );
}
