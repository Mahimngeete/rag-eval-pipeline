import { NavLink } from "react-router-dom";
import Icon from "../ui/Icon";
import { NAV_ITEMS } from "./navItems";

export default function Sidebar({ open = false, onClose = () => {} }) {
  return (
    <>
      {open && <div className="fixed inset-0 z-30 bg-black/40 md:hidden" aria-hidden onClick={onClose} />}
      <aside
        id="main-navigation"
        onKeyDown={(e) => e.key === "Escape" && onClose()}
        className={`fixed inset-y-0 left-0 z-40 flex w-60 shrink-0 flex-col border-r border-border bg-surface transition-transform md:static md:translate-x-0 ${
          open ? "translate-x-0" : "invisible -translate-x-full md:visible"
        }`}
      >
        <div className="flex h-14 items-center gap-2 border-b border-border px-5">
          <span className="h-5 w-5 rounded bg-gradient-to-br from-accent to-accent-2" aria-hidden />
          <span className="font-semibold tracking-tight">RAGBench</span>
        </div>
        <nav aria-label="Main" className="flex-1 space-y-0.5 p-3">
          {NAV_ITEMS.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.end}
              onClick={onClose}
              className={({ isActive }) =>
                `flex items-center gap-3 rounded-md px-3 py-2 text-sm transition-colors ${
                  isActive
                    ? "bg-accent/12 font-medium text-accent"
                    : "text-muted hover:bg-surface-2 hover:text-fg"
                }`
              }
            >
              <Icon name={item.icon} />
              {item.label}
            </NavLink>
          ))}
        </nav>
        <p className="border-t border-border px-5 py-3 font-mono text-[11px] text-muted">v0.1.0</p>
      </aside>
    </>
  );
}
