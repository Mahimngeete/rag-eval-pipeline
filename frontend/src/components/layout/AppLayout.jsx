import { Suspense, useState } from "react";
import { Outlet } from "react-router-dom";
import Sidebar from "./Sidebar";
import Topbar from "./Topbar";

export default function AppLayout() {
  // Below the md breakpoint the sidebar is a drawer opened from the top bar.
  const [navOpen, setNavOpen] = useState(false);
  return (
    <div className="flex h-full">
      <Sidebar open={navOpen} onClose={() => setNavOpen(false)} />
      <div className="flex min-w-0 flex-1 flex-col">
        <Topbar navOpen={navOpen} onToggleNav={() => setNavOpen((o) => !o)} />
        <main className="flex-1 overflow-y-auto px-4 py-6 md:px-8">
          <div className="mx-auto max-w-7xl">
            <Suspense
              fallback={
                <p role="status" className="py-10 text-center text-sm text-muted">
                  Loading…
                </p>
              }
            >
              <Outlet />
            </Suspense>
          </div>
        </main>
      </div>
    </div>
  );
}
