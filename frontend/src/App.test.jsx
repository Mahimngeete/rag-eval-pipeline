import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeAll, describe, expect, it, vi } from "vitest";
import App from "./App";
import { NAV_ITEMS } from "./components/layout/navItems";
import { ThemeProvider } from "./context/ThemeProvider";

vi.mock("./api/client", () => ({
  api: {
    health: vi.fn().mockRejectedValue({ code: "network_error", message: "offline" }),
    overview: vi.fn().mockRejectedValue({ code: "network_error", message: "offline" }),
    providers: vi.fn().mockRejectedValue({ code: "network_error", message: "offline" }),
  },
}));

function renderAt(path) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={qc}>
      <ThemeProvider>
        <MemoryRouter initialEntries={[path]}>
          <App />
        </MemoryRouter>
      </ThemeProvider>
    </QueryClientProvider>,
  );
}

// Pages are lazy-loaded, and the first import of the charts library can take longer than one
// test may on a busy machine. Loading it here keeps the assertions about rendering only.
beforeAll(() => import("./pages/Overview"), 60_000);

describe("App shell", () => {
  it("renders all eight navigation entries", () => {
    renderAt("/");
    const nav = screen.getByRole("navigation", { name: "Main" });
    for (const item of NAV_ITEMS) {
      expect(nav).toHaveTextContent(item.label);
    }
  });

  it("shows backend-unreachable status instead of pretending to be healthy", async () => {
    renderAt("/");
    expect(await screen.findByText("Backend unreachable")).toBeInTheDocument();
  });

  it("opens and closes the navigation drawer from the menu button", () => {
    renderAt("/");
    const menu = screen.getByRole("button", { name: "Menu" });
    expect(menu).toHaveAttribute("aria-expanded", "false");
    fireEvent.click(menu);
    expect(menu).toHaveAttribute("aria-expanded", "true");
    fireEvent.click(screen.getByRole("link", { name: /Settings/ }));
    expect(menu).toHaveAttribute("aria-expanded", "false");
  });

  it("shows a not-found page with a way back for unknown routes", () => {
    renderAt("/no-such-page");
    expect(screen.getByText("Page not found")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Go to the Overview" })).toHaveAttribute("href", "/");
  });

  it("reports an unreachable backend on the Overview instead of showing numbers", async () => {
    renderAt("/");
    expect(await screen.findByText("offline")).toBeInTheDocument();
  });
});
