import { lazy } from "react";
import { Link, Route, Routes } from "react-router-dom";
import AppLayout from "./components/layout/AppLayout";
import { EmptyState } from "./components/ui/primitives";

// Route-level code splitting: each page (and Recharts, used by a few) loads on first visit.
const Analytics = lazy(() => import("./pages/Analytics"));
const ChunkExplorer = lazy(() => import("./pages/ChunkExplorer"));
const DocumentDetail = lazy(() => import("./pages/DocumentDetail"));
const Documents = lazy(() => import("./pages/Documents"));
const Evaluation = lazy(() => import("./pages/Evaluation"));
const Experiments = lazy(() => import("./pages/Experiments"));
const Overview = lazy(() => import("./pages/Overview"));
const Playground = lazy(() => import("./pages/Playground"));
const Settings = lazy(() => import("./pages/Settings"));

export default function App() {
  return (
    <Routes>
      <Route element={<AppLayout />}>
        <Route index element={<Overview />} />
        <Route path="documents" element={<Documents />} />
        <Route path="documents/:id" element={<DocumentDetail />} />
        <Route path="playground" element={<Playground />} />
        <Route path="chunks" element={<ChunkExplorer />} />
        <Route path="evaluation" element={<Evaluation />} />
        <Route path="experiments" element={<Experiments />} />
        <Route path="analytics" element={<Analytics />} />
        <Route path="settings" element={<Settings />} />
        <Route
          path="*"
          element={
            <EmptyState title="Page not found">
              <Link className="text-accent" to="/">
                Go to the Overview
              </Link>
            </EmptyState>
          }
        />
      </Route>
    </Routes>
  );
}
