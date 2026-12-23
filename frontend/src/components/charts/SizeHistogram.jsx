import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

function HistTooltip({ active, payload }) {
  if (!active || !payload?.length) return null;
  const d = payload[0].payload;
  return (
    <div className="rounded-md border border-border bg-surface px-2.5 py-1.5 text-xs shadow-sm">
      <p className="text-muted">
        {d.start}–{d.end} chars
      </p>
      <p className="font-medium text-fg">
        {d.count} chunk{d.count === 1 ? "" : "s"}
      </p>
    </div>
  );
}

/**
 * Single-series chunk-size distribution. The column header names the strategy
 * (no legend needed); y-domain can be shared across columns for comparison.
 */
export default function SizeHistogram({ data, color, yMax, label }) {
  return (
    <figure aria-label={label}>
      <ResponsiveContainer width="100%" height={110}>
        <BarChart data={data} margin={{ top: 4, right: 4, bottom: 0, left: -24 }} barCategoryGap={2}>
          <CartesianGrid vertical={false} stroke="var(--color-border)" strokeOpacity={0.6} />
          <XAxis
            dataKey="start"
            tick={{ fontSize: 10, fill: "var(--color-muted)" }}
            tickLine={false}
            axisLine={{ stroke: "var(--color-border)" }}
            interval="preserveStartEnd"
          />
          <YAxis
            allowDecimals={false}
            domain={[0, yMax ?? "auto"]}
            tick={{ fontSize: 10, fill: "var(--color-muted)" }}
            tickLine={false}
            axisLine={false}
            width={48}
          />
          <Tooltip content={<HistTooltip />} cursor={{ fill: "var(--color-surface-2)" }} />
          <Bar dataKey="count" fill={color} radius={[4, 4, 0, 0]} isAnimationActive={false} />
        </BarChart>
      </ResponsiveContainer>
      <figcaption className="mt-1 text-center text-[11px] text-muted">chunk size (chars) · count</figcaption>
    </figure>
  );
}
