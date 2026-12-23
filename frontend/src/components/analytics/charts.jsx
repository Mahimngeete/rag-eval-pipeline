import {
  Bar,
  BarChart,
  CartesianGrid,
  ErrorBar,
  LabelList,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { SERIES, fmt, fmtCI } from "../../lib/metrics";

const tick = { fontSize: 11, fill: "var(--color-muted)" };

function Tip({ active, payload, valueNote }) {
  if (!active || !payload?.length) return null;
  const d = payload[0].payload;
  return (
    <div className="max-w-xs rounded-md border border-border bg-surface px-2.5 py-1.5 text-xs shadow-sm">
      <p className="font-medium text-fg">{d.label}</p>
      {payload.map((p) => {
        const s = d.stats?.[p.dataKey] ?? d;
        return (
          <p key={p.dataKey} className="mt-0.5 text-muted">
            {payload.length > 1 && (
              <span className="mr-1 inline-block h-2 w-2 rounded-sm align-middle" style={{ background: p.color }} />
            )}
            {payload.length > 1 && `${p.name}: `}
            <span className="font-mono text-fg">{fmt(p.value)}</span>
            {s.ci95 && ` · CI ${fmtCI(s.ci95)}`} · n={s.n}
          </p>
        );
      })}
      {d.help && <p className="mt-1 text-muted">{d.help}</p>}
      {valueNote && <p className="mt-1 text-muted">{valueNote}</p>}
    </div>
  );
}

/**
 * One run: horizontal bars of metric means (0–1) with bootstrap 95% CI whiskers and
 * direct value labels. Single series → no legend; the card title names it.
 * rows: [{ label, mean, ci95, n, help }]
 */
export function MetricBars({ rows, ariaLabel }) {
  const data = rows.map((r) => ({
    ...r,
    err: r.ci95 ? [Math.max(0, r.mean - r.ci95[0]), Math.max(0, r.ci95[1] - r.mean)] : [0, 0],
  }));
  return (
    <figure aria-label={ariaLabel}>
      <ResponsiveContainer width="100%" height={Math.max(80, rows.length * 30 + 30)}>
        <BarChart data={data} layout="vertical" margin={{ top: 4, right: 56, bottom: 4, left: 8 }}>
          <CartesianGrid horizontal={false} stroke="var(--color-border)" strokeOpacity={0.6} />
          <XAxis type="number" domain={[0, 1]} tick={tick} tickLine={false} axisLine={false} />
          <YAxis type="category" dataKey="label" tick={tick} tickLine={false} axisLine={false} width={130} />
          <Tooltip content={<Tip />} cursor={{ fill: "var(--color-surface-2)" }} />
          <Bar dataKey="mean" fill={SERIES[0]} barSize={14} radius={[0, 4, 4, 0]} isAnimationActive={false}>
            <ErrorBar dataKey="err" direction="x" width={4} strokeWidth={1} stroke="var(--color-fg)" />
            <LabelList dataKey="mean" position="right" offset={10} formatter={(v) => fmt(v)} style={{ fontSize: 11, fill: "var(--color-fg)" }} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
      <figcaption className="text-[11px] text-muted">Mean over scorable questions; whiskers = bootstrap 95% CI.</figcaption>
    </figure>
  );
}

/**
 * Several runs: grouped bars per metric, one fixed colour per run (by selection order, so
 * a run keeps its colour while you change the metric set). Legend always present; value
 * labels only while they stay legible (≤ 4 runs). The table below the chart is the full view.
 * rows: [{ label, help, [runId]: mean, stats: { [runId]: {n, ci95} } }]
 */
/** ``colors`` (optional) maps a series id to its colour so colour follows the entity, not
 *  its position; by default series take the palette in order. */
export function GroupedBars({ rows, runs, labels, ariaLabel, colors, valueNote = "Same questions in every run (paired)." }) {
  const showLabels = runs.length <= 4;
  return (
    <figure aria-label={ariaLabel}>
      <ResponsiveContainer width="100%" height={260}>
        <BarChart data={rows} margin={{ top: 18, right: 8, bottom: 4, left: -16 }} barGap={2} barCategoryGap="22%">
          <CartesianGrid vertical={false} stroke="var(--color-border)" strokeOpacity={0.6} />
          <XAxis dataKey="label" tick={tick} tickLine={false} axisLine={{ stroke: "var(--color-border)" }} interval={0} />
          <YAxis domain={[0, 1]} tick={tick} tickLine={false} axisLine={false} />
          <Tooltip content={<Tip valueNote={valueNote} />} cursor={{ fill: "var(--color-surface-2)" }} />
          <Legend
            wrapperStyle={{ fontSize: 11 }}
            iconType="square"
            iconSize={8}
            itemSorter={(item) => runs.indexOf(item.dataKey)}
            // Text stays in the text colour; the square carries the series identity.
            formatter={(value) => <span style={{ color: "var(--color-fg)" }}>{value}</span>}
          />
          {runs.map((id, i) => (
            <Bar key={id} dataKey={id} name={labels[id]} fill={colors?.[id] ?? SERIES[i]} radius={[4, 4, 0, 0]} maxBarSize={28} isAnimationActive={false}>
              {showLabels && (
                <LabelList dataKey={id} position="top" formatter={(v) => fmt(v, 2)} style={{ fontSize: 10, fill: "var(--color-fg)" }} />
              )}
            </Bar>
          ))}
        </BarChart>
      </ResponsiveContainer>
    </figure>
  );
}

/** Failure-tag counts: single-series horizontal bars, labelled; clicking a bar filters. */
export function CountBars({ rows, onSelect, selected, ariaLabel }) {
  return (
    <figure aria-label={ariaLabel}>
      <ResponsiveContainer width="100%" height={Math.max(60, rows.length * 28 + 20)}>
        <BarChart data={rows} layout="vertical" margin={{ top: 4, right: 36, bottom: 4, left: 8 }}>
          <XAxis type="number" hide allowDecimals={false} />
          <YAxis type="category" dataKey="label" tick={tick} tickLine={false} axisLine={false} width={190} />
          <Tooltip
            cursor={{ fill: "var(--color-surface-2)" }}
            content={({ active, payload }) =>
              active && payload?.length ? (
                <div className="max-w-xs rounded-md border border-border bg-surface px-2.5 py-1.5 text-xs shadow-sm">
                  <p className="font-medium">{payload[0].payload.label}</p>
                  <p className="text-muted">{payload[0].payload.help}</p>
                  <p className="mt-0.5 font-mono">{payload[0].value} question(s) · click to list</p>
                </div>
              ) : null
            }
          />
          <Bar
            dataKey="count"
            barSize={14}
            radius={[0, 4, 4, 0]}
            isAnimationActive={false}
            onClick={(d) => onSelect?.(d.tag)}
            className="cursor-pointer"
            fill={SERIES[0]}
            shape={(props) => (
              <rect
                x={props.x}
                y={props.y}
                width={props.width}
                height={props.height}
                rx={3}
                fill={SERIES[0]}
                fillOpacity={selected && selected !== props.payload.tag ? 0.35 : 1}
              />
            )}
          >
            <LabelList dataKey="count" position="right" offset={8} style={{ fontSize: 11, fill: "var(--color-fg)" }} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </figure>
  );
}
