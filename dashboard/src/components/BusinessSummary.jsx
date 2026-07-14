import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const COLORS = {
  baseline_model: "#f4a261",
  random: "#adb5bd",
  uplift_model: "#2a6f97",
  send_to_everyone: "#6c757d",
};

export default function BusinessSummary() {
  const [data, setData] = useState(null);

  useEffect(() => {
    fetch("/business_summary.json")
      .then((r) => r.json())
      .then(setData)
      .catch(() => setData(null));
  }, []);

  if (!data) return null;

  const chartData = data.strategies.map((s) => ({
    name: s.label,
    strategy: s.strategy,
    profit_uplift_pct: s.profit_uplift_pct_vs_blanket_send,
  }));

  const best = [...data.strategies].sort(
    (a, b) => b.profit_uplift_vs_blanket_send - a.profit_uplift_vs_blanket_send
  )[0];

  return (
    <section className="card">
      <h2>Business Results (Phase 7)</h2>
      <p className="muted">
        Held-out test set: {data.held_out_customers.toLocaleString()} customers not used to
        train any model. Assumptions: ${data.email_send_cost.toFixed(2)}/email,{" "}
        {(data.conversion_margin_rate * 100).toFixed(0)}% margin on spend.
      </p>

      <div className="headline-banner">
        <strong>{best.label}</strong> targeting the top{" "}
        {(best.optimal_fraction_targeted * 100).toFixed(0)}% of customers yields{" "}
        <strong>${best.profit_uplift_vs_blanket_send.toFixed(2)}</strong> (
        {best.profit_uplift_pct_vs_blanket_send.toFixed(1)}%) more simulated profit than
        sending to everyone.
      </div>

      <ResponsiveContainer width="100%" height={220}>
        <BarChart data={chartData} margin={{ top: 10, right: 10, left: 0, bottom: 10 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
          <XAxis dataKey="name" tick={{ fill: "var(--text-muted)", fontSize: 12 }} />
          <YAxis
            tick={{ fill: "var(--text-muted)", fontSize: 12 }}
            label={{
              value: "% profit uplift vs. blanket send",
              angle: -90,
              position: "insideLeft",
              fill: "var(--text-muted)",
              fontSize: 12,
            }}
          />
          <Tooltip
            formatter={(v) => `${v.toFixed(1)}%`}
            contentStyle={{ background: "var(--bg-card)", border: "1px solid var(--border)" }}
          />
          <Bar dataKey="profit_uplift_pct" radius={[4, 4, 0, 0]}>
            {chartData.map((entry) => (
              <Cell key={entry.strategy} fill={COLORS[entry.strategy] || "#888"} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>

      <p className="muted small">{data.note}</p>

      <div className="image-grid">
        <figure>
          <img src="/images/profit_curve.png" alt="Profit curve" />
          <figcaption>Profit curve — all four strategies, held-out set</figcaption>
        </figure>
      </div>
    </section>
  );
}
