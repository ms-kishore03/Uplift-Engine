import { useState } from "react";
import { scoreCustomer } from "../api";

const DEFAULTS = {
  recency: 2,
  history: 150,
  mens: true,
  womens: false,
  zip_code: "Urban",
  newbie: false,
  channel: "Web",
};

export default function TargetingExplorer() {
  const [form, setForm] = useState(DEFAULTS);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(false);

  function update(field, value) {
    setForm((f) => ({ ...f, [field]: value }));
  }

  async function handleSubmit(e) {
    e.preventDefault();
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const payload = {
        ...form,
        recency: Number(form.recency),
        history: Number(form.history),
      };
      const res = await scoreCustomer(payload);
      setResult(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="card">
      <h2>Targeting Explorer</h2>
      <p className="muted">
        Enter a customer's attributes and get a live call to the production model
        (<code>POST /score</code>) — the predicted uplift (CATE), a target /
        do-not-target recommendation, and, when the model supports it, a confidence
        interval.
      </p>

      <form onSubmit={handleSubmit} className="explorer-form">
        <label>
          Recency (months since last purchase)
          <input
            type="number"
            min="0"
            value={form.recency}
            onChange={(e) => update("recency", e.target.value)}
          />
        </label>

        <label>
          Historical spend ($)
          <input
            type="number"
            min="0"
            step="0.01"
            value={form.history}
            onChange={(e) => update("history", e.target.value)}
          />
        </label>

        <label>
          Zip code type
          <select value={form.zip_code} onChange={(e) => update("zip_code", e.target.value)}>
            <option value="Urban">Urban</option>
            <option value="Surburban">Suburban</option>
            <option value="Rural">Rural</option>
          </select>
        </label>

        <label>
          Channel
          <select value={form.channel} onChange={(e) => update("channel", e.target.value)}>
            <option value="Web">Web</option>
            <option value="Phone">Phone</option>
            <option value="Multichannel">Multichannel</option>
          </select>
        </label>

        <div className="checkbox-row">
          <label className="checkbox">
            <input
              type="checkbox"
              checked={form.mens}
              onChange={(e) => update("mens", e.target.checked)}
            />
            Purchased mens historically
          </label>
          <label className="checkbox">
            <input
              type="checkbox"
              checked={form.womens}
              onChange={(e) => update("womens", e.target.checked)}
            />
            Purchased womens historically
          </label>
          <label className="checkbox">
            <input
              type="checkbox"
              checked={form.newbie}
              onChange={(e) => update("newbie", e.target.checked)}
            />
            New customer (newbie)
          </label>
        </div>

        <button type="submit" disabled={loading}>
          {loading ? "Scoring..." : "Score customer"}
        </button>
      </form>

      {error && (
        <div className="result-box error">
          <strong>Error:</strong> {error}
          <div className="muted" style={{ marginTop: 6 }}>
            Is the API running? Try <code>python -m src.train</code> then
            {" "}<code>uvicorn src.serving.api:app</code>.
          </div>
        </div>
      )}

      {result && (
        <div className={`result-box ${result.recommendation === "target" ? "target" : "no-target"}`}>
          <div className="result-headline">
            {result.recommendation === "target" ? "TARGET" : "DO NOT TARGET"}
          </div>
          <div className="result-grid">
            <div>
              <span className="muted">Predicted CATE</span>
              <div className="result-value">{(result.cate * 100).toFixed(3)}pp</div>
            </div>
            <div>
              <span className="muted">Breakeven CATE</span>
              <div className="result-value">{(result.breakeven_cate * 100).toFixed(3)}pp</div>
            </div>
            {result.ci_lower !== null && (
              <div>
                <span className="muted">95% CI</span>
                <div className="result-value">
                  [{(result.ci_lower * 100).toFixed(3)}, {(result.ci_upper * 100).toFixed(3)}]pp
                </div>
              </div>
            )}
            <div>
              <span className="muted">Model</span>
              <div className="result-value">
                {result.model_name} v{result.model_version}
              </div>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
