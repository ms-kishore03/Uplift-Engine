export default function EvaluationGallery() {
  return (
    <section className="card">
      <h2>Model Evaluation (Phase 5)</h2>
      <p className="muted">
        Qini curves and a bootstrap stability check for all four uplift learners on the
        held-out test set — see <code>notebooks/04_uplift_evaluation_qini.ipynb</code> for the
        full reasoning behind the winning-model selection.
      </p>
      <div className="image-grid two-col">
        <figure>
          <img src="/images/qini_curves.png" alt="Qini curves" />
          <figcaption>Qini curves vs. random targeting</figcaption>
        </figure>
        <figure>
          <img src="/images/qini_bootstrap_stability.png" alt="Qini bootstrap stability" />
          <figcaption>Qini coefficient stability (300 bootstrap resamples)</figcaption>
        </figure>
      </div>
    </section>
  );
}
