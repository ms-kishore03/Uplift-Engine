import BusinessSummary from "./components/BusinessSummary";
import EvaluationGallery from "./components/EvaluationGallery";
import ModelInfo from "./components/ModelInfo";
import TargetingExplorer from "./components/TargetingExplorer";
import "./App.css";

export default function App() {
  return (
    <div className="app">
      <header className="app-header">
        <div>
          <h1>Uplift Engine</h1>
          <p className="muted">
            Causal targeting for email marketing — who should receive the email to
            maximize incremental profit, not raw conversion.
          </p>
        </div>
        <ModelInfo />
      </header>

      <main>
        <TargetingExplorer />
        <BusinessSummary />
        <EvaluationGallery />
      </main>

      <footer className="app-footer">
        Built on the Hillstrom MineThatData E-Mail Analytics RCT (~64K customers). See{" "}
        <code>docs/problem_brief.md</code> for the full case study.
      </footer>
    </div>
  );
}
