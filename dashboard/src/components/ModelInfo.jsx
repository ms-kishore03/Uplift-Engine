import { useEffect, useState } from "react";
import { getHealth } from "../api";

export default function ModelInfo() {
  const [health, setHealth] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    getHealth().then(setHealth).catch((err) => setError(err.message));
  }, []);

  return (
    <div className="model-info">
      {error && (
        <span className="pill pill-down">API unreachable</span>
      )}
      {health && (
        <>
          <span className="pill pill-up">API live</span>
          <span className="pill">
            {health.model_name} v{health.model_version}
          </span>
          <span className="pill">{health.model_learner}</span>
        </>
      )}
      {!health && !error && <span className="pill">Checking API...</span>}
    </div>
  );
}
