
function Result({ result, image, onReset }) {
  const freshnessInfo = {
    Fresh: {
      description: "In excellent condition and at its best for use.",
      className: "fresh",
    },
    "Semi-Fresh": {
      description: "It has started losing freshness. It is better to use it soon.",
      className: "semi-fresh",
    },
    Rotten: {
      description: "Shows visible signs of spoilage. Eating it is not recommended.",
      className: "rotten",
    },
  };

  const status = freshnessInfo[result.freshness] || {
    description: "Freshness assessment based on the uploaded image.",
    className: "",
  };

  return (
    <div className="result-panel">
      <div className="result-heading">
        <span className="eyebrow">AI ANALYSIS COMPLETE</span>
        <h2>Your freshness report</h2>
      </div>

      <div className="result-content">
        <img
          src={image}
          alt="Analyzed fruit"
          className="result-image"
        />

        <div className="result-details">
          <div className={`result-status ${status.className}`}>
            <span className={`status-dot ${status.className}`}></span>
            {result.freshness}
          </div>

          <h3>{result.fruit}</h3>
          <p className="result-subtitle">Detected fruit</p>

          <div className="freshness-description">
            {status.description}
          </div>

          <div className="confidence-item">
            <div className="confidence-label">
              <span>Fruit confidence</span>
              <strong>{result.fruitConfidence.toFixed(2)}%</strong>
            </div>
            <div className="progress-track">
              <div
                className="progress-fill"
                style={{ width: `${result.fruitConfidence}%` }}
              ></div>
            </div>
          </div>

          <div className="confidence-item">
            <div className="confidence-label">
              <span>Freshness confidence</span>
              <strong>{result.freshnessConfidence.toFixed(2)}%</strong>
            </div>
            <div className="progress-track">
              <div
                className="progress-fill"
                style={{ width: `${result.freshnessConfidence}%` }}
              ></div>
            </div>
          </div>
        </div>
      </div>

      <div className="safety-notice">
        <strong>Important note</strong>
        <p>
          This assessment is based on visual image analysis only
          and does not guarantee food safety.
        </p>
      </div>

      <button className="secondary-button result-reset" onClick={onReset}>
        Analyze another image ↗
      </button>
    </div>
  );
}

export default Result;
