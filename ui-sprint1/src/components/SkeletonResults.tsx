export default function SkeletonResults() {
  return (
    <div className="skeleton-results">
      <div className="results-meta skeleton-meta">
        <div className="skeleton-badge" />
        <div className="skeleton-item" />
      </div>

      <div className="results-grid">
        <div className="steps">
          <h3>Détails des étapes</h3>
          <div className="skeleton-steps">
            {[1, 2, 3, 4].map((idx) => (
              <div key={idx} className="skeleton-step">
                <div className="skeleton-step-left">
                  <div className="skeleton-line short" />
                  <div className="skeleton-line tiny" />
                </div>
                <div className="skeleton-step-right" />
              </div>
            ))}
          </div>
        </div>

        <div className="screenshot skeleton-screenshot">
          <h3>Capture finale</h3>
          <div className="skeleton-image" />
        </div>
      </div>
    </div>
  )
}
