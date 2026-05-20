export default function SkeletonScript() {
  return (
    <div className="skeleton-script">
      <div className="editor-toolbar skeleton-toolbar">
        <div className="toolbar-left">
          <div className="skeleton-button short" />
          <div className="skeleton-button short" style={{ marginLeft: '8px' }} />
        </div>
        <div className="skeleton-item short" style={{ width: '120px' }} />
      </div>

      <div className="editor-wrap skeleton-editor">
        <div className="skeleton-editor-lines">
          {[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12].map((idx) => (
            <div key={idx} className="skeleton-editor-line">
              <div
                className="skeleton-line"
                style={{
                  width: `${60 + (idx % 3) * 20}%`,
                  marginTop: (idx - 1) % 2 === 0 ? '2px' : '4px',
                  marginBottom: (idx - 1) % 2 === 0 ? '8px' : '2px',
                  opacity: 1 - (idx % 4) * 0.1
              }}
              />
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
