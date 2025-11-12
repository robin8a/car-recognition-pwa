import './ProcessingStatus.css';

export default function ProcessingStatus({ status }) {
  const steps = [
    { key: 'classifying', label: 'Classifying car brand...' },
    { key: 'segmenting', label: 'Segmenting car from background...' },
    { key: 'detectingColor', label: 'Detecting predominant color...' },
    { key: 'recognizingPlate', label: 'Recognizing license plate...' }
  ];

  return (
    <div className="processing-status">
      <h3>Processing Image</h3>
      <div className="steps">
        {steps.map((step, index) => {
          const isActive = status === step.key;
          const isCompleted = steps.findIndex(s => s.key === status) > index;
          
          return (
            <div
              key={step.key}
              className={`step ${isActive ? 'active' : ''} ${isCompleted ? 'completed' : ''}`}
            >
              <div className="step-indicator">
                {isCompleted ? (
                  <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <polyline points="20 6 9 17 4 12" />
                  </svg>
                ) : isActive ? (
                  <div className="spinner"></div>
                ) : (
                  <div className="circle"></div>
                )}
              </div>
              <span className="step-label">{step.label}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

