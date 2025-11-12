import { useState, useEffect } from 'react';
import './ResultsDisplay.css';

export default function ResultsDisplay({ image, results }) {
  const [imageDimensions, setImageDimensions] = useState({ width: 0, height: 0 });

  useEffect(() => {
    if (image) {
      const img = new Image();
      img.onload = () => {
        setImageDimensions({ width: img.naturalWidth, height: img.naturalHeight });
      };
      img.src = image;
    }
  }, [image]);

  if (!results) return null;

  const { classification, color, licensePlate } = results;

  return (
    <div className="results-display">
      <h2>Detection Results</h2>
      
      {image && (
        <div className="image-preview">
          <img src={image} alt="Uploaded car" />
          {licensePlate?.boundingBox && imageDimensions.width > 0 && (
            <div
              className="plate-bounding-box"
              style={{
                left: `${(licensePlate.boundingBox.x / imageDimensions.width) * 100}%`,
                top: `${(licensePlate.boundingBox.y / imageDimensions.height) * 100}%`,
                width: `${(licensePlate.boundingBox.width / imageDimensions.width) * 100}%`,
                height: `${(licensePlate.boundingBox.height / imageDimensions.height) * 100}%`
              }}
            >
              <span className="plate-label">License Plate</span>
            </div>
          )}
        </div>
      )}

      <div className="results-grid">
        {/* Car Classification */}
        <div className="result-card">
          <h3>Car Classification</h3>
          {classification && classification.length > 0 ? (
            <div className="classification-list">
              {classification.map((pred, index) => (
                <div key={index} className="classification-item">
                  <span className="class-name">{pred.className}</span>
                  <div className="confidence-bar">
                    <div
                      className="confidence-fill"
                      style={{ width: `${pred.probability * 100}%` }}
                    />
                  </div>
                  <span className="confidence-value">
                    {(pred.probability * 100).toFixed(1)}%
                  </span>
                </div>
              ))}
            </div>
          ) : (
            <p className="no-data">No classification available</p>
          )}
        </div>

        {/* Color Detection */}
        <div className="result-card">
          <h3>Predominant Color</h3>
          {color ? (
            <div className="color-result">
              <div
                className="color-swatch"
                style={{ backgroundColor: color.hex }}
              />
              <div className="color-info">
                <div className="color-name">{color.name}</div>
                <div className="color-hex">{color.hex}</div>
                <div className="color-rgb">
                  RGB: {color.rgb.r}, {color.rgb.g}, {color.rgb.b}
                </div>
              </div>
            </div>
          ) : (
            <p className="no-data">No color detected</p>
          )}
        </div>

        {/* License Plate */}
        <div className="result-card">
          <h3>License Plate</h3>
          {licensePlate ? (
            <div className="license-plate-result">
              <div className="plate-text">{licensePlate.text}</div>
              {licensePlate.confidence > 0 && (
                <div className="plate-confidence">
                  Confidence: {(licensePlate.confidence).toFixed(1)}%
                </div>
              )}
            </div>
          ) : (
            <p className="no-data">No license plate detected</p>
          )}
        </div>
      </div>
    </div>
  );
}

