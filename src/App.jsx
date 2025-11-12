import { useState, useCallback } from 'react';
import ImageUploader from './components/ImageUploader';
import ProcessingStatus from './components/ProcessingStatus';
import ResultsDisplay from './components/ResultsDisplay';
import { loadImage } from './utils/imagePreprocessing';
import { classifyCar } from './services/carClassification';
import { segmentCar } from './services/carSegmentation';
import { detectPredominantColor } from './services/colorDetection';
import { recognizeLicensePlate } from './services/licensePlateOCR';
import './App.css';

function App() {
  const [imageFile, setImageFile] = useState(null);
  const [imageUrl, setImageUrl] = useState(null);
  const [processing, setProcessing] = useState(false);
  const [processingStatus, setProcessingStatus] = useState(null);
  const [results, setResults] = useState(null);
  const [error, setError] = useState(null);

  const handleImageSelected = useCallback(async (file) => {
    setError(null);
    setResults(null);
    setImageFile(file);
    
    // Create object URL for preview
    const url = URL.createObjectURL(file);
    setImageUrl(url);

    // Start processing
    setProcessing(true);
    setProcessingStatus('classifying');

    try {
      // Load image
      const image = await loadImage(file);

      // Step 1: Classify car
      setProcessingStatus('classifying');
      const classification = await classifyCar(image);
      console.log('Classification:', classification);

      // Step 2: Segment car
      setProcessingStatus('segmenting');
      const segmentation = await segmentCar(image);
      console.log('Segmentation completed');

      // Step 3: Detect color from segmented car (using original image and segmentation map)
      setProcessingStatus('detectingColor');
      const color = detectPredominantColor(
        image,
        segmentation.segmentationMap,
        segmentation.width,
        segmentation.height,
        segmentation.segWidth,
        segmentation.segHeight,
        segmentation.carClassIndex,
        segmentation.useEntireImage
      );
      console.log('Color detected:', color);

      // Step 4: Recognize license plate (using segmentation to find plate region)
      setProcessingStatus('recognizingPlate');
      const licensePlate = await recognizeLicensePlate(image, segmentation);
      console.log('License plate:', licensePlate);

      // Set results
      setResults({
        classification,
        color,
        licensePlate
      });
    } catch (err) {
      console.error('Processing error:', err);
      setError(err.message || 'An error occurred while processing the image');
    } finally {
      setProcessing(false);
      setProcessingStatus(null);
    }
  }, []);

  const handleReset = useCallback(() => {
    if (imageUrl) {
      URL.revokeObjectURL(imageUrl);
    }
    setImageFile(null);
    setImageUrl(null);
    setResults(null);
    setError(null);
    setProcessing(false);
    setProcessingStatus(null);
  }, [imageUrl]);

  return (
    <div className="app">
      <header className="app-header">
        <h1>🚗 Car Recognition PWA</h1>
        <p>Upload a car image to detect brand, color, and license plate</p>
      </header>

      <main className="app-main">
        {!imageFile && (
          <ImageUploader
            onImageSelected={handleImageSelected}
            disabled={processing}
          />
        )}

        {processing && (
          <ProcessingStatus status={processingStatus} />
        )}

        {error && (
          <div className="error-message">
            <h3>Error</h3>
            <p>{error}</p>
            <button onClick={handleReset}>Try Again</button>
          </div>
        )}

        {results && imageUrl && (
          <>
            <ResultsDisplay image={imageUrl} results={results} />
            <div className="actions">
              <button onClick={handleReset} className="reset-button">
                Upload New Image
              </button>
            </div>
          </>
        )}
      </main>

      <footer className="app-footer">
        <p>All processing runs locally in your browser. No data is sent to external servers.</p>
      </footer>
    </div>
  );
}

export default App;
