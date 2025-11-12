/**
 * License plate OCR service using Tesseract.js
 * Uses YOLO-style detection to find license plate regions
 */
import Tesseract from 'tesseract.js';
import { enhanceContrast, toGrayscale, cropImage, applyThreshold, upscaleIfNeeded } from '../utils/imagePreprocessing';
import { detectLicensePlateOpenCV } from './licensePlateDetectionOpenCV';

/**
 * Perform OCR on a single candidate region with multiple preprocessing methods
 * @param {HTMLImageElement|HTMLCanvasElement} image - Original image
 * @param {Object} boundingBox - Bounding box to try
 * @param {number} candidateIndex - Index of candidate for logging
 * @returns {Promise<{text: string, confidence: number, boundingBox: Object}>} OCR result
 */
async function tryOCROnRegion(image, boundingBox, candidateIndex) {
  if (boundingBox.width < 30 || boundingBox.height < 15) {
    return { text: '', confidence: 0, boundingBox };
  }
  
  try {
    // Crop license plate region
    let croppedCanvas = cropImage(
      image,
      boundingBox.x,
      boundingBox.y,
      boundingBox.width,
      boundingBox.height
    );
    
    // Upscale if too small (license plates need to be large enough for OCR)
    croppedCanvas = upscaleIfNeeded(croppedCanvas, 400, 100);
    
    // Try multiple preprocessing methods and pick the best
    const methods = [
      // Method 1: Threshold (best for high contrast plates)
      () => {
        const gray = toGrayscale(croppedCanvas);
        return applyThreshold(gray);
      },
      // Method 2: Enhanced contrast + grayscale
      () => {
        const enhanced = enhanceContrast(croppedCanvas);
        return toGrayscale(enhanced);
      },
      // Method 3: Just grayscale
      () => toGrayscale(croppedCanvas)
    ];
    
    let bestResult = { text: '', confidence: 0 };
    
    for (let methodIdx = 0; methodIdx < methods.length; methodIdx++) {
      try {
        const processedCanvas = methods[methodIdx]();
        
        const { data: { text, confidence } } = await Tesseract.recognize(
          processedCanvas,
          'eng',
          {
            logger: m => {
              if (m.status === 'recognizing text' && candidateIndex === 0 && methodIdx === 0) {
                console.log(`OCR progress: ${Math.round(m.progress * 100)}%`);
              }
            }
          }
        );
        
        // Clean up text
        const cleanedText = text
          .replace(/\s+/g, '')
          .replace(/[^A-Z0-9]/gi, '')
          .toUpperCase()
          .trim();
        
        // Prefer longer text with reasonable confidence
        if (cleanedText.length > 0) {
          const score = confidence * cleanedText.length;
          const bestScore = bestResult.confidence * bestResult.text.length;
          
          if (score > bestScore || (bestResult.text.length === 0 && cleanedText.length > 0)) {
            bestResult = { text: cleanedText, confidence };
          }
        }
        
        // If we got a good result, stop trying other methods
        if (cleanedText.length >= 4 && confidence > 50) {
          break;
        }
      } catch (err) {
        console.warn(`OCR method ${methodIdx + 1} failed for candidate ${candidateIndex}:`, err);
      }
    }
    
    return {
      text: bestResult.text,
      confidence: bestResult.confidence || 0,
      boundingBox
    };
  } catch (error) {
    console.warn(`OCR failed for candidate ${candidateIndex}:`, error);
    return { text: '', confidence: 0, boundingBox };
  }
}

/**
 * Perform OCR on license plate image using YOLO-style detection
 * @param {HTMLImageElement|HTMLCanvasElement} image - Car image
 * @param {Object} segmentationResult - Result from segmentCar (optional, for fallback)
 * @returns {Promise<{text: string, confidence: number, boundingBox: {x: number, y: number, width: number, height: number}}>} OCR result
 */
export async function recognizeLicensePlate(image, segmentationResult) {
  try {
    const imgWidth = image.width || image.naturalWidth;
    const imgHeight = image.height || image.naturalHeight;
    
    console.log('License plate OCR: Using OpenCV-style detection...');
    
    // Use OpenCV-style detection (based on the article approach)
    const opencvDetections = await detectLicensePlateOpenCV(image, segmentationResult);
    
    let candidates = [];
    
    if (opencvDetections.length > 0) {
      console.log(`License plate OCR: OpenCV found ${opencvDetections.length} candidates`);
      candidates = opencvDetections.map(det => ({
        x: det.x,
        y: det.y,
        width: det.width,
        height: det.height,
        score: det.score
      }));
    } else {
      // Fallback: use segmentation-based approach
      console.log('License plate OCR: OpenCV found no candidates, using fallback regions');
      
      const searchRegion = {
        x: Math.floor(imgWidth * 0.1),
        y: Math.floor(imgHeight * 0.65),
        width: Math.floor(imgWidth * 0.8),
        height: Math.floor(imgHeight * 0.35)
      };
      
      // Generate fallback candidates
      candidates = [
        {
          x: Math.floor(searchRegion.x + searchRegion.width * 0.2),
          y: Math.floor(searchRegion.y + searchRegion.height * 0.3),
          width: Math.floor(searchRegion.width * 0.6),
          height: Math.floor(searchRegion.height * 0.4),
          score: 0
        },
        {
          x: Math.floor(searchRegion.x + searchRegion.width * 0.15),
          y: Math.floor(searchRegion.y + searchRegion.height * 0.4),
          width: Math.floor(searchRegion.width * 0.7),
          height: Math.floor(searchRegion.height * 0.35),
          score: 0
        }
      ];
    }
    
    // Filter out invalid candidates
    candidates = candidates.filter(c => 
      c.width >= 30 && c.height >= 15 && 
      c.x >= 0 && c.y >= 0 && 
      c.x + c.width <= imgWidth && 
      c.y + c.height <= imgHeight
    );
    
    if (candidates.length === 0) {
      return {
        text: 'Not detected',
        confidence: 0,
        boundingBox: {
          x: Math.floor(imgWidth * 0.25),
          y: Math.floor(imgHeight * 0.75),
          width: Math.floor(imgWidth * 0.5),
          height: Math.floor(imgHeight * 0.15)
        }
      };
    }
    
    // Sort by score (YOLO detection score)
    candidates.sort((a, b) => b.score - a.score);
    
    console.log(`License plate OCR: Trying top ${Math.min(candidates.length, 5)} candidate regions...`);
    
    // Try OCR on top candidates (limit to 5 to avoid too much processing)
    const topCandidates = candidates.slice(0, 5);
    const batchSize = 2; // Process 2 at a time to avoid overwhelming
    let bestResult = { text: '', confidence: 0, boundingBox: topCandidates[0] };
    
    for (let i = 0; i < topCandidates.length; i += batchSize) {
      const batch = topCandidates.slice(i, i + batchSize);
      const results = await Promise.all(
        batch.map((candidate, idx) => tryOCROnRegion(image, candidate, i + idx))
      );
      
      // Find best result in this batch
      for (const result of results) {
        const candidateIdx = topCandidates.findIndex(c => 
          c.x === result.boundingBox.x && 
          c.y === result.boundingBox.y &&
          c.width === result.boundingBox.width &&
          c.height === result.boundingBox.height
        ) + 1;
        
        console.log(`License plate OCR: Candidate ${candidateIdx} - Text: "${result.text}", Confidence: ${result.confidence}`);
        
        // Prefer results with actual text and reasonable confidence
        if (result.text.length > 0) {
          // Score: confidence * text length (prefer longer, more confident results)
          // Also prefer results with 4+ characters (typical license plate length)
          const lengthBonus = result.text.length >= 4 ? 1.5 : 1.0;
          const score = result.confidence * result.text.length * lengthBonus;
          const bestScore = bestResult.confidence * bestResult.text.length * (bestResult.text.length >= 4 ? 1.5 : 1.0);
          
          if (score > bestScore || (bestResult.text.length === 0 && result.text.length > 0)) {
            bestResult = result;
          }
        }
      }
      
      // If we found a good result, stop trying more
      if (bestResult.text.length >= 4 && bestResult.confidence > 40) {
        console.log(`License plate OCR: Good result found, stopping early`);
        break;
      }
    }
    
    console.log(`License plate OCR: Best result - Text: "${bestResult.text}", Confidence: ${bestResult.confidence}`);
    
    return {
      text: bestResult.text || 'Not recognized',
      confidence: bestResult.confidence || 0,
      boundingBox: bestResult.boundingBox
    };
  } catch (error) {
    console.error('Error recognizing license plate:', error);
    return {
      text: 'Error',
      confidence: 0,
      boundingBox: null
    };
  }
}
