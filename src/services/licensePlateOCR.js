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
    // Use larger minimum size for better character recognition
    croppedCanvas = upscaleIfNeeded(croppedCanvas, 500, 120);
    
    // Try multiple preprocessing methods and pick the best
    const methods = [
      // Method 1: Threshold (best for high contrast plates)
      () => {
        const gray = toGrayscale(croppedCanvas);
        return applyThreshold(gray);
      },
      // Method 2: Enhanced contrast + grayscale + threshold
      () => {
        const enhanced = enhanceContrast(croppedCanvas);
        const gray = toGrayscale(enhanced);
        return applyThreshold(gray);
      },
      // Method 3: Enhanced contrast + grayscale
      () => {
        const enhanced = enhanceContrast(croppedCanvas);
        return toGrayscale(enhanced);
      },
      // Method 4: Just grayscale
      () => toGrayscale(croppedCanvas),
      // Method 5: Upscale more + threshold (for better character recognition)
      () => {
        const upscaled = upscaleIfNeeded(croppedCanvas, 600, 150);
        const gray = toGrayscale(upscaled);
        return applyThreshold(gray);
      }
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
        
        // Clean up text - be more careful with character substitution
        let cleanedText = text
          .replace(/\s+/g, '')
          .replace(/[^A-Z0-9]/gi, '')
          .toUpperCase()
          .trim();
        
        // Common OCR mistakes: try to correct them
        // G/0 confusion (common - G looks like 0), O/0 confusion, I/1 confusion
        // But be conservative - only if it makes sense
        cleanedText = cleanedText
          .replace(/[G]/g, (match, offset) => {
            // If surrounded by numbers or at start/end with numbers nearby, likely 0
            if (offset > 0 && offset < cleanedText.length - 1) {
              const prev = cleanedText[offset - 1];
              const next = cleanedText[offset + 1];
              if (/\d/.test(prev) && /\d/.test(next)) {
                return '0'; // G between numbers is likely 0
              }
            } else if (offset === 0 && cleanedText.length > 1 && /\d/.test(cleanedText[1])) {
              // G at start followed by number
              return '0';
            } else if (offset === cleanedText.length - 1 && cleanedText.length > 1 && /\d/.test(cleanedText[offset - 1])) {
              // G at end preceded by number
              return '0';
            }
            return match;
          })
          .replace(/[O]/g, (match, offset) => {
            // If surrounded by numbers, likely 0
            if (offset > 0 && offset < cleanedText.length - 1) {
              const prev = cleanedText[offset - 1];
              const next = cleanedText[offset + 1];
              if ((/\d/.test(prev) || prev === '0') && (/\d/.test(next) || next === '0')) {
                return '0';
              }
            }
            return match;
          })
          .replace(/[I]/g, (match, offset) => {
            // If surrounded by numbers, likely 1
            if (offset > 0 && offset < cleanedText.length - 1) {
              const prev = cleanedText[offset - 1];
              const next = cleanedText[offset + 1];
              if (/\d/.test(prev) && /\d/.test(next)) {
                return '1';
              }
            }
            return match;
          });
        
        // Prefer longer text with reasonable confidence
        // Heavy preference for 6+ characters
        if (cleanedText.length > 0) {
          const lengthBonus = cleanedText.length >= 6 ? 5.0 : 
            (cleanedText.length >= 5 ? 3.0 : 
            (cleanedText.length >= 4 ? 2.0 : 1.0));
          const score = confidence * cleanedText.length * lengthBonus;
          
          const bestLengthBonus = bestResult.text.length >= 6 ? 5.0 : 
            (bestResult.text.length >= 5 ? 3.0 : 
            (bestResult.text.length >= 4 ? 2.0 : 1.0));
          const bestScore = bestResult.confidence * bestResult.text.length * bestLengthBonus;
          
          if (score > bestScore || (bestResult.text.length === 0 && cleanedText.length > 0)) {
            bestResult = { text: cleanedText, confidence };
          }
        }
        
        // If we got a good result (6+ chars), stop trying other methods
        if (cleanedText.length >= 6 && confidence > 35) {
          break;
        }
        
        // Also stop for 5+ chars with high confidence
        if (cleanedText.length >= 5 && confidence > 55) {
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
    
    // Try OCR on top candidates - validate detection with OCR results
    // Try more candidates since we now search both front and rear
    const topCandidates = candidates.slice(0, 15);
    const batchSize = 3; // Process 3 at a time
    let bestResult = { text: '', confidence: 0, boundingBox: topCandidates[0] || null };
    const ocrResults = [];
    
    for (let i = 0; i < topCandidates.length; i += batchSize) {
      const batch = topCandidates.slice(i, i + batchSize);
      const results = await Promise.all(
        batch.map((candidate, idx) => tryOCROnRegion(image, candidate, i + idx))
      );
      
      // Store all results for validation
      for (const result of results) {
        const candidateIdx = topCandidates.findIndex(c => 
          c.x === result.boundingBox.x && 
          c.y === result.boundingBox.y &&
          c.width === result.boundingBox.width &&
          c.height === result.boundingBox.height
        ) + 1;
        
        console.log(`License plate OCR: Candidate ${candidateIdx} - Text: "${result.text}", Confidence: ${result.confidence}`);
        
        ocrResults.push({
          ...result,
          candidateIndex: candidateIdx,
          originalScore: topCandidates[candidateIdx - 1]?.score || 0
        });
        
        // Prefer results with actual text and reasonable confidence
        if (result.text.length > 0) {
          // Enhanced scoring: combine detection score with OCR confidence
          const detectionScore = topCandidates[candidateIdx - 1]?.score || 0;
          
          // Heavy preference for 6+ character results (typical license plate length)
          let lengthBonus = 1.0;
          if (result.text.length >= 6) {
            lengthBonus = 5.0; // Very high bonus for 6+ characters
          } else if (result.text.length >= 5) {
            lengthBonus = 3.0;
          } else if (result.text.length >= 4) {
            lengthBonus = 2.0;
          } else if (result.text.length >= 3) {
            lengthBonus = 1.5;
          }
          
          const confidenceBonus = result.confidence > 50 ? 1.5 : (result.confidence > 30 ? 1.2 : 1.0);
          
          // Combined score: detection score + OCR validation
          // For 6+ characters, heavily weight OCR result
          const ocrWeight = result.text.length >= 6 ? 0.7 : 0.5;
          const detectionWeight = result.text.length >= 6 ? 0.3 : 0.5;
          
          const combinedScore = (detectionScore * detectionWeight) + 
            (result.confidence * result.text.length * lengthBonus * confidenceBonus * ocrWeight);
          
          const bestLengthBonus = bestResult.text.length >= 6 ? 5.0 : 
            (bestResult.text.length >= 5 ? 3.0 : 
            (bestResult.text.length >= 4 ? 2.0 : 
            (bestResult.text.length >= 3 ? 1.5 : 1.0)));
          const bestOcrWeight = bestResult.text.length >= 6 ? 0.7 : 0.5;
          const bestDetectionWeight = bestResult.text.length >= 6 ? 0.3 : 0.5;
          const bestConfidenceBonus = bestResult.confidence > 50 ? 1.5 : (bestResult.confidence > 30 ? 1.2 : 1.0);
          
          const bestCombinedScore = (bestResult.originalScore || 0) * bestDetectionWeight + 
            (bestResult.confidence * bestResult.text.length * bestLengthBonus * bestConfidenceBonus * bestOcrWeight);
          
          if (combinedScore > bestCombinedScore || (bestResult.text.length === 0 && result.text.length > 0)) {
            bestResult = { ...result, originalScore: detectionScore };
          }
        }
      }
      
      // If we found a very good result (6+ chars with decent confidence), stop trying more
      if (bestResult.text.length >= 6 && bestResult.confidence > 40) {
        console.log(`License plate OCR: Excellent result found (${bestResult.text.length} chars), stopping early`);
        break;
      }
      
      // Also stop if we found 5+ chars with high confidence
      if (bestResult.text.length >= 5 && bestResult.confidence > 60) {
        console.log(`License plate OCR: Good result found (${bestResult.text.length} chars, ${bestResult.confidence}% confidence), stopping early`);
        break;
      }
    }
    
    // If no good OCR result, prefer candidate with highest detection score
    if (bestResult.text.length === 0 && topCandidates.length > 0) {
      console.log('License plate OCR: No OCR text found, using highest scored detection');
      bestResult = {
        text: 'Not recognized',
        confidence: 0,
        boundingBox: topCandidates[0]
      };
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
