/**
 * License plate detection using OpenCV-style image processing
 * Based on: https://medium.com/@theophilebuyssens/license-plate-recognition-using-opencv-yolo-and-keras-f5bfe03afc65
 * 
 * Handles both front and rear license plates
 */
import { toGrayscale, cropImage } from '../utils/imagePreprocessing';
import { 
  gaussianBlur, 
  cannyEdgeDetection, 
  findContours, 
  getBoundingRect,
  calculateRectangularity,
  morphologicalOperation,
  adaptiveThreshold,
  otsuThresholding
} from '../utils/opencvStyle';

/**
 * Detect license plate using multiple OpenCV-style methods
 * @param {HTMLImageElement|HTMLCanvasElement} image - Car image
 * @param {Object} segmentationResult - Segmentation result (optional)
 * @returns {Promise<Array<{x: number, y: number, width: number, height: number, score: number}>>} Detected regions
 */
export async function detectLicensePlateOpenCV(image, segmentationResult = null) {
  try {
    const imgWidth = image.width || image.naturalWidth;
    const imgHeight = image.height || image.naturalHeight;
    
    console.log(`OpenCV detection: Image size ${imgWidth}x${imgHeight}`);
    
    const allCandidates = [];
    
    // STRATEGY 1: Search bottom 40% of image (rear plates)
    const bottomSearchRegion = {
      x: Math.floor(imgWidth * 0.05),
      y: Math.floor(imgHeight * 0.60),
      width: Math.floor(imgWidth * 0.9),
      height: Math.floor(imgHeight * 0.40)
    };
    
    // STRATEGY 2: Search top 40% of image (front plates)
    const topSearchRegion = {
      x: Math.floor(imgWidth * 0.05),
      y: Math.floor(imgHeight * 0.0),
      width: Math.floor(imgWidth * 0.9),
      height: Math.floor(imgHeight * 0.40)
    };
    
    // STRATEGY 3: Search center region (side plates or centered)
    const centerSearchRegion = {
      x: Math.floor(imgWidth * 0.1),
      y: Math.floor(imgHeight * 0.3),
      width: Math.floor(imgWidth * 0.8),
      height: Math.floor(imgHeight * 0.4)
    };
    
    const searchRegions = [
      { region: bottomSearchRegion, name: 'bottom', priority: 1.5 },
      { region: topSearchRegion, name: 'top', priority: 1.3 },
      { region: centerSearchRegion, name: 'center', priority: 1.0 }
    ];
    
    // Process each search region with multiple methods
    for (const { region, name, priority } of searchRegions) {
      console.log(`OpenCV detection: Searching ${name} region (${region.x}, ${region.y}, ${region.width}, ${region.height})`);
      
      try {
        const searchCanvas = cropImage(image, region.x, region.y, region.width, region.height);
        const grayCanvas = toGrayscale(searchCanvas);
        const ctx = grayCanvas.getContext('2d');
        let imageData = ctx.getImageData(0, 0, grayCanvas.width, grayCanvas.height);
        
        // Apply Gaussian blur
        imageData = gaussianBlur(imageData, 5);
        
        // METHOD 1: Adaptive Threshold
        try {
          let thresholdData = adaptiveThreshold(imageData, 11, 2);
          thresholdData = morphologicalOperation(thresholdData, 'dilate', 3);
          thresholdData = morphologicalOperation(thresholdData, 'erode', 3);
          thresholdData = morphologicalOperation(thresholdData, 'dilate', 2);
          
          const contours = findContours(thresholdData);
          const candidates = filterContours(contours, region, imgWidth, imgHeight, 1, priority);
          allCandidates.push(...candidates);
        } catch (err) {
          console.warn(`Method 1 (${name}) failed:`, err);
        }
        
        // METHOD 2: Otsu Thresholding
        try {
          let otsuData = otsuThresholding(imageData);
          otsuData = morphologicalOperation(otsuData, 'dilate', 3);
          otsuData = morphologicalOperation(otsuData, 'erode', 3);
          
          const contours = findContours(otsuData);
          const candidates = filterContours(contours, region, imgWidth, imgHeight, 2, priority);
          allCandidates.push(...candidates);
        } catch (err) {
          console.warn(`Method 2 (${name}) failed:`, err);
        }
        
        // METHOD 3: Canny Edges
        try {
          let edgeData = cannyEdgeDetection(imageData, 50, 150);
          edgeData = morphologicalOperation(edgeData, 'dilate', 2);
          
          const contours = findContours(edgeData);
          const candidates = filterContours(contours, region, imgWidth, imgHeight, 3, priority);
          allCandidates.push(...candidates);
        } catch (err) {
          console.warn(`Method 3 (${name}) failed:`, err);
        }
        
        // METHOD 4: Multiple threshold levels
        try {
          for (const threshold of [80, 100, 120, 140, 160, 180]) {
            const width = imageData.width;
            const height = imageData.height;
            const data = imageData.data;
            const output = new Uint8ClampedArray(width * height * 4);
            
            for (let i = 0; i < data.length; i += 4) {
              const gray = data[i];
              const value = gray > threshold ? 255 : 0;
              output[i] = value;
              output[i + 1] = value;
              output[i + 2] = value;
              output[i + 3] = 255;
            }
            
            let thresholdData = new ImageData(output, width, height);
            thresholdData = morphologicalOperation(thresholdData, 'dilate', 3);
            thresholdData = morphologicalOperation(thresholdData, 'erode', 3);
            
            const contours = findContours(thresholdData);
            const candidates = filterContours(contours, region, imgWidth, imgHeight, 4, priority);
            allCandidates.push(...candidates);
          }
        } catch (err) {
          console.warn(`Method 4 (${name}) failed:`, err);
        }
        
      } catch (err) {
        console.warn(`Search region ${name} failed:`, err);
      }
    }
    
    // Add heuristic-based candidates at common locations
    const centerX = imgWidth / 2;
    
    // Bottom center candidates (rear plates)
    const bottomYPositions = [0.88, 0.85, 0.90, 0.82, 0.92];
    const bottomSizes = [
      { width: 0.28, height: 0.08 },
      { width: 0.32, height: 0.07 },
      { width: 0.25, height: 0.09 },
      { width: 0.35, height: 0.06 },
    ];
    
    for (const yPercent of bottomYPositions) {
      for (const size of bottomSizes) {
        const x = centerX - (imgWidth * size.width / 2);
        const y = imgHeight * yPercent - (imgHeight * size.height);
        
        if (x >= 0 && y >= 0 && x + imgWidth * size.width <= imgWidth && y + imgHeight * size.height <= imgHeight) {
          allCandidates.push({
            x: Math.floor(x),
            y: Math.floor(y),
            width: Math.floor(imgWidth * size.width),
            height: Math.floor(imgHeight * size.height),
            score: 150 * (yPercent > 0.85 ? 1.2 : 1.0),
            method: 0,
            aspectRatio: size.width / size.height,
            rectangularity: 0.8
          });
        }
      }
    }
    
    // Top center candidates (front plates)
    const topYPositions = [0.12, 0.15, 0.10, 0.18, 0.08];
    for (const yPercent of topYPositions) {
      for (const size of bottomSizes) {
        const x = centerX - (imgWidth * size.width / 2);
        const y = imgHeight * yPercent;
        
        if (x >= 0 && y >= 0 && x + imgWidth * size.width <= imgWidth && y + imgHeight * size.height <= imgHeight) {
          allCandidates.push({
            x: Math.floor(x),
            y: Math.floor(y),
            width: Math.floor(imgWidth * size.width),
            height: Math.floor(imgHeight * size.height),
            score: 140,
            method: 0,
            aspectRatio: size.width / size.height,
            rectangularity: 0.8
          });
        }
      }
    }
    
    // Remove duplicates and merge similar candidates
    const uniqueCandidates = mergeCandidates(allCandidates);
    
    // Sort by score
    uniqueCandidates.sort((a, b) => b.score - a.score);
    
    console.log(`OpenCV detection: Total ${uniqueCandidates.length} unique candidates from all methods and regions`);
    
    // Log top candidates with detailed info
    if (uniqueCandidates.length > 0) {
      console.log('Top 15 candidates:');
      uniqueCandidates.slice(0, 15).forEach((c, idx) => {
        const yPercent = ((c.y / imgHeight) * 100).toFixed(1);
        const aspectRatio = (c.width / c.height).toFixed(2);
        console.log(`  ${idx + 1}. Score: ${c.score.toFixed(0)}, Y: ${c.y} (${yPercent}%), Size: ${c.width}x${c.height} (${aspectRatio}:1), Method: ${c.method}`);
      });
    }
    
    return uniqueCandidates.slice(0, 20); // Return top 20 for more options
  } catch (error) {
    console.error('OpenCV-style detection error:', error);
    return [];
  }
}

/**
 * Filter contours to find license plate candidates
 * @param {Array} contours - Array of contours
 * @param {Object} searchRegion - Search region
 * @param {number} imgWidth - Full image width
 * @param {number} imgHeight - Full image height
 * @param {number} methodId - Method identifier
 * @param {number} regionPriority - Priority multiplier for this region
 * @returns {Array} Filtered candidates
 */
function filterContours(contours, searchRegion, imgWidth, imgHeight, methodId, regionPriority = 1.0) {
  const candidates = [];
  const minAspectRatio = 1.8; // More lenient
  const maxAspectRatio = 7.0; // More lenient
  const minArea = (searchRegion.width * searchRegion.height) * 0.002; // Lower threshold
  const maxArea = (searchRegion.width * searchRegion.height) * 0.6;
  
  for (const contour of contours) {
    const rect = getBoundingRect(contour);
    if (!rect || rect.width === 0 || rect.height === 0) continue;
    
    const aspectRatio = rect.width / rect.height;
    const area = rect.width * rect.height;
    
    // Check basic criteria
    if (aspectRatio < minAspectRatio || aspectRatio > maxAspectRatio) continue;
    if (area < minArea || area > maxArea) continue;
    if (rect.width < 35 || rect.height < 10) continue; // More lenient
    
    // Calculate rectangularity
    const rectangularity = calculateRectangularity(contour, rect);
    
    // Calculate position score
    const yInImage = searchRegion.y + rect.y;
    const yPercent = yInImage / imgHeight;
    
    // Score both top and bottom regions
    let positionScore = 1.0;
    if (yPercent > 0.75 || yPercent < 0.25) {
      positionScore = 1.5; // Top or bottom
    } else if (yPercent > 0.65 || yPercent < 0.35) {
      positionScore = 1.2;
    }
    
    // Calculate aspect ratio score (prefer 3-4:1)
    const aspectScore = 1 / (1 + Math.abs(aspectRatio - 3.5));
    
    // Combined score with region priority
    const score = area * aspectScore * positionScore * (1 + rectangularity * 0.5) * 100 * regionPriority;
    
    candidates.push({
      x: searchRegion.x + rect.x,
      y: searchRegion.y + rect.y,
      width: rect.width,
      height: rect.height,
      score: score,
      method: methodId,
      aspectRatio: aspectRatio,
      rectangularity: rectangularity
    });
  }
  
  return candidates;
}

/**
 * Merge similar/overlapping candidates
 * @param {Array} candidates - Array of candidates
 * @returns {Array} Merged candidates
 */
function mergeCandidates(candidates) {
  const merged = [];
  const used = new Set();
  
  for (let i = 0; i < candidates.length; i++) {
    if (used.has(i)) continue;
    
    const candidate = candidates[i];
    const group = [candidate];
    used.add(i);
    
    // Find overlapping candidates
    for (let j = i + 1; j < candidates.length; j++) {
      if (used.has(j)) continue;
      
      const other = candidates[j];
      const iou = calculateIoU(
        [candidate.x, candidate.y, candidate.width, candidate.height],
        [other.x, other.y, other.width, other.height]
      );
      
      if (iou > 0.4) { // Lower threshold to merge more
        group.push(other);
        used.add(j);
      }
    }
    
    // Merge group - take the one with highest score
    group.sort((a, b) => b.score - a.score);
    merged.push(group[0]);
  }
  
  return merged;
}

/**
 * Calculate IoU between two boxes
 */
function calculateIoU(box1, box2) {
  const [x1, y1, w1, h1] = box1;
  const [x2, y2, w2, h2] = box2;
  
  const x1Max = x1 + w1;
  const y1Max = y1 + h1;
  const x2Max = x2 + w2;
  const y2Max = y2 + h2;
  
  const xOverlap = Math.max(0, Math.min(x1Max, x2Max) - Math.max(x1, x2));
  const yOverlap = Math.max(0, Math.min(y1Max, y2Max) - Math.max(y1, y2));
  const overlapArea = xOverlap * yOverlap;
  
  const box1Area = w1 * h1;
  const box2Area = w2 * h2;
  const unionArea = box1Area + box2Area - overlapArea;
  
  return unionArea > 0 ? overlapArea / unionArea : 0;
}
