/**
 * YOLO-style license plate detection
 * Uses focused search on bottom of car with sliding window approach
 */
import * as tf from '@tensorflow/tfjs';

/**
 * Calculate contrast score for a region
 */
function calculateContrastScore(imageData, x, y, width, height, imgWidth) {
  const data = imageData.data;
  const pixels = [];
  
  for (let py = Math.floor(y); py < Math.floor(y + height) && py < imageData.height; py++) {
    for (let px = Math.floor(x); px < Math.floor(x + width) && px < imageData.width; px++) {
      const idx = (py * imgWidth + px) * 4;
      if (idx < data.length - 3) {
        const gray = data[idx] * 0.299 + data[idx + 1] * 0.587 + data[idx + 2] * 0.114;
        pixels.push(gray);
      }
    }
  }
  
  if (pixels.length === 0) return 0;
  
  const mean = pixels.reduce((a, b) => a + b, 0) / pixels.length;
  const variance = pixels.reduce((sum, val) => sum + Math.pow(val - mean, 2), 0) / pixels.length;
  return Math.sqrt(variance);
}

/**
 * Calculate edge density for a region
 */
function calculateEdgeDensity(imageData, x, y, width, height, imgWidth) {
  const data = imageData.data;
  let edgeCount = 0;
  let pixelCount = 0;
  
  for (let py = Math.floor(y) + 1; py < Math.floor(y + height) - 1 && py < imageData.height - 1; py++) {
    for (let px = Math.floor(x) + 1; px < Math.floor(x + width) - 1 && px < imageData.width - 1; px++) {
      pixelCount++;
      const idx = (py * imgWidth + px) * 4;
      const idxRight = (py * imgWidth + (px + 1)) * 4;
      const idxDown = ((py + 1) * imgWidth + px) * 4;
      
      if (idx < data.length - 3 && idxRight < data.length - 3 && idxDown < data.length - 3) {
        const gray = data[idx] * 0.299 + data[idx + 1] * 0.587 + data[idx + 2] * 0.114;
        const grayRight = data[idxRight] * 0.299 + data[idxRight + 1] * 0.587 + data[idxRight + 2] * 0.114;
        const grayDown = data[idxDown] * 0.299 + data[idxDown + 1] * 0.587 + data[idxDown + 2] * 0.114;
        
        if (Math.abs(gray - grayRight) > 40 || Math.abs(gray - grayDown) > 40) {
          edgeCount++;
        }
      }
    }
  }
  
  return pixelCount > 0 ? edgeCount / pixelCount : 0;
}

/**
 * Calculate horizontal line variance (license plates have horizontal text lines)
 */
function calculateHorizontalLineVariance(imageData, x, y, width, height, imgWidth) {
  const data = imageData.data;
  const lineVariances = [];
  
  // Sample multiple horizontal lines
  const numLines = Math.min(15, Math.floor(height));
  const stepY = Math.max(1, Math.floor(height / numLines));
  
  for (let py = Math.floor(y); py < Math.floor(y + height) && py < imageData.height; py += stepY) {
    const linePixels = [];
    for (let px = Math.floor(x); px < Math.floor(x + width) && px < imageData.width; px++) {
      const idx = (py * imgWidth + px) * 4;
      if (idx < data.length - 3) {
        const gray = data[idx] * 0.299 + data[idx + 1] * 0.587 + data[idx + 2] * 0.114;
        linePixels.push(gray);
      }
    }
    
    if (linePixels.length > 0) {
      const mean = linePixels.reduce((a, b) => a + b, 0) / linePixels.length;
      const variance = linePixels.reduce((sum, val) => sum + Math.pow(val - mean, 2), 0) / linePixels.length;
      lineVariances.push(Math.sqrt(variance));
    }
  }
  
  if (lineVariances.length === 0) return 0;
  return lineVariances.reduce((a, b) => a + b, 0) / lineVariances.length;
}

/**
 * Non-maximum suppression
 */
function nonMaxSuppression(boxes, iouThreshold = 0.5) {
  if (boxes.length === 0) return [];
  
  boxes.sort((a, b) => b.score - a.score);
  const selected = [];
  const suppressed = new Set();
  
  for (let i = 0; i < boxes.length; i++) {
    if (suppressed.has(i)) continue;
    selected.push(boxes[i]);
    
    for (let j = i + 1; j < boxes.length; j++) {
      if (suppressed.has(j)) continue;
      const iou = calculateIoU(boxes[i].bbox, boxes[j].bbox);
      if (iou > iouThreshold) suppressed.add(j);
    }
  }
  
  return selected;
}

/**
 * Calculate IoU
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

/**
 * Sliding window detection focused on bottom of car
 * @param {HTMLImageElement|HTMLCanvasElement} image - Input image
 * @param {Object} carBoundingBox - Car bounding box from segmentation {x, y, width, height}
 * @returns {Promise<Array>} Detected license plate regions
 */
async function slidingWindowDetection(image, carBoundingBox) {
  const imgWidth = image.width || image.naturalWidth;
  const imgHeight = image.height || image.naturalHeight;
  
  // Create canvas for analysis
  const canvas = document.createElement('canvas');
  canvas.width = imgWidth;
  canvas.height = imgHeight;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(image, 0, 0);
  const imageData = ctx.getImageData(0, 0, imgWidth, imgHeight);
  
  // Define search region - bottom portion of car
  let searchX, searchY, searchWidth, searchHeight;
  
  if (carBoundingBox) {
    // Use bottom 20% of car, center 80% width
    searchX = carBoundingBox.x + carBoundingBox.width * 0.1;
    searchY = carBoundingBox.y + carBoundingBox.height * 0.8;
    searchWidth = carBoundingBox.width * 0.8;
    searchHeight = carBoundingBox.height * 0.2;
  } else {
    // Fallback: bottom 25% of image
    searchX = imgWidth * 0.1;
    searchY = imgHeight * 0.75;
    searchWidth = imgWidth * 0.8;
    searchHeight = imgHeight * 0.25;
  }
  
  // Ensure search region is within image bounds
  searchX = Math.max(0, Math.floor(searchX));
  searchY = Math.max(0, Math.floor(searchY));
  searchWidth = Math.min(imgWidth - searchX, Math.floor(searchWidth));
  searchHeight = Math.min(imgHeight - searchY, Math.floor(searchHeight));
  
  console.log(`Sliding window: Searching region (${searchX}, ${searchY}, ${searchWidth}, ${searchHeight})`);
  
  const candidates = [];
  
  // License plate typical dimensions (relative to image)
  const plateWidths = [
    imgWidth * 0.12,  // Small plate
    imgWidth * 0.15,  // Medium plate
    imgWidth * 0.18,  // Large plate
    imgWidth * 0.20,  // Extra large plate
  ];
  
  const aspectRatios = [2.5, 3.0, 3.5, 4.0, 4.5]; // Width:Height ratios
  
  // Sliding window with step size
  const stepX = Math.floor(searchWidth / 20); // 20 steps horizontally
  const stepY = Math.floor(searchHeight / 10); // 10 steps vertically
  
  for (const plateWidth of plateWidths) {
    for (const aspectRatio of aspectRatios) {
      const plateHeight = plateWidth / aspectRatio;
      
      // Slide window through search region
      for (let y = searchY; y + plateHeight <= searchY + searchHeight; y += stepY) {
        for (let x = searchX; x + plateWidth <= searchX + searchWidth; x += stepX) {
          // Ensure within bounds
          if (x >= 0 && y >= 0 && x + plateWidth <= imgWidth && y + plateHeight <= imgHeight) {
            // Calculate scores
            const contrast = calculateContrastScore(imageData, x, y, plateWidth, plateHeight, imgWidth);
            const edgeDensity = calculateEdgeDensity(imageData, x, y, plateWidth, plateHeight, imgWidth);
            const lineVariance = calculateHorizontalLineVariance(imageData, x, y, plateWidth, plateHeight, imgWidth);
            
            // Combined score (weighted)
            const score = (contrast * 0.3) + (edgeDensity * 6000 * 0.4) + (lineVariance * 0.3);
            
            // Only add if score is above threshold
            if (score > 30) {
              candidates.push({
                x: Math.floor(x),
                y: Math.floor(y),
                width: Math.floor(plateWidth),
                height: Math.floor(plateHeight),
                score: score,
                contrast: contrast,
                edgeDensity: edgeDensity,
                lineVariance: lineVariance
              });
            }
          }
        }
      }
    }
  }
  
  console.log(`Sliding window: Generated ${candidates.length} candidates before NMS`);
  
  // Apply NMS
  const boxes = candidates.map(c => ({
    bbox: [c.x, c.y, c.width, c.height],
    score: c.score
  }));
  
  const filtered = nonMaxSuppression(boxes, 0.3);
  
  console.log(`Sliding window: ${filtered.length} candidates after NMS`);
  
  // Map back to full candidate objects
  const result = filtered.map(box => {
    const candidate = candidates.find(c => 
      Math.abs(c.x - box.bbox[0]) < 5 && 
      Math.abs(c.y - box.bbox[1]) < 5 &&
      Math.abs(c.width - box.bbox[2]) < 5 &&
      Math.abs(c.height - box.bbox[3]) < 5
    );
    return candidate || {
      x: box.bbox[0],
      y: box.bbox[1],
      width: box.bbox[2],
      height: box.bbox[3],
      score: box.score
    };
  });
  
  return result;
}

/**
 * YOLO-style license plate detection with car segmentation context
 * @param {HTMLImageElement|HTMLCanvasElement} image - Car image
 * @param {Object} segmentationResult - Segmentation result with car bounding box info
 * @returns {Promise<Array<{x: number, y: number, width: number, height: number, score: number}>>} Detected license plate regions
 */
export async function detectLicensePlatesYOLO(image, segmentationResult = null) {
  try {
    console.log('YOLO-style detection: Starting sliding window detection...');
    
    // Extract car bounding box from segmentation if available
    let carBoundingBox = null;
    
    if (segmentationResult && !segmentationResult.useEntireImage && segmentationResult.carClassIndex !== null) {
      const segWidth = segmentationResult.segWidth;
      const segHeight = segmentationResult.segHeight;
      const segmentationMap = segmentationResult.segmentationMap;
      const imgWidth = image.width || image.naturalWidth;
      const imgHeight = image.height || image.naturalHeight;
      
      // Find car bounding box
      let minX = segWidth, minY = segHeight, maxX = -1, maxY = -1;
      
      for (let y = 0; y < segHeight; y++) {
        for (let x = 0; x < segWidth; x++) {
          const index = y * segWidth + x;
          if (index < segmentationMap.length && segmentationMap[index] === segmentationResult.carClassIndex) {
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
          }
        }
      }
      
      if (maxX >= minX && maxY >= minY) {
        const scaleX = imgWidth / segWidth;
        const scaleY = imgHeight / segHeight;
        
        carBoundingBox = {
          x: minX * scaleX,
          y: minY * scaleY,
          width: (maxX - minX) * scaleX,
          height: (maxY - minY) * scaleY
        };
        
        console.log(`YOLO detection: Car bounding box: (${carBoundingBox.x}, ${carBoundingBox.y}, ${carBoundingBox.width}, ${carBoundingBox.height})`);
      }
    }
    
    // Use sliding window detection
    const detections = await slidingWindowDetection(image, carBoundingBox);
    
    console.log(`YOLO-style detection: Found ${detections.length} potential license plate regions`);
    
    // Sort by score
    detections.sort((a, b) => b.score - a.score);
    
    // Log top 5 candidates for debugging
    if (detections.length > 0) {
      console.log('Top 5 candidates:');
      detections.slice(0, 5).forEach((det, idx) => {
        console.log(`  ${idx + 1}. Score: ${det.score.toFixed(2)}, Position: (${det.x}, ${det.y}), Size: ${det.width}x${det.height}, Contrast: ${det.contrast?.toFixed(2)}, Edges: ${det.edgeDensity?.toFixed(4)}`);
      });
    }
    
    return detections.slice(0, 10);
  } catch (error) {
    console.error('YOLO-style detection error:', error);
    return [];
  }
}
