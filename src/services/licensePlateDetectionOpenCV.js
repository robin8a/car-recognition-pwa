/**
 * License plate detection using OpenCV-style image processing
 * Based on: https://medium.com/@theophilebuyssens/license-plate-recognition-using-opencv-yolo-and-keras-f5bfe03afc65
 */
import { toGrayscale, cropImage } from '../utils/imagePreprocessing';
import { 
  gaussianBlur, 
  cannyEdgeDetection, 
  findContours, 
  getBoundingRect,
  morphologicalOperation,
  adaptiveThreshold
} from '../utils/opencvStyle';

/**
 * Detect license plate using OpenCV-style processing
 * @param {HTMLImageElement|HTMLCanvasElement} image - Car image
 * @param {Object} segmentationResult - Segmentation result (optional)
 * @returns {Promise<Array<{x: number, y: number, width: number, height: number, score: number}>>} Detected regions
 */
export async function detectLicensePlateOpenCV(image, segmentationResult = null) {
  try {
    const imgWidth = image.width || image.naturalWidth;
    const imgHeight = image.height || image.naturalHeight;
    
    // Define search region
    let searchRegion = null;
    
    if (segmentationResult && !segmentationResult.useEntireImage && segmentationResult.carClassIndex !== null) {
      // Use car bounding box from segmentation
      const segWidth = segmentationResult.segWidth;
      const segHeight = segmentationResult.segHeight;
      const segmentationMap = segmentationResult.segmentationMap;
      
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
        
        const carX = minX * scaleX;
        const carY = minY * scaleY;
        const carWidth = (maxX - minX) * scaleX;
        const carHeight = (maxY - minY) * scaleY;
        
        // Focus on bottom 25% of car
        searchRegion = {
          x: Math.max(0, Math.floor(carX + carWidth * 0.1)),
          y: Math.max(0, Math.floor(carY + carHeight * 0.75)),
          width: Math.min(imgWidth - Math.floor(carX + carWidth * 0.1), Math.floor(carWidth * 0.8)),
          height: Math.min(imgHeight - Math.floor(carY + carHeight * 0.75), Math.floor(carHeight * 0.25))
        };
      }
    }
    
    if (!searchRegion) {
      // Fallback: bottom 30% of image
      searchRegion = {
        x: Math.floor(imgWidth * 0.05),
        y: Math.floor(imgHeight * 0.70),
        width: Math.floor(imgWidth * 0.9),
        height: Math.floor(imgHeight * 0.30)
      };
    }
    
    console.log(`OpenCV detection: Searching region (${searchRegion.x}, ${searchRegion.y}, ${searchRegion.width}, ${searchRegion.height})`);
    
    // Crop search region
    const searchCanvas = cropImage(image, searchRegion.x, searchRegion.y, searchRegion.width, searchRegion.height);
    
    // Convert to grayscale
    const grayCanvas = toGrayscale(searchCanvas);
    const ctx = grayCanvas.getContext('2d');
    let imageData = ctx.getImageData(0, 0, grayCanvas.width, grayCanvas.height);
    
    // Apply Gaussian blur to reduce noise
    imageData = gaussianBlur(imageData, 5);
    
    // Apply adaptive thresholding (better than simple threshold for varying lighting)
    imageData = adaptiveThreshold(imageData, 11, 2);
    
    // Apply morphological operations to connect text regions
    imageData = morphologicalOperation(imageData, 'dilate', 3);
    imageData = morphologicalOperation(imageData, 'erode', 3);
    
    // Find contours
    const contours = findContours(imageData);
    console.log(`OpenCV detection: Found ${contours.length} contours`);
    
    // Filter contours by aspect ratio and size (license plates are rectangular)
    const candidates = [];
    const minAspectRatio = 2.0;
    const maxAspectRatio = 6.0;
    const minArea = (searchRegion.width * searchRegion.height) * 0.01; // At least 1% of search area
    const maxArea = (searchRegion.width * searchRegion.height) * 0.5; // At most 50% of search area
    
    for (const contour of contours) {
      const rect = getBoundingRect(contour);
      if (!rect) continue;
      
      const aspectRatio = rect.width / rect.height;
      const area = rect.width * rect.height;
      
      // Check if it looks like a license plate
      if (aspectRatio >= minAspectRatio && 
          aspectRatio <= maxAspectRatio &&
          area >= minArea &&
          area <= maxArea &&
          rect.width > 50 &&
          rect.height > 15) {
        
        // Convert back to original image coordinates
        candidates.push({
          x: searchRegion.x + rect.x,
          y: searchRegion.y + rect.y,
          width: rect.width,
          height: rect.height,
          score: area * (1 / Math.abs(aspectRatio - 3.5)) // Prefer aspect ratio around 3.5
        });
      }
    }
    
    console.log(`OpenCV detection: Found ${candidates.length} license plate candidates`);
    
    // Sort by score and return top candidates
    candidates.sort((a, b) => b.score - a.score);
    
    // Log top candidates
    if (candidates.length > 0) {
      console.log('Top 5 OpenCV candidates:');
      candidates.slice(0, 5).forEach((c, idx) => {
        console.log(`  ${idx + 1}. Score: ${c.score.toFixed(2)}, Position: (${c.x}, ${c.y}), Size: ${c.width}x${c.height}, Aspect: ${(c.width/c.height).toFixed(2)}`);
      });
    }
    
    return candidates.slice(0, 10);
  } catch (error) {
    console.error('OpenCV-style detection error:', error);
    return [];
  }
}

