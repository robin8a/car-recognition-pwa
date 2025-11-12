/**
 * License plate OCR service using Tesseract.js
 * First segments the car, then finds license plate in the segmented region
 */
import Tesseract from 'tesseract.js';
import { enhanceContrast, toGrayscale, cropImage } from '../utils/imagePreprocessing';

/**
 * Find rectangular regions that could be license plates in the segmented car region
 * @param {HTMLImageElement|HTMLCanvasElement} image - Original image
 * @param {Uint8Array} segmentationMap - Segmentation map from DeepLab
 * @param {number} width - Image width
 * @param {number} height - Image height
 * @param {number} segWidth - Segmentation map width
 * @param {number} segHeight - Segmentation map height
 * @param {number|null} carClassIndex - Class index for car/vehicle, or null to use entire image
 * @param {boolean} useEntireImage - If true, use entire image instead of segmentation
 * @returns {{x: number, y: number, width: number, height: number}|null} Bounding box
 */
function findLicensePlateInSegmentedCar(image, segmentationMap, width, height, segWidth, segHeight, carClassIndex, useEntireImage) {
  if (useEntireImage || carClassIndex === null) {
    // Fallback: use bottom center of image
    console.log('License plate detection: Using fallback (entire image)');
    return {
      x: Math.floor(width * 0.2),
      y: Math.floor(height * 0.7),
      width: Math.floor(width * 0.6),
      height: Math.floor(height * 0.2)
    };
  }
  
  // Find car bounding box from segmentation
  let minX = segWidth, minY = segHeight, maxX = -1, maxY = -1;
  let carPixelsFound = false;
  
  for (let y = 0; y < segHeight; y++) {
    for (let x = 0; x < segWidth; x++) {
      const index = y * segWidth + x;
      if (index < segmentationMap.length && segmentationMap[index] === carClassIndex) {
        carPixelsFound = true;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  
  console.log(`License plate detection: Car bounding box in segmentation: (${minX}, ${minY}) to (${maxX}, ${maxY})`);
  
  if (!carPixelsFound || maxX < minX || maxY < minY) {
    console.warn('License plate detection: No car pixels found in segmentation, using fallback');
    return {
      x: Math.floor(width * 0.2),
      y: Math.floor(height * 0.7),
      width: Math.floor(width * 0.6),
      height: Math.floor(height * 0.2)
    };
  }
  
  // Convert segmentation coordinates to image coordinates
  const scaleX = width / segWidth;
  const scaleY = height / segHeight;
  
  const carMinX = minX * scaleX;
  const carMinY = minY * scaleY;
  const carMaxX = maxX * scaleX;
  const carMaxY = maxY * scaleY;
  
  const carWidth = carMaxX - carMinX;
  const carHeight = carMaxY - carMinY;
  
  console.log(`License plate detection: Car bounding box in image: (${carMinX}, ${carMinY}) to (${carMaxX}, ${carMaxY}), size: ${carWidth}x${carHeight}`);
  
  // License plate is typically at bottom 15-25% of car, center region
  // Look in the bottom portion of the car
  const plateRegionHeight = carHeight * 0.25;
  const plateRegionY = carMaxY - plateRegionHeight;
  const plateRegionWidth = carWidth * 0.7;
  const plateRegionX = carMinX + (carWidth - plateRegionWidth) / 2;
  
  const boundingBox = {
    x: Math.max(0, Math.floor(plateRegionX)),
    y: Math.max(0, Math.floor(plateRegionY)),
    width: Math.min(width - Math.floor(plateRegionX), Math.floor(plateRegionWidth)),
    height: Math.min(height - Math.floor(plateRegionY), Math.floor(plateRegionHeight))
  };
  
  console.log(`License plate detection: Estimated plate region:`, boundingBox);
  
  return boundingBox;
}

/**
 * Perform OCR on license plate image
 * @param {HTMLImageElement|HTMLCanvasElement} image - Car image
 * @param {Object} segmentationResult - Result from segmentCar
 * @returns {Promise<{text: string, confidence: number, boundingBox: {x: number, y: number, width: number, height: number}}>} OCR result
 */
export async function recognizeLicensePlate(image, segmentationResult) {
  try {
    const imgWidth = image.width || image.naturalWidth;
    const imgHeight = image.height || image.naturalHeight;
    
    // Find license plate region in segmented car
    const boundingBox = findLicensePlateInSegmentedCar(
      image,
      segmentationResult.segmentationMap,
      imgWidth,
      imgHeight,
      segmentationResult.segWidth,
      segmentationResult.segHeight,
      segmentationResult.carClassIndex,
      segmentationResult.useEntireImage
    );
    
    if (!boundingBox || boundingBox.width < 50 || boundingBox.height < 20) {
      console.warn('License plate detection: Bounding box too small, using fallback');
      // Fallback: try bottom center of image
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
    
    // Crop license plate region
    const croppedCanvas = cropImage(
      image,
      boundingBox.x,
      boundingBox.y,
      boundingBox.width,
      boundingBox.height
    );
    
    // Preprocess for OCR: enhance contrast and convert to grayscale
    const enhancedCanvas = enhanceContrast(croppedCanvas);
    const grayscaleCanvas = toGrayscale(enhancedCanvas);
    
    // Perform OCR with character whitelist (alphanumeric)
    const { data: { text, confidence } } = await Tesseract.recognize(
      grayscaleCanvas,
      'eng',
      {
        logger: m => {
          if (m.status === 'recognizing text') {
            console.log(`OCR progress: ${Math.round(m.progress * 100)}%`);
          }
        }
      }
    );
    
    console.log(`License plate OCR: Raw text: "${text}", Confidence: ${confidence}`);
    
    // Clean up text (remove spaces, special chars, keep alphanumeric)
    const cleanedText = text
      .replace(/\s+/g, '')
      .replace(/[^A-Z0-9]/gi, '')
      .toUpperCase()
      .trim();
    
    console.log(`License plate OCR: Cleaned text: "${cleanedText}"`);
    
    return {
      text: cleanedText || 'Not recognized',
      confidence: confidence || 0,
      boundingBox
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
