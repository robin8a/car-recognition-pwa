/**
 * Car segmentation service using DeepLab
 */
import * as deeplab from '@tensorflow-models/deeplab';
import * as tf from '@tensorflow/tfjs';

let model = null;

/**
 * Load DeepLab segmentation model (lazy loading)
 * @returns {Promise<deeplab.DeepLab>} Loaded model
 */
async function loadModel() {
  if (!model) {
    console.log('Loading DeepLab segmentation model...');
    model = await deeplab.load({
      base: 'pascal',
      quantizationBytes: 2
    });
    console.log('DeepLab model loaded');
  }
  return model;
}

/**
 * Segment car from image
 * @param {HTMLImageElement|HTMLCanvasElement} image - Car image
 * @returns {Promise<{segmentationMap: Uint8Array, canvas: HTMLCanvasElement, width: number, height: number, segWidth: number, segHeight: number, carClassIndex: number}>} Segmentation result
 */
export async function segmentCar(image) {
  try {
    const loadedModel = await loadModel();
    
    const imgWidth = image.width || image.naturalWidth;
    const imgHeight = image.height || image.naturalHeight;
    
    // Run segmentation
    const segmentation = await loadedModel.segment(image);
    
    // DeepLab may resize the image, so get actual segmentation dimensions
    const segWidth = segmentation.width;
    const segHeight = segmentation.height;
    const segmentationMap = segmentation.segmentationMap;
    
    console.log(`Image size: ${imgWidth}x${imgHeight}, Segmentation size: ${segWidth}x${segHeight}`);
    console.log(`Segmentation map length: ${segmentationMap.length}, expected: ${segWidth * segHeight}`);
    
    // Check what classes are present in the segmentation
    const classCounts = {};
    for (let i = 0; i < Math.min(segmentationMap.length, segWidth * segHeight); i++) {
      const classIndex = segmentationMap[i];
      classCounts[classIndex] = (classCounts[classIndex] || 0) + 1;
    }
    console.log('Segmentation class distribution:', classCounts);
    console.log('Top 10 classes:', Object.entries(classCounts)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 10)
      .map(([cls, count]) => `Class ${cls}: ${count} pixels`));
    
    // DeepLab Pascal VOC classes: 7=car, 6=bus, 14=motorbike, 3=bicycle
    // Try multiple vehicle classes
    const vehicleClassIndices = [7, 6, 14, 3]; // car, bus, motorbike, bicycle
    let carClassIndex = 7; // Default to car
    let maxPixels = 0;
    
    // Find which vehicle class has the most pixels
    for (const classIdx of vehicleClassIndices) {
      const count = classCounts[classIdx] || 0;
      console.log(`Class ${classIdx} (vehicle): ${count} pixels`);
      if (count > maxPixels) {
        maxPixels = count;
        carClassIndex = classIdx;
      }
    }
    
    // If no vehicle detected, use the entire image as fallback
    if (maxPixels === 0) {
      console.warn('No vehicle detected in segmentation! Using entire image as fallback.');
      carClassIndex = -1; // Special flag to use entire image
    } else {
      console.log(`Using class index ${carClassIndex} for vehicle (${maxPixels} pixels)`);
    }
    
    // Create canvas with segmentation overlay
    const canvas = document.createElement('canvas');
    canvas.width = imgWidth;
    canvas.height = imgHeight;
    const ctx = canvas.getContext('2d');
    
    // Draw original image
    ctx.drawImage(image, 0, 0);
    
    // Get image data
    const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const data = imageData.data;
    
    // Count car pixels for debugging
    let carPixelCount = 0;
    
    // Create mask: keep car pixels, make background transparent
    // Need to scale segmentation map to image size if dimensions differ
    const scaleX = segWidth / imgWidth;
    const scaleY = segHeight / imgHeight;
    
    if (carClassIndex === -1) {
      // Fallback: use entire image (don't make anything transparent)
      carPixelCount = imgWidth * imgHeight;
      console.log(`Fallback: Using entire image (${carPixelCount} pixels)`);
    } else {
      for (let y = 0; y < imgHeight; y++) {
        for (let x = 0; x < imgWidth; x++) {
          const segX = Math.floor(x * scaleX);
          const segY = Math.floor(y * scaleY);
          const segIndex = segY * segWidth + segX;
          const pixelIndex = (y * imgWidth + x) * 4;
          
          if (segIndex < segmentationMap.length && segmentationMap[segIndex] === carClassIndex) {
            carPixelCount++;
          } else {
            // Make non-car pixels transparent
            data[pixelIndex + 3] = 0; // Set alpha to 0
          }
        }
      }
    }
    
    console.log(`Car pixels found: ${carPixelCount} out of ${imgWidth * imgHeight}`);
    
    ctx.putImageData(imageData, 0, 0);
    
    return {
      segmentationMap,
      canvas,
      carMask: segmentationMap,
      width: imgWidth,
      height: imgHeight,
      segWidth: segWidth,
      segHeight: segHeight,
      carClassIndex: carClassIndex === -1 ? null : carClassIndex, // null means use entire image
      useEntireImage: carClassIndex === -1
    };
  } catch (error) {
    console.error('Error segmenting car:', error);
    throw error;
  }
}

/**
 * Dispose model to free memory
 */
export function disposeModel() {
  if (model) {
    model = null;
  }
}
