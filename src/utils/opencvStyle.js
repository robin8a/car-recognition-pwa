/**
 * OpenCV-style image processing utilities
 * Based on license plate recognition techniques from the article
 */

/**
 * Apply Gaussian blur to reduce noise
 * @param {ImageData} imageData - Input image data
 * @param {number} kernelSize - Blur kernel size (must be odd)
 * @returns {ImageData} Blurred image data
 */
export function gaussianBlur(imageData, kernelSize = 5) {
  const data = new Uint8ClampedArray(imageData.data);
  const width = imageData.width;
  const height = imageData.height;
  
  const radius = Math.floor(kernelSize / 2);
  const output = new Uint8ClampedArray(data.length);
  
  for (let y = radius; y < height - radius; y++) {
    for (let x = radius; x < width - radius; x++) {
      let sumR = 0, sumG = 0, sumB = 0;
      let count = 0;
      
      for (let ky = -radius; ky <= radius; ky++) {
        for (let kx = -radius; kx <= radius; kx++) {
          const idx = ((y + ky) * width + (x + kx)) * 4;
          sumR += data[idx];
          sumG += data[idx + 1];
          sumB += data[idx + 2];
          count++;
        }
      }
      
      const idx = (y * width + x) * 4;
      output[idx] = sumR / count;
      output[idx + 1] = sumG / count;
      output[idx + 2] = sumB / count;
      output[idx + 3] = data[idx + 3];
    }
  }
  
  // Copy edges
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (y < radius || y >= height - radius || x < radius || x >= width - radius) {
        const idx = (y * width + x) * 4;
        output[idx] = data[idx];
        output[idx + 1] = data[idx + 1];
        output[idx + 2] = data[idx + 2];
        output[idx + 3] = data[idx + 3];
      }
    }
  }
  
  return new ImageData(output, width, height);
}

/**
 * Otsu's thresholding method
 * @param {ImageData} imageData - Grayscale image data
 * @returns {number} Optimal threshold value
 */
function otsuThreshold(imageData) {
  const data = imageData.data;
  const width = imageData.width;
  const height = imageData.height;
  
  // Build histogram
  const histogram = new Array(256).fill(0);
  let totalPixels = 0;
  
  for (let i = 0; i < data.length; i += 4) {
    const gray = data[i];
    histogram[gray]++;
    totalPixels++;
  }
  
  // Calculate Otsu's threshold
  let sum = 0;
  for (let i = 0; i < 256; i++) {
    sum += i * histogram[i];
  }
  
  let sumB = 0;
  let wB = 0;
  let wF = 0;
  let maxVariance = 0;
  let threshold = 0;
  
  for (let i = 0; i < 256; i++) {
    wB += histogram[i];
    if (wB === 0) continue;
    
    wF = totalPixels - wB;
    if (wF === 0) break;
    
    sumB += i * histogram[i];
    const mB = sumB / wB;
    const mF = (sum - sumB) / wF;
    
    const variance = wB * wF * (mB - mF) * (mB - mF);
    
    if (variance > maxVariance) {
      maxVariance = variance;
      threshold = i;
    }
  }
  
  return threshold;
}

/**
 * Apply Otsu thresholding
 * @param {ImageData} imageData - Grayscale image data
 * @returns {ImageData} Thresholded image
 */
export function otsuThresholding(imageData) {
  const threshold = otsuThreshold(imageData);
  const data = imageData.data;
  const width = imageData.width;
  const height = imageData.height;
  const output = new Uint8ClampedArray(width * height * 4);
  
  for (let i = 0; i < data.length; i += 4) {
    const gray = data[i];
    const value = gray > threshold ? 255 : 0;
    const idx = i;
    output[idx] = value;
    output[idx + 1] = value;
    output[idx + 2] = value;
    output[idx + 3] = 255;
  }
  
  return new ImageData(output, width, height);
}

/**
 * Apply adaptive thresholding
 * @param {ImageData} imageData - Grayscale image data
 * @param {number} blockSize - Block size for adaptive threshold
 * @param {number} C - Constant subtracted from mean
 * @returns {ImageData} Thresholded image
 */
export function adaptiveThreshold(imageData, blockSize = 11, C = 2) {
  const width = imageData.width;
  const height = imageData.height;
  const data = imageData.data;
  const output = new Uint8ClampedArray(width * height * 4);
  const radius = Math.floor(blockSize / 2);
  
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = (y * width + x) * 4;
      
      // Calculate local mean
      let sum = 0;
      let count = 0;
      
      for (let ky = -radius; ky <= radius; ky++) {
        for (let kx = -radius; kx <= radius; kx++) {
          const py = Math.max(0, Math.min(height - 1, y + ky));
          const px = Math.max(0, Math.min(width - 1, x + kx));
          const pIdx = (py * width + px) * 4;
          sum += data[pIdx];
          count++;
        }
      }
      
      const mean = sum / count;
      const value = data[idx] > (mean - C) ? 255 : 0;
      
      output[idx] = value;
      output[idx + 1] = value;
      output[idx + 2] = value;
      output[idx + 3] = 255;
    }
  }
  
  return new ImageData(output, width, height);
}

/**
 * Apply Canny edge detection
 * @param {ImageData} imageData - Input image data (grayscale)
 * @param {number} lowThreshold - Low threshold
 * @param {number} highThreshold - High threshold
 * @returns {ImageData} Edge-detected image
 */
export function cannyEdgeDetection(imageData, lowThreshold = 50, highThreshold = 150) {
  const width = imageData.width;
  const height = imageData.height;
  const data = imageData.data;
  const output = new Uint8ClampedArray(width * height * 4);
  
  // Convert to grayscale if needed and calculate gradients
  const gray = new Uint8Array(width * height);
  const gradients = new Float32Array(width * height);
  const directions = new Float32Array(width * height);
  
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = (y * width + x) * 4;
      gray[y * width + x] = data[idx] * 0.299 + data[idx + 1] * 0.587 + data[idx + 2] * 0.114;
    }
  }
  
  // Calculate gradients using Sobel operator
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const idx = y * width + x;
      
      // Sobel X
      const gx = -gray[(y - 1) * width + (x - 1)] + gray[(y - 1) * width + (x + 1)]
                - 2 * gray[y * width + (x - 1)] + 2 * gray[y * width + (x + 1)]
                - gray[(y + 1) * width + (x - 1)] + gray[(y + 1) * width + (x + 1)];
      
      // Sobel Y
      const gy = -gray[(y - 1) * width + (x - 1)] - 2 * gray[(y - 1) * width + x] - gray[(y - 1) * width + (x + 1)]
                + gray[(y + 1) * width + (x - 1)] + 2 * gray[(y + 1) * width + x] + gray[(y + 1) * width + (x + 1)];
      
      gradients[idx] = Math.sqrt(gx * gx + gy * gy);
      directions[idx] = Math.atan2(gy, gx);
    }
  }
  
  // Non-maximum suppression and thresholding
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const idx = (y * width + x) * 4;
      const gradIdx = y * width + x;
      const mag = gradients[gradIdx];
      
      let edge = 0;
      if (mag > highThreshold) {
        edge = 255;
      } else if (mag > lowThreshold) {
        const dir = directions[gradIdx];
        let neighbor1 = 0, neighbor2 = 0;
        
        if ((dir >= -Math.PI / 8 && dir < Math.PI / 8) || dir >= 7 * Math.PI / 8 || dir < -7 * Math.PI / 8) {
          neighbor1 = gradients[y * width + (x + 1)];
          neighbor2 = gradients[y * width + (x - 1)];
        } else if ((dir >= Math.PI / 8 && dir < 3 * Math.PI / 8) || (dir >= -7 * Math.PI / 8 && dir < -5 * Math.PI / 8)) {
          neighbor1 = gradients[(y - 1) * width + (x + 1)];
          neighbor2 = gradients[(y + 1) * width + (x - 1)];
        } else if ((dir >= 3 * Math.PI / 8 && dir < 5 * Math.PI / 8) || (dir >= -5 * Math.PI / 8 && dir < -3 * Math.PI / 8)) {
          neighbor1 = gradients[(y - 1) * width + x];
          neighbor2 = gradients[(y + 1) * width + x];
        } else {
          neighbor1 = gradients[(y - 1) * width + (x - 1)];
          neighbor2 = gradients[(y + 1) * width + (x + 1)];
        }
        
        if (mag > neighbor1 && mag > neighbor2) {
          edge = 255;
        }
      }
      
      output[idx] = edge;
      output[idx + 1] = edge;
      output[idx + 2] = edge;
      output[idx + 3] = 255;
    }
  }
  
  return new ImageData(output, width, height);
}

/**
 * Find contours (connected components) in binary image using flood fill
 * @param {ImageData} imageData - Binary image data
 * @returns {Array} Array of contours (each contour is array of {x, y} points)
 */
export function findContours(imageData) {
  const width = imageData.width;
  const height = imageData.height;
  const data = imageData.data;
  const visited = new Set();
  const contours = [];
  
  function getNeighbors(x, y) {
    return [
      { x: x + 1, y },
      { x: x - 1, y },
      { x, y: y + 1 },
      { x, y: y - 1 },
      { x: x + 1, y: y + 1 },
      { x: x - 1, y: y - 1 },
      { x: x + 1, y: y - 1 },
      { x: x - 1, y: y + 1 }
    ];
  }
  
  function isWhite(x, y) {
    if (x < 0 || x >= width || y < 0 || y >= height) return false;
    const idx = (y * width + x) * 4;
    return data[idx] > 128;
  }
  
  function traceContour(startX, startY) {
    const contour = [];
    const stack = [{ x: startX, y: startY }];
    
    while (stack.length > 0) {
      const { x, y } = stack.pop();
      const key = `${x},${y}`;
      
      if (visited.has(key) || !isWhite(x, y)) continue;
      
      visited.add(key);
      contour.push({ x, y });
      
      for (const neighbor of getNeighbors(x, y)) {
        const nKey = `${neighbor.x},${neighbor.y}`;
        if (!visited.has(nKey) && isWhite(neighbor.x, neighbor.y)) {
          stack.push(neighbor);
        }
      }
    }
    
    return contour.length > 20 ? contour : null; // Filter very small contours
  }
  
  // Find all contours
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const key = `${x},${y}`;
      if (!visited.has(key) && isWhite(x, y)) {
        const contour = traceContour(x, y);
        if (contour) contours.push(contour);
      }
    }
  }
  
  return contours;
}

/**
 * Get bounding rectangle for a contour
 * @param {Array} contour - Array of {x, y} points
 * @returns {{x: number, y: number, width: number, height: number}} Bounding box
 */
export function getBoundingRect(contour) {
  if (contour.length === 0) return null;
  
  let minX = contour[0].x, maxX = contour[0].x;
  let minY = contour[0].y, maxY = contour[0].y;
  
  for (const point of contour) {
    if (point.x < minX) minX = point.x;
    if (point.x > maxX) maxX = point.x;
    if (point.y < minY) minY = point.y;
    if (point.y > maxY) maxY = point.y;
  }
  
  return {
    x: minX,
    y: minY,
    width: maxX - minX,
    height: maxY - minY
  };
}

/**
 * Check if contour is roughly rectangular (license plates are rectangular)
 * @param {Array} contour - Array of {x, y} points
 * @param {Object} rect - Bounding rectangle
 * @returns {number} Rectangularity score (0-1, higher is more rectangular)
 */
export function calculateRectangularity(contour, rect) {
  if (contour.length < 4 || rect.width === 0 || rect.height === 0) return 0;
  
  // Calculate how much of the bounding box is filled by the contour
  const rectArea = rect.width * rect.height;
  const contourArea = contour.length; // Approximation
  
  // Check if contour points form roughly a rectangle
  // Count points near the edges
  let edgePoints = 0;
  const threshold = Math.min(rect.width, rect.height) * 0.1;
  
  for (const point of contour) {
    const distToLeft = point.x - rect.x;
    const distToRight = (rect.x + rect.width) - point.x;
    const distToTop = point.y - rect.y;
    const distToBottom = (rect.y + rect.height) - point.y;
    
    if (distToLeft < threshold || distToRight < threshold || 
        distToTop < threshold || distToBottom < threshold) {
      edgePoints++;
    }
  }
  
  const edgeRatio = edgePoints / contour.length;
  const fillRatio = Math.min(1, contourArea / rectArea);
  
  return (edgeRatio * 0.6 + fillRatio * 0.4);
}

/**
 * Apply morphological operations (dilate/erode)
 * @param {ImageData} imageData - Binary image data
 * @param {string} operation - 'dilate' or 'erode'
 * @param {number} kernelSize - Kernel size
 * @returns {ImageData} Processed image
 */
export function morphologicalOperation(imageData, operation = 'dilate', kernelSize = 3) {
  const width = imageData.width;
  const height = imageData.height;
  const data = imageData.data;
  const output = new Uint8ClampedArray(data.length);
  const radius = Math.floor(kernelSize / 2);
  
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = (y * width + x) * 4;
      let result = operation === 'dilate' ? 0 : 255;
      
      for (let ky = -radius; ky <= radius; ky++) {
        for (let kx = -radius; kx <= radius; kx++) {
          const py = Math.max(0, Math.min(height - 1, y + ky));
          const px = Math.max(0, Math.min(width - 1, x + kx));
          const pIdx = (py * width + px) * 4;
          const value = data[pIdx];
          
          if (operation === 'dilate') {
            result = Math.max(result, value);
          } else {
            result = Math.min(result, value);
          }
        }
      }
      
      output[idx] = result;
      output[idx + 1] = result;
      output[idx + 2] = result;
      output[idx + 3] = 255;
    }
  }
  
  return new ImageData(output, width, height);
}
