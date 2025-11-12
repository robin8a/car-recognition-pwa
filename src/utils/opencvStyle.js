/**
 * OpenCV-style image processing utilities
 * Based on license plate recognition techniques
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
  
  // Simple box blur approximation (faster than true Gaussian)
  const radius = Math.floor(kernelSize / 2);
  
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
      data[idx] = sumR / count;
      data[idx + 1] = sumG / count;
      data[idx + 2] = sumB / count;
    }
  }
  
  return new ImageData(data, width, height);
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
        // Check neighbors for edge continuation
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
 * Find contours (connected components) in binary image
 * @param {ImageData} imageData - Binary image data
 * @returns {Array} Array of contours (each contour is array of {x, y} points)
 */
export function findContours(imageData) {
  const width = imageData.width;
  const height = imageData.height;
  const data = imageData.data;
  const visited = new Set();
  const contours = [];
  
  // Simple contour finding using 4-connectivity
  function getNeighbors(x, y) {
    return [
      { x: x + 1, y },
      { x: x - 1, y },
      { x, y: y + 1 },
      { x, y: y - 1 }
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
    
    return contour.length > 10 ? contour : null; // Filter small contours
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
 * Apply morphological operations (dilation/erosion)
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
          const py = y + ky;
          const px = x + kx;
          
          if (py >= 0 && py < height && px >= 0 && px < width) {
            const pIdx = (py * width + px) * 4;
            const value = data[pIdx];
            
            if (operation === 'dilate') {
              result = Math.max(result, value);
            } else {
              result = Math.min(result, value);
            }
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
          const py = y + ky;
          const px = x + kx;
          
          if (py >= 0 && py < height && px >= 0 && px < width) {
            const pIdx = (py * width + px) * 4;
            sum += data[pIdx];
            count++;
          }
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

