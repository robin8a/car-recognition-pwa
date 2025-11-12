/**
 * Image preprocessing utilities for ML models and OCR
 */

/**
 * Resize image to target dimensions
 * @param {HTMLImageElement|HTMLCanvasElement} image - Source image
 * @param {number} width - Target width
 * @param {number} height - Target height
 * @returns {HTMLCanvasElement} Canvas with resized image
 */
export function resizeImage(image, width, height) {
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  canvas.width = width;
  canvas.height = height;
  ctx.drawImage(image, 0, 0, width, height);
  return canvas;
}

/**
 * Enhance image contrast for OCR
 * @param {HTMLCanvasElement|HTMLImageElement} image - Source image
 * @returns {HTMLCanvasElement} Canvas with enhanced contrast
 */
export function enhanceContrast(image) {
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  canvas.width = image.width || image.naturalWidth;
  canvas.height = image.height || image.naturalHeight;
  ctx.drawImage(image, 0, 0);
  
  const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const data = imageData.data;
  
  // Apply contrast enhancement
  const factor = 1.5;
  const intercept = 128 * (1 - factor);
  
  for (let i = 0; i < data.length; i += 4) {
    data[i] = Math.min(255, Math.max(0, data[i] * factor + intercept));     // R
    data[i + 1] = Math.min(255, Math.max(0, data[i + 1] * factor + intercept)); // G
    data[i + 2] = Math.min(255, Math.max(0, data[i + 2] * factor + intercept)); // B
  }
  
  ctx.putImageData(imageData, 0, 0);
  return canvas;
}

/**
 * Apply adaptive thresholding for better OCR
 * @param {HTMLCanvasElement|HTMLImageElement} image - Source image (should be grayscale)
 * @returns {HTMLCanvasElement} Thresholded canvas
 */
export function applyThreshold(image) {
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  canvas.width = image.width || image.naturalWidth;
  canvas.height = image.height || image.naturalHeight;
  ctx.drawImage(image, 0, 0);
  
  const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const data = imageData.data;
  
  // Calculate average brightness
  let sum = 0;
  for (let i = 0; i < data.length; i += 4) {
    sum += data[i]; // Use red channel (should be same as green/blue for grayscale)
  }
  const avgBrightness = sum / (data.length / 4);
  const threshold = avgBrightness;
  
  // Apply binary threshold
  for (let i = 0; i < data.length; i += 4) {
    const gray = data[i];
    const value = gray > threshold ? 255 : 0;
    data[i] = value;     // R
    data[i + 1] = value; // G
    data[i + 2] = value; // B
  }
  
  ctx.putImageData(imageData, 0, 0);
  return canvas;
}

/**
 * Convert image to grayscale
 * @param {HTMLCanvasElement|HTMLImageElement} image - Source image
 * @returns {HTMLCanvasElement} Grayscale canvas
 */
export function toGrayscale(image) {
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  canvas.width = image.width || image.naturalWidth;
  canvas.height = image.height || image.naturalHeight;
  ctx.drawImage(image, 0, 0);
  
  const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const data = imageData.data;
  
  for (let i = 0; i < data.length; i += 4) {
    const gray = data[i] * 0.299 + data[i + 1] * 0.587 + data[i + 2] * 0.114;
    data[i] = gray;     // R
    data[i + 1] = gray; // G
    data[i + 2] = gray; // B
  }
  
  ctx.putImageData(imageData, 0, 0);
  return canvas;
}

/**
 * Calculate contrast score for a region (license plates have high contrast)
 * @param {ImageData} imageData - Image data
 * @param {number} x - Start x
 * @param {number} y - Start y
 * @param {number} width - Region width
 * @param {number} height - Region height
 * @param {number} imgWidth - Full image width
 * @returns {number} Contrast score (higher = more contrast)
 */
export function calculateContrastScore(imageData, x, y, width, height, imgWidth) {
  const data = imageData.data;
  const pixels = [];
  
  for (let py = y; py < y + height && py < imageData.height; py++) {
    for (let px = x; px < x + width && px < imageData.width; px++) {
      const idx = (py * imgWidth + px) * 4;
      const gray = data[idx] * 0.299 + data[idx + 1] * 0.587 + data[idx + 2] * 0.114;
      pixels.push(gray);
    }
  }
  
  if (pixels.length === 0) return 0;
  
  // Calculate standard deviation (measure of contrast)
  const mean = pixels.reduce((a, b) => a + b, 0) / pixels.length;
  const variance = pixels.reduce((sum, val) => sum + Math.pow(val - mean, 2), 0) / pixels.length;
  const stdDev = Math.sqrt(variance);
  
  return stdDev;
}

/**
 * Find high-contrast rectangular regions (likely license plates)
 * @param {HTMLCanvasElement|HTMLImageElement} image - Source image
 * @param {number} searchX - Start x for search
 * @param {number} searchY - Start y for search
 * @param {number} searchWidth - Search width
 * @param {number} searchHeight - Search height
 * @param {number} minWidth - Minimum plate width
 * @param {number} maxWidth - Maximum plate width
 * @param {number} minHeight - Minimum plate height
 * @param {number} maxHeight - Maximum plate height
 * @returns {Array<{x: number, y: number, width: number, height: number, score: number}>} Candidate regions
 */
export function findHighContrastRegions(image, searchX, searchY, searchWidth, searchHeight, minWidth = 50, maxWidth = 300, minHeight = 20, maxHeight = 100) {
  const canvas = document.createElement('canvas');
  canvas.width = image.width || image.naturalWidth;
  canvas.height = image.height || image.naturalHeight;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(image, 0, 0);
  
  const grayscale = toGrayscale(canvas);
  const imageData = ctx.getImageData(0, 0, grayscale.width, grayscale.height);
  
  const candidates = [];
  const stepSize = 10; // Step size for sliding window
  const aspectRatioRange = [2.0, 5.0]; // License plates are typically 2-5x wider than tall
  
  // Slide window through search region
  for (let y = searchY; y < searchY + searchHeight - minHeight; y += stepSize) {
    for (let x = searchX; x < searchX + searchWidth - minWidth; x += stepSize) {
      // Try different sizes
      for (let w = minWidth; w <= Math.min(maxWidth, searchX + searchWidth - x); w += 20) {
        for (let h = minHeight; h <= Math.min(maxHeight, searchY + searchHeight - y); h += 10) {
          const aspectRatio = w / h;
          
          // Check if aspect ratio is reasonable for license plate
          if (aspectRatio >= aspectRatioRange[0] && aspectRatio <= aspectRatioRange[1]) {
            const contrast = calculateContrastScore(imageData, x, y, w, h, canvas.width);
            candidates.push({ x, y, width: w, height: h, score: contrast });
          }
        }
      }
    }
  }
  
  // Sort by contrast score and return top candidates
  candidates.sort((a, b) => b.score - a.score);
  return candidates.slice(0, 10); // Return top 10 candidates
}

/**
 * Upscale image if it's too small (for better OCR)
 * @param {HTMLImageElement|HTMLCanvasElement} image - Source image
 * @param {number} minWidth - Minimum width
 * @param {number} minHeight - Minimum height
 * @returns {HTMLCanvasElement} Upscaled canvas
 */
export function upscaleIfNeeded(image, minWidth = 200, minHeight = 50) {
  const currentWidth = image.width || image.naturalWidth;
  const currentHeight = image.height || image.naturalHeight;
  
  if (currentWidth >= minWidth && currentHeight >= minHeight) {
    // Already large enough, just convert to canvas
    const canvas = document.createElement('canvas');
    canvas.width = currentWidth;
    canvas.height = currentHeight;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(image, 0, 0);
    return canvas;
  }
  
  // Calculate scale factor
  const scaleX = minWidth / currentWidth;
  const scaleY = minHeight / currentHeight;
  const scale = Math.max(scaleX, scaleY, 2); // At least 2x upscale
  
  const newWidth = Math.floor(currentWidth * scale);
  const newHeight = Math.floor(currentHeight * scale);
  
  return resizeImage(image, newWidth, newHeight);
}

/**
 * Crop image to specified region
 * @param {HTMLImageElement|HTMLCanvasElement} image - Source image
 * @param {number} x - X coordinate
 * @param {number} y - Y coordinate
 * @param {number} width - Crop width
 * @param {number} height - Crop height
 * @returns {HTMLCanvasElement} Cropped canvas
 */
export function cropImage(image, x, y, width, height) {
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  canvas.width = width;
  canvas.height = height;
  ctx.drawImage(image, x, y, width, height, 0, 0, width, height);
  return canvas;
}

/**
 * Load image from file or URL
 * @param {File|string} source - File object or URL string
 * @returns {Promise<HTMLImageElement>} Loaded image
 */
export function loadImage(source) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    
    if (source instanceof File) {
      const reader = new FileReader();
      reader.onload = (e) => {
        img.onload = () => resolve(img);
        img.onerror = reject;
        img.src = e.target.result;
      };
      reader.onerror = reject;
      reader.readAsDataURL(source);
    } else {
      img.onload = () => resolve(img);
      img.onerror = reject;
      img.src = source;
    }
  });
}
