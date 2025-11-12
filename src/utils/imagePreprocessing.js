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

