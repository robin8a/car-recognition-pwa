/**
 * Color detection service - extracts predominant color from segmented car
 */

/**
 * Convert RGB to HSV
 * @param {number} r - Red (0-255)
 * @param {number} g - Green (0-255)
 * @param {number} b - Blue (0-255)
 * @returns {{h: number, s: number, v: number}} HSV values
 */
function rgbToHsv(r, g, b) {
  r /= 255;
  g /= 255;
  b /= 255;

  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  const diff = max - min;

  let h = 0;
  if (diff !== 0) {
    if (max === r) {
      h = ((g - b) / diff) % 6;
    } else if (max === g) {
      h = (b - r) / diff + 2;
    } else {
      h = (r - g) / diff + 4;
    }
  }
  h = Math.round(h * 60);
  if (h < 0) h += 360;

  const s = max === 0 ? 0 : Math.round((diff / max) * 100);
  const v = Math.round(max * 100);

  return { h, s, v };
}

/**
 * Convert HSV to color name
 * @param {number} h - Hue (0-360)
 * @param {number} s - Saturation (0-100)
 * @param {number} v - Value (0-100)
 * @returns {string} Color name
 */
function hsvToColorName(h, s, v) {
  // Low saturation = grayscale
  if (s < 20) {
    if (v < 30) return 'Black';
    if (v > 80) return 'White';
    return 'Gray';
  }

  // Low value = dark colors
  if (v < 30) return 'Black';

  // Map hue to color names
  if (h < 15 || h >= 345) return 'Red';
  if (h >= 15 && h < 45) return 'Orange';
  if (h >= 45 && h < 75) return 'Yellow';
  if (h >= 75 && h < 165) return 'Green';
  if (h >= 165 && h < 195) return 'Cyan';
  if (h >= 195 && h < 255) return 'Blue';
  if (h >= 255 && h < 285) return 'Purple';
  if (h >= 285 && h < 345) return 'Pink';

  return 'Unknown';
}

/**
 * Extract predominant color from segmented car image
 * Uses the original image and segmentation map to extract only car pixels
 * @param {HTMLImageElement|HTMLCanvasElement} originalImage - Original car image
 * @param {Uint8Array} segmentationMap - Segmentation map from DeepLab
 * @param {number} width - Image width
 * @param {number} height - Image height
 * @param {number} segWidth - Segmentation map width
 * @param {number} segHeight - Segmentation map height
 * @param {number|null} carClassIndex - Class index for car/vehicle, or null to use entire image
 * @param {boolean} useEntireImage - If true, use entire image instead of segmentation
 * @returns {{name: string, hex: string, rgb: {r: number, g: number, b: number}, hsv: {h: number, s: number, v: number}}} Predominant color
 */
export function detectPredominantColor(originalImage, segmentationMap, width, height, segWidth, segHeight, carClassIndex, useEntireImage = false) {
  // Create a temporary canvas to get image data from original image
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(originalImage, 0, 0);
  
  const imageData = ctx.getImageData(0, 0, width, height);
  const data = imageData.data;
  
  // Collect all car pixels from original image using segmentation map
  const carPixels = [];
  
  if (useEntireImage || carClassIndex === null) {
    // Fallback: use entire image, but exclude edges and very dark/light areas
    console.log('Color detection: Using entire image (segmentation fallback)');
    for (let y = Math.floor(height * 0.1); y < Math.floor(height * 0.9); y++) {
      for (let x = Math.floor(width * 0.1); x < Math.floor(width * 0.9); x++) {
        const pixelIndex = (y * width + x) * 4;
        const r = data[pixelIndex];
        const g = data[pixelIndex + 1];
        const b = data[pixelIndex + 2];
        const brightness = (r + g + b) / 3;
        
        // Filter out very dark (shadows) and very light (highlights, license plates) pixels
        if (brightness > 30 && brightness < 240) {
          carPixels.push({ r, g, b });
        }
      }
    }
  } else {
    // Scale factors to map image coordinates to segmentation map coordinates
    const scaleX = segWidth / width;
    const scaleY = segHeight / height;
    
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const segX = Math.floor(x * scaleX);
        const segY = Math.floor(y * scaleY);
        const segIndex = segY * segWidth + segX;
        const pixelIndex = (y * width + x) * 4;
        
        // Check if this pixel belongs to the car
        if (segIndex < segmentationMap.length && segmentationMap[segIndex] === carClassIndex) {
          // Skip very dark or very light pixels (likely shadows, highlights, or license plates)
          const r = data[pixelIndex];
          const g = data[pixelIndex + 1];
          const b = data[pixelIndex + 2];
          const brightness = (r + g + b) / 3;
          
          // Filter out very dark (shadows) and very light (highlights, license plates) pixels
          if (brightness > 30 && brightness < 240) {
            carPixels.push({ r, g, b });
          }
        }
      }
    }
  }

  console.log(`Color detection: Found ${carPixels.length} car pixels after filtering (class index: ${carClassIndex})`);

  if (carPixels.length === 0) {
    // Final fallback: use entire image without brightness filter
    console.log('Color detection: Final fallback - using entire image without filter');
    const startY = Math.floor(height * 0.1);
    const endY = Math.floor(height * 0.9);
    const startX = Math.floor(width * 0.1);
    const endX = Math.floor(width * 0.9);
    
    for (let y = startY; y < endY; y++) {
      for (let x = startX; x < endX; x++) {
        const pixelIndex = (y * width + x) * 4;
        carPixels.push({
          r: data[pixelIndex],
          g: data[pixelIndex + 1],
          b: data[pixelIndex + 2]
        });
      }
    }
    console.log(`Color detection: Found ${carPixels.length} pixels in final fallback`);
  }

  if (carPixels.length === 0) {
    console.warn('Color detection: No pixels found!');
    return {
      name: 'Unknown',
      hex: '#000000',
      rgb: { r: 0, g: 0, b: 0 },
      hsv: { h: 0, s: 0, v: 0 }
    };
  }

  // Calculate average color
  let sumR = 0, sumG = 0, sumB = 0;
  for (const pixel of carPixels) {
    sumR += pixel.r;
    sumG += pixel.g;
    sumB += pixel.b;
  }

  const avgR = Math.round(sumR / carPixels.length);
  const avgG = Math.round(sumG / carPixels.length);
  const avgB = Math.round(sumB / carPixels.length);

  console.log(`Color detection: Average RGB: (${avgR}, ${avgG}, ${avgB})`);

  // Convert to HSV for color name
  const hsv = rgbToHsv(avgR, avgG, avgB);
  const colorName = hsvToColorName(hsv.h, hsv.s, hsv.v);

  console.log(`Color detection: HSV: (${hsv.h}, ${hsv.s}, ${hsv.v}), Name: ${colorName}`);

  // Convert to hex
  const toHex = (n) => {
    const hex = n.toString(16);
    return hex.length === 1 ? '0' + hex : hex;
  };
  const hex = `#${toHex(avgR)}${toHex(avgG)}${toHex(avgB)}`;

  return {
    name: colorName,
    hex,
    rgb: { r: avgR, g: avgG, b: avgB },
    hsv
  };
}
