# Car Recognition PWA

A Progressive Web App (PWA) that processes uploaded car images to:
- **Classify car brand** using MobileNet (TensorFlow.js)
- **Detect predominant color** via car segmentation using DeepLab
- **Recognize license plate** using Tesseract.js OCR

All processing runs locally in the browser - no external API calls required.

## Features

- 🚗 Car brand classification with confidence scores
- 🎨 Predominant color detection from segmented car region
- 🔢 License plate OCR recognition
- 📱 Progressive Web App (PWA) - installable and works offline
- 🎯 All models run locally in the browser
- 💻 Responsive design for mobile and desktop

## Tech Stack

- **React** - UI framework
- **Vite** - Build tool and dev server
- **TensorFlow.js** - Machine learning in the browser
  - MobileNet - Car classification
  - DeepLab - Car segmentation
  - COCO-SSD - Object detection for license plate region
- **Tesseract.js** - OCR for license plate text recognition
- **react-dropzone** - Drag-and-drop image upload
- **vite-plugin-pwa** - PWA support

## Getting Started

### Prerequisites

- Node.js 18+ and npm

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd car-recognition-pwa
```

2. Install dependencies:
```bash
npm install
```

3. Start the development server:
```bash
npm run dev
```

4. Open your browser and navigate to the URL shown in the terminal (typically `http://localhost:5173`)

### Building for Production

```bash
npm run build
```

The built files will be in the `dist` directory.

### Preview Production Build

```bash
npm run preview
```

## Usage

1. **Upload an image**: Drag and drop a car image or click to select one
2. **Wait for processing**: The app will:
   - Classify the car brand
   - Segment the car from the background
   - Detect the predominant color
   - Recognize the license plate text
3. **View results**: See all detected information displayed in organized cards

## How It Works

### Car Classification
Uses MobileNet v2 to classify the uploaded image. Filters results for vehicle-related classes and displays the top 3 predictions with confidence scores.

### Color Detection
1. Uses DeepLab segmentation model to isolate the car from the background
2. Extracts pixels from the segmented car region
3. Calculates the average color and converts to HSV color space
4. Maps the HSV values to a color name (Red, Blue, White, etc.)

### License Plate Recognition
1. Uses COCO-SSD to detect vehicle regions
2. Estimates license plate location (typically bottom center of vehicle)
3. Crops the license plate region
4. Preprocesses the image (grayscale, contrast enhancement)
5. Runs Tesseract.js OCR to extract text
6. Cleans and formats the recognized text

## Model Loading

Models are lazy-loaded on first use to reduce initial bundle size. They are cached by the service worker for offline use and faster subsequent loads.

## Browser Compatibility

- Chrome/Edge (recommended)
- Firefox
- Safari
- Mobile browsers (iOS Safari, Chrome Mobile)

Note: TensorFlow.js and Tesseract.js require modern browser features. Some older browsers may not be supported.

## Performance Notes

- First-time model loading may take 10-30 seconds depending on connection speed
- Processing time varies by image size and device performance
- Models are cached after first load for faster subsequent use
- Large images are automatically processed but may take longer

## Limitations

- **Car Classification**: MobileNet is a general-purpose model, not specifically trained on car brands. For better accuracy, a custom model trained on the Kaggle car brand dataset would be needed.
- **License Plate Detection**: COCO-SSD doesn't directly detect license plates, so the app uses heuristics to estimate plate location. Accuracy depends on image quality and plate visibility.
- **OCR Accuracy**: Tesseract.js accuracy depends on image quality, contrast, and text clarity. Preprocessing helps but may not work perfectly for all images.

## Future Improvements

- Train custom car brand classification model from Kaggle dataset
- Use specialized license plate detection model (YOLO-based)
- Add support for multiple license plates
- Improve color detection with better segmentation
- Add image enhancement options
- Support for video input

## License

MIT

## Acknowledgments

- TensorFlow.js team for browser-based ML
- Tesseract.js for OCR capabilities
- Kaggle car brand classification dataset
