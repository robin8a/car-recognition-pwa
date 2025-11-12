/**
 * Car classification service using MobileNet
 */
import * as mobilenet from '@tensorflow-models/mobilenet';
import * as tf from '@tensorflow/tfjs';

let model = null;

/**
 * Load MobileNet model (lazy loading)
 * @returns {Promise<mobilenet.MobileNet>} Loaded model
 */
async function loadModel() {
  if (!model) {
    console.log('Loading MobileNet model...');
    model = await mobilenet.load({
      version: 2,
      alpha: 1.0,
    });
    console.log('MobileNet model loaded');
  }
  return model;
}

/**
 * Classify car image and filter for vehicle-related predictions
 * @param {HTMLImageElement|HTMLCanvasElement} image - Car image
 * @returns {Promise<Array<{className: string, probability: number}>>} Top predictions
 */
export async function classifyCar(image) {
  try {
    const loadedModel = await loadModel();
    
    // MobileNet expects ImageData or HTMLImageElement
    const predictions = await loadedModel.classify(image, 10);
    
    // Filter for vehicle-related classes
    const vehicleKeywords = [
      'car', 'automobile', 'vehicle', 'truck', 'bus', 'van', 
      'suv', 'sedan', 'convertible', 'coupe', 'wagon', 'hatchback',
      'limousine', 'jeep', 'pickup', 'taxi', 'ambulance', 'fire engine',
      'sports car', 'racer', 'model t', 'minivan', 'police van'
    ];
    
    const vehiclePredictions = predictions.filter(pred => 
      vehicleKeywords.some(keyword => 
        pred.className.toLowerCase().includes(keyword)
      )
    );
    
    // If we have vehicle predictions, return top 3, otherwise return all top 3
    const results = vehiclePredictions.length > 0 
      ? vehiclePredictions.slice(0, 3)
      : predictions.slice(0, 3);
    
    return results.map(pred => ({
      className: pred.className,
      probability: pred.probability
    }));
  } catch (error) {
    console.error('Error classifying car:', error);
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

