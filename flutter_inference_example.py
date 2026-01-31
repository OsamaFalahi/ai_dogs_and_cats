import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as transforms
import json

class DogCatClassifier:
    def __init__(self, model_path):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load the traced model for Flutter compatibility
        try:
            self.model = torch.jit.load(model_path, map_location=self.device)
            self.model.eval()
            print("Loaded traced model successfully")
        except:
            # Fallback to regular model loading
            self.model = torch.load(model_path, map_location=self.device)
            self.model.eval()
            print("Loaded regular model successfully")
        
        # Define the same transforms as training
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        self.classes = ['dog', 'cat']
    
    def preprocess_image(self, image_path):
        """Preprocess image for model input"""
        image = Image.open(image_path).convert('RGB')
        tensor = self.transform(image).unsqueeze(0)  # Add batch dimension
        return tensor.to(self.device)
    
    def predict(self, image_path):
        """Make prediction on a single image"""
        # Preprocess
        input_tensor = self.preprocess_image(image_path)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = F.softmax(outputs, dim=1)
            confidence, predicted_class = torch.max(probabilities, 1)
        
        # Convert to readable format
        predicted_label = self.classes[predicted_class.item()]
        confidence_score = confidence.item()
        
        return {
            'predicted_class': predicted_label,
            'confidence': confidence_score,
            'probabilities': {
                'dog': probabilities[0][0].item(),
                'cat': probabilities[0][1].item()
            }
        }

# Example usage
if __name__ == "__main__":
    # Initialize classifier
    classifier = DogCatClassifier("./dog_cat_classifier.pt")
    
    # Test on an image (replace with actual image path)
    try:
        result = classifier.predict("./data/test/dog/dog.1.jpg")
        print("Prediction Result:")
        print(json.dumps(result, indent=2))
    except Exception as e:
        print(f"Error during prediction: {e}")
        print("Make sure to provide a valid image path")
