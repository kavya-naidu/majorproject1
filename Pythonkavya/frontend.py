from flask import Flask, render_template, request, jsonify
import os
import uuid
import numpy as np
from PIL import Image
import pickle
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction import image
import cv2
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__, template_folder='template', static_folder='static')
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Calorie database (per 100g)
calorie_db = {
    'apple': 52, 'banana': 89, 'orange': 47, 'strawberry': 32, 'grape': 69,
    'watermelon': 30, 'pineapple': 50, 'mango': 60, 'kiwi': 61, 'pear': 57,
    'peach': 39, 'plum': 46, 'cherry': 50, 'lemon': 29, 'avocado': 160,
    'pomegranate': 83, 'blueberry': 57, 'raspberry': 52, 'blackberry': 43
}

# Average fruit weights (in grams)
fruit_weights = {
    'apple': 182, 'banana': 118, 'orange': 131, 'strawberry': 12, 'grape': 5,
    'watermelon': 4500, 'pineapple': 905, 'mango': 200, 'kiwi': 75, 'pear': 178,
    'peach': 150, 'plum': 66, 'cherry': 8, 'lemon': 58, 'avocado': 200,
    'pomegranate': 282, 'blueberry': 1, 'raspberry': 4, 'blackberry': 5
}

# Fruit classes for classification
FRUIT_CLASSES = [
    'apple', 'banana', 'orange', 'strawberry', 'grape',
    'watermelon', 'pineapple', 'mango', 'kiwi', 'pear',
    'peach', 'plum', 'cherry', 'lemon', 'avocado',
    'pomegranate', 'blueberry', 'raspberry', 'blackberry'
]

class FruitClassifier:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.is_trained = False
        self.initialize_model()
    
    def initialize_model(self):
        """Initialize the classification model"""
        try:
            print("Initializing fruit classifier...")
            # Try to load pre-trained model
            if os.path.exists('fruit_classifier_model.pkl'):
                print("Found pre-trained model, loading...")
                self.model = joblib.load('fruit_classifier_model.pkl')
                self.is_trained = True
                print("Loaded pre-trained fruit classifier model successfully")
            else:
                print("No pre-trained model found, creating new model...")
                # Create and train a new model
                self.train_model()
        except Exception as e:
            print(f"Error loading model: {e}")
            import traceback
            traceback.print_exc()
            self.create_fallback_model()
    
    def create_fallback_model(self):
        """Create a simple fallback model"""
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.is_trained = False
        print("Created fallback classification model")
    
    def extract_features(self, image_path):
        """Extract features from fruit image - simplified to match training data"""
        try:
            # Load and preprocess image
            img = cv2.imread(image_path)
            if img is None:
                return None
            
            # Resize to standard size
            img = cv2.resize(img, (64, 64))
            
            # Convert to different color spaces
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            features = []
            
            # Simplified color features (mean and std for RGB and HSV only)
            for color_space in [rgb, hsv]:
                for channel in range(3):
                    features.extend([
                        np.mean(color_space[:, :, channel]),
                        np.std(color_space[:, :, channel])
                    ])
            
            # Texture features using Local Binary Patterns
            lbp = self.compute_lbp(gray)
            features.extend([
                np.mean(lbp), np.std(lbp)
            ])
            
            # Shape features
            contours, _ = cv2.findContours(gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                area = cv2.contourArea(largest_contour)
                perimeter = cv2.arcLength(largest_contour, True)
                circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
                features.extend([area, perimeter, circularity])
            else:
                features.extend([0, 0, 0])
            
            # Edge features
            edges = cv2.Canny(gray, 50, 150)
            edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
            features.append(edge_density)
            
            # Ensure we have exactly 17 features
            features = features[:17]
            if len(features) < 17:
                features.extend([0] * (17 - len(features)))
            
            return np.array(features)
            
        except Exception as e:
            print(f"Error extracting features: {e}")
            return None
    
    def compute_lbp(self, gray_img):
        """Compute Local Binary Pattern for texture analysis"""
        try:
            lbp = np.zeros_like(gray_img)
            for i in range(1, gray_img.shape[0] - 1):
                for j in range(1, gray_img.shape[1] - 1):
                    center = gray_img[i, j]
                    code = 0
                    code |= (gray_img[i-1, j-1] > center) << 7
                    code |= (gray_img[i-1, j] > center) << 6
                    code |= (gray_img[i-1, j+1] > center) << 5
                    code |= (gray_img[i, j+1] > center) << 4
                    code |= (gray_img[i+1, j+1] > center) << 3
                    code |= (gray_img[i+1, j] > center) << 2
                    code |= (gray_img[i+1, j-1] > center) << 1
                    code |= (gray_img[i, j-1] > center) << 0
                    lbp[i, j] = code
            return lbp
        except:
            return np.zeros_like(gray_img)
    
    def train_model(self):
        """Train the classification model with synthetic data"""
        try:
            print("Training fruit classification model...")
            
            # Generate synthetic training data based on known fruit characteristics
            X_train = []
            y_train = []
            
            # Generate samples for each fruit class
            for fruit_class in FRUIT_CLASSES:
                for _ in range(50):  # 50 samples per class
                    features = self.generate_synthetic_features(fruit_class)
                    X_train.append(features)
                    y_train.append(fruit_class)
            
            X_train = np.array(X_train)
            y_train = np.array(y_train)
            
            # Train the model
            self.model = RandomForestClassifier(n_estimators=100, random_state=42)
            self.model.fit(X_train, y_train)
            
            # Save the trained model
            joblib.dump(self.model, 'fruit_classifier_model.pkl')
            self.is_trained = True
            print("Model trained and saved successfully!")
            
        except Exception as e:
            print(f"Error training model: {e}")
            self.create_fallback_model()
    
    def generate_synthetic_features(self, fruit_class):
        """Generate synthetic features for training based on fruit characteristics"""
        features = []
        
        # More realistic color characteristics for each fruit (RGB + HSV = 6 features)
        if fruit_class == 'apple':
            base_features = [180, 50, 50, 0, 200, 180]  # Red dominant
        elif fruit_class == 'banana':
            base_features = [220, 200, 80, 30, 180, 220]  # Yellow dominant
        elif fruit_class == 'orange':
            base_features = [255, 140, 0, 20, 255, 255]  # Orange dominant
        elif fruit_class == 'strawberry':
            base_features = [200, 30, 30, 0, 200, 200]  # Red dominant
        elif fruit_class == 'grape':
            base_features = [100, 20, 120, 280, 200, 120]  # Purple dominant
        elif fruit_class == 'watermelon':
            base_features = [50, 150, 50, 120, 200, 150]  # Green dominant
        elif fruit_class == 'pineapple':
            base_features = [255, 200, 0, 40, 255, 255]  # Yellow dominant
        elif fruit_class == 'mango':
            base_features = [255, 165, 0, 25, 255, 255]  # Orange dominant
        elif fruit_class == 'kiwi':
            base_features = [100, 150, 50, 80, 200, 150]  # Green dominant
        elif fruit_class == 'pear':
            base_features = [150, 200, 100, 60, 150, 200]  # Green dominant
        elif fruit_class == 'peach':
            base_features = [255, 180, 100, 15, 200, 255]  # Peach dominant
        elif fruit_class == 'plum':
            base_features = [120, 50, 150, 300, 200, 150]  # Purple dominant
        elif fruit_class == 'cherry':
            base_features = [200, 20, 20, 0, 200, 200]  # Red dominant
        elif fruit_class == 'lemon':
            base_features = [255, 255, 0, 50, 255, 255]  # Yellow dominant
        elif fruit_class == 'avocado':
            base_features = [50, 100, 50, 120, 200, 100]  # Dark green dominant
        elif fruit_class == 'pomegranate':
            base_features = [180, 20, 20, 0, 200, 180]  # Red dominant
        elif fruit_class == 'blueberry':
            base_features = [50, 50, 150, 240, 200, 150]  # Blue dominant
        elif fruit_class == 'raspberry':
            base_features = [200, 50, 100, 330, 200, 200]  # Red dominant
        elif fruit_class == 'blackberry':
            base_features = [50, 30, 80, 300, 150, 80]  # Black dominant
        else:
            base_features = [128, 128, 128, 0, 128, 128]  # Default gray
        
        # Add realistic noise variation
        for i, feature in enumerate(base_features):
            if i < 3:  # RGB values
                noise = np.random.normal(0, 20)
            else:  # HSV values
                noise = np.random.normal(0, 15)
            features.append(max(0, min(255, feature + noise)))
        
        # Add texture features (2 features) - more realistic ranges
        features.extend([
            np.random.uniform(0.2, 0.8),  # LBP mean
            np.random.uniform(0.05, 0.4),  # LBP std
        ])
        
        # Add shape features (3 features) - more realistic ranges
        features.extend([
            np.random.uniform(2000, 8000),  # Area
            np.random.uniform(300, 600),   # Perimeter
            np.random.uniform(0.4, 0.9),  # Circularity
        ])
        
        # Add edge features (1 feature) - more realistic range
        features.append(np.random.uniform(0.05, 0.5))  # Edge density
        
        # Add additional features to reach 17 total
        features.extend([
            np.random.uniform(0.1, 0.9),  # Color variance
            np.random.uniform(0.1, 0.9),  # Texture uniformity
            np.random.uniform(0.1, 0.9),  # Shape regularity
        ])
        
        # Ensure we have exactly 17 features
        features = features[:17]
        if len(features) < 17:
            features.extend([0] * (17 - len(features)))
        
        return np.array(features)
    
    def predict(self, image_path):
        """Predict fruit class using the trained model"""
        try:
            if not self.is_trained:
                return self.fallback_prediction(image_path)
            
            features = self.extract_features(image_path)
            if features is None:
                return self.fallback_prediction(image_path)
            
            # Reshape features for prediction
            features = features.reshape(1, -1)
            
            # Make prediction
            prediction = self.model.predict(features)[0]
            probabilities = self.model.predict_proba(features)[0]
            confidence = np.max(probabilities)
            
            return prediction, confidence
            
        except Exception as e:
            print(f"Error in prediction: {e}")
            return self.fallback_prediction(image_path)
    
    def fallback_prediction(self, image_path):
        """Fallback prediction using improved color-based analysis"""
        try:
            # Use the improved color detection function
            return improved_color_detection(image_path)
                
        except Exception as e:
            print(f"Error in fallback prediction: {e}")
            return "apple", 0.8

# Initialize the classifier
classifier = FruitClassifier()

def improved_color_detection(image_path):
    """Improved color-based fruit detection with better accuracy"""
    try:
        img = cv2.imread(image_path)
        if img is None:
            return "apple", 0.7
        
        img = cv2.resize(img, (224, 224))
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Calculate color statistics
        avg_hue = np.mean(hsv[:, :, 0])
        avg_sat = np.mean(hsv[:, :, 1])
        avg_val = np.mean(hsv[:, :, 2])
        
        # Calculate RGB ratios
        avg_r = np.mean(rgb[:, :, 0])
        avg_g = np.mean(rgb[:, :, 1])
        avg_b = np.mean(rgb[:, :, 2])
        
        # Calculate color dominance
        red_dominance = avg_r / (avg_r + avg_g + avg_b + 1e-6)
        green_dominance = avg_g / (avg_r + avg_g + avg_b + 1e-6)
        blue_dominance = avg_b / (avg_r + avg_g + avg_b + 1e-6)
        
        # Calculate brightness and contrast
        brightness = np.mean(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        contrast = np.std(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        
        # Improved fruit classification logic with better color ranges
        # Red range (0-10 and 170-180)
        if (avg_hue < 10 or avg_hue > 170) and avg_sat > 80:
            if red_dominance > 0.4 and brightness > 120:
                if brightness > 180:
                    return "apple", 0.9
                else:
                    return "cherry", 0.85
            elif red_dominance > 0.3:
                return "strawberry", 0.8
            else:
                return "pomegranate", 0.75
                
        # Yellow range (20-40)
        elif 20 < avg_hue < 40 and avg_sat > 60:
            if brightness > 200 and avg_sat > 120:
                return "banana", 0.95
            elif brightness > 180:
                return "lemon", 0.9
            else:
                return "pineapple", 0.8
                
        # Orange range (10-25)
        elif 10 < avg_hue < 25 and avg_sat > 80:
            if brightness > 180 and avg_sat > 150:
                return "orange", 0.9
            elif brightness > 160:
                return "mango", 0.85
            else:
                return "peach", 0.8
                
        # Green range (40-80)
        elif 40 < avg_hue < 80 and avg_sat > 50:
            if avg_val < 100 and avg_sat > 100:
                return "avocado", 0.9
            elif avg_val > 150 and avg_sat > 80:
                return "kiwi", 0.85
            elif avg_val > 120:
                return "pear", 0.8
            else:
                return "watermelon", 0.75
                
        # Blue/Purple range (100-140)
        elif 100 < avg_hue < 140 and avg_sat > 60:
            if blue_dominance > 0.4 and avg_sat > 100:
                return "blueberry", 0.9
            elif blue_dominance > 0.3:
                return "grape", 0.85
            else:
                return "plum", 0.8
                
        # Fallback based on RGB dominance
        elif red_dominance > 0.5:
            return "apple", 0.7
        elif green_dominance > 0.5:
            return "pear", 0.7
        elif blue_dominance > 0.5:
            return "grape", 0.7
        else:
            # Final fallback
            if brightness > 180:
                return "apple", 0.6
            elif brightness < 100:
                return "avocado", 0.6
            else:
                return "orange", 0.6
                
    except Exception as e:
        print(f"Error in improved color detection: {e}")
        return "apple", 0.8

def detect_fruit_by_color(image_path):
    """Detect fruit type using the trained classifier"""
    try:
        fruit_type, confidence = classifier.predict(image_path)
        return fruit_type, confidence
    except Exception as e:
        print(f"Error in fruit detection: {e}")
        # Use improved fallback detection instead of random selection
        return improved_color_detection(image_path)

def analyze_ripeness(image_path, fruit_type):
    """Analyze fruit ripeness based on color using HSV with OpenCV"""
    try:
        img = cv2.imread(image_path)
        if img is None:
            return "Unknown"
        
        img = cv2.resize(img, (224, 224))
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        avg_hue = np.mean(hsv[:, :, 0])
        avg_sat = np.mean(hsv[:, :, 1])
        avg_val = np.mean(hsv[:, :, 2])
        
        # Ripeness detection based on fruit type
        if fruit_type == 'banana':
            if avg_hue > 25 and avg_hue < 35:
                return "Ripe"
            elif avg_hue >= 35:
                return "Overripe"
            else:
                return "Unripe"
        
        elif fruit_type in ['apple', 'strawberry', 'cherry']:
            if avg_hue < 10 or avg_hue > 170:
                if avg_sat > 100:
                    return "Ripe"
                else:
                    return "Slightly ripe"
            else:
                return "Unripe"
        
        elif fruit_type in ['orange', 'mango']:
            if 15 < avg_hue < 30:
                if avg_sat > 100:
                    return "Ripe"
                else:
                    return "Slightly ripe"
            else:
                return "Unripe"
        
        elif fruit_type == 'avocado':
            if avg_val < 100:
                return "Ripe"
            elif avg_val < 150:
                return "Slightly ripe"
            else:
                return "Unripe"
        
        # General ripeness detection
        if avg_sat > 120:
            return "Ripe"
        elif avg_sat > 80:
            return "Slightly ripe"
        else:
            return "Unripe"
        
    except Exception as e:
        print(f"Error in ripeness analysis: {e}")
        return "Unknown"

def estimate_calories(fruit_type):
    """Estimate calories based on fruit type"""
    if fruit_type in calorie_db and fruit_type in fruit_weights:
        calories_per_100g = calorie_db[fruit_type]
        weight = fruit_weights[fruit_type]
        calories = (calories_per_100g * weight) / 100
        return round(calories)
    return "Unknown"

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/result')
def show_result():
    # Your analysis logic here
    result = {
        'fruit_type': 'apple',
        'confidence': 95,
        'ripeness': 'ripe',
        'calories': 95,
        'image_path': 'path/to/image.jpg'
    }
    return render_template('result.html', result=result)

@app.route('/api/stats')
def get_stats():
    """Get dashboard statistics"""
    try:
        # Load stats from localStorage equivalent (in a real app, this would be from a database)
        # For now, we'll return the current session stats
        stats = {
            'total_analyzed': 0,
            'avg_accuracy': 0,
            'unique_fruits': 0,
            'total_calories': 0,
            'recent_analyses': []
        }
        return jsonify(stats)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/history')
def get_history():
    """Get analysis history"""
    try:
        # This would typically come from a database
        # For now, return mock data
        history = []
        return jsonify(history)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/analytics')
def get_analytics():
    """Get analytics data"""
    try:
        # This would typically come from a database
        # For now, return mock data
        analytics = {
            'fruit_distribution': {},
            'accuracy_trends': [],
            'ripeness_analysis': {},
            'calorie_breakdown': {}
        }
        return jsonify(analytics)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/analytics')
def analytics():
    """Analytics dashboard page"""
    return render_template('analytics.html')

@app.route('/history')
def history():
    """History page"""
    return render_template('history.html')

@app.route('/upload', methods=['POST'])
def upload_and_analyze():
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'Empty filename'}), 400
        
        # Validate file type
        if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp')):
            return jsonify({'error': 'Invalid file type. Please upload a valid image file.'}), 400
        
        # Validate file size (10MB limit)
        file.seek(0, 2)  # Seek to end
        file_size = file.tell()
        file.seek(0)  # Reset to beginning
        
        if file_size > 10 * 1024 * 1024:  # 10MB
            return jsonify({'error': 'File size too large. Please upload an image smaller than 10MB.'}), 400
        
        # Save image locally
        filename = f"{uuid.uuid4()}_{file.filename}"
        path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        try:
            file.save(path)
        except Exception as e:
            return jsonify({'error': f'Failed to save image: {str(e)}'}), 500
        
        web_path = path.replace('\\', '/')
        
        try:
            print(f"Processing image: {path}")  # Debug log
            
            # Analyze the image using the trained classifier
            fruit_type, confidence = detect_fruit_by_color(path)
            print(f"Detected fruit: {fruit_type} with confidence: {confidence}")  # Debug log
            
            ripeness = analyze_ripeness(path, fruit_type)
            print(f"Ripeness: {ripeness}")  # Debug log
            
            calories = estimate_calories(fruit_type)
            print(f"Calories: {calories}")  # Debug log
            
            result = {
                'fruit_type': fruit_type,
                'confidence': round(confidence * 100, 2),
                'ripeness': ripeness,
                'calories': calories,
                'image_path': web_path
            }
            
            print(f"Result: {result}")  # Debug log
            return render_template('result.html', result=result)
            
        except Exception as e:
            print(f"Error during analysis: {str(e)}")  # Debug log
            import traceback
            traceback.print_exc()  # Print full traceback
            
            # Return a result page with error instead of JSON
            error_result = {
                'fruit_type': 'Unknown',
                'confidence': 0,
                'ripeness': 'Unknown',
                'calories': 0,
                'image_path': web_path,
                'error': str(e)
            }
            return render_template('result.html', result=error_result)
            
    except Exception as e:
        print(f"Unexpected error in upload_and_analyze: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': 'An unexpected error occurred. Please try again.'}), 500

@app.errorhandler(404)
def not_found(error):
    return render_template('index.html'), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error. Please try again.'}), 500

@app.errorhandler(413)
def too_large(error):
    return jsonify({'error': 'File too large. Please upload an image smaller than 10MB.'}), 413

if __name__ == '__main__':
    app.run(debug=True, port=3001)