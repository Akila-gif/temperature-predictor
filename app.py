from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pickle
import numpy as np
import os

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend access

# Load the trained model
MODEL_PATH = 'temperature_model.pkl'

try:
    with open(MODEL_PATH, 'rb') as f:
        model_data = pickle.load(f)
        model = model_data['model']
        poly = model_data['poly']
        print("✅ Model loaded successfully!")
        print(f"Model R² score: {model_data.get('r2_score', 'N/A')}")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None
    poly = None

@app.route('/')
def index():
    """Serve the main HTML page"""
    return send_from_directory('static', 'index.html')

@app.route('/static/<path:path>')
def send_static(path):
    """Serve static files (CSS, JS)"""
    return send_from_directory('static', path)

@app.route('/api/predict', methods=['POST'])
def predict_temperature():
    """
    API endpoint to predict temperature for a given year
    Expected JSON: {"year": 2030}
    Returns: {"year": 2030, "temperature": 15.23, "unit": "Celsius"}
    
    The model internally uses multiple features derived from the year
    """
    try:
        if model is None or poly is None:
            return jsonify({
                'error': 'Model not loaded. Please ensure temperature_model.pkl exists.'
            }), 500
        
        # Get year from request
        data = request.get_json()
        
        if not data or 'year' not in data:
            return jsonify({'error': 'Please provide a year in JSON format: {"year": 2030}'}), 400
        
        year = data['year']
        
        # Validate year
        try:
            year = int(year)
        except ValueError:
            return jsonify({'error': 'Year must be a valid integer'}), 400
        
        if year < 1800 or year > 2200:
            return jsonify({'error': 'Year must be between 1800 and 2200'}), 400
        
        # Make prediction using ONLY the year
        # The polynomial features are automatically generated from the year
        X_test = poly.transform([[year]])
        temperature = model.predict(X_test)[0]
        
        # Return prediction
        return jsonify({
            'year': year,
            'temperature': round(temperature, 2),
            'unit': 'Celsius',
            'status': 'success',
            'model_type': 'polynomial_regression',
            'features_used': 'year + polynomial features (degree 3)'
        })
    
    except Exception as e:
        return jsonify({'error': f'Prediction error: {str(e)}'}), 500

@app.route('/api/predict-batch', methods=['POST'])
def predict_temperature_batch():
    """
    API endpoint to predict temperatures for multiple years
    Expected JSON: {"years": [2025, 2030, 2050, 2100]}
    """
    try:
        if model is None or poly is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        data = request.get_json()
        
        if not data or 'years' not in data:
            return jsonify({'error': 'Please provide years array: {"years": [2025, 2030]}'}), 400
        
        years = data['years']
        
        if not isinstance(years, list):
            return jsonify({'error': 'Years must be an array'}), 400
        
        # Validate and predict for each year
        predictions = []
        for year in years:
            try:
                year = int(year)
                if year < 1800 or year > 2200:
                    continue
                
                X_test = poly.transform([[year]])
                temperature = model.predict(X_test)[0]
                
                predictions.append({
                    'year': year,
                    'temperature': round(temperature, 2)
                })
            except:
                continue
        
        return jsonify({
            'predictions': predictions,
            'count': len(predictions),
            'unit': 'Celsius',
            'status': 'success'
        })
    
    except Exception as e:
        return jsonify({'error': f'Prediction error: {str(e)}'}), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'input_required': 'year only',
        'model_type': 'polynomial_regression'
    })

@app.route('/api/info', methods=['GET'])
def model_info():
    """Get model information"""
    if model is None or poly is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    return jsonify({
        'model_type': 'Polynomial Regression',
        'input_features': ['year'],
        'polynomial_degree': poly.degree,
        'output': 'temperature (Celsius)',
        'valid_year_range': '1800-2200',
        'training_period': '1880-2023'
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)