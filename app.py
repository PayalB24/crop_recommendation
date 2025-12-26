from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np
import pandas as pd
import os

app = Flask(__name__)

# Load the trained model
def load_model():
    with open('crop_recommendation_model.pkl', 'rb') as f:
        model_data = pickle.load(f)
    return model_data

model_data = load_model()
model = model_data['model']
label_encoder = model_data['label_encoder']
feature_names = model_data['feature_names']

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get data from request
        data = request.get_json()
        
        # Extract features in correct order
        features = [
            float(data['N']),
            float(data['P']),
            float(data['K']),
            float(data['temperature']),
            float(data['humidity']),
            float(data['ph']),
            float(data['rainfall'])
        ]
        
        # Create dataframe with correct feature names
        input_data = pd.DataFrame([features], columns=feature_names)
        
        # Make prediction
        prediction_encoded = model.predict(input_data)[0]
        prediction_label = label_encoder.inverse_transform([prediction_encoded])[0]
        
        # Get probabilities
        probabilities = model.predict_proba(input_data)[0]
        top_indices = np.argsort(probabilities)[-3:][::-1]
        
        # Prepare response
        response = {
            'predicted_crop': prediction_label,
            'top_recommendations': []
        }
        
        for idx in top_indices:
            crop_name = label_encoder.inverse_transform([idx])[0]
            probability = float(probabilities[idx])
            response['top_recommendations'].append({
                'crop': crop_name,
                'probability': round(probability * 100, 2)
            })
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/crop_details')
def get_crop_details():
    # This could be expanded with actual crop information from a database
    crops_info = {
        'rice': {
            'description': 'Rice is a staple food crop that requires adequate water and warm temperature.',
            'season': 'Kharif (Monsoon)',
            'water_requirement': 'High',
            'soil_type': 'Clayey loam'
        },
        'wheat': {
            'description': 'Wheat is a rabi crop that grows well in cool temperatures.',
            'season': 'Rabi (Winter)',
            'water_requirement': 'Medium',
            'soil_type': 'Well-drained loamy soil'
        },
        'maize': {
            'description': 'Maize grows in warm weather and requires moderate rainfall.',
            'season': 'Kharif',
            'water_requirement': 'Medium',
            'soil_type': 'Well-drained sandy loam'
        }
        # Add more crops as needed
    }
    return jsonify(crops_info)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)