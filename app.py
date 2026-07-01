import os
import json
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'house_price_model.pkl')
META_PATH = os.path.join(BASE_DIR, 'models', 'model_metadata.json')
DATA_PATH = os.path.join(BASE_DIR, 'data', 'housing_data.csv')

model_pipeline = None
model_metadata = {}

if os.path.exists(MODEL_PATH) and os.path.exists(META_PATH):
    model_pipeline = joblib.load(MODEL_PATH)
    with open(META_PATH, 'r') as f:
        model_metadata = json.load(f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    if model_pipeline is None:
        return jsonify({'error': 'Model not loaded. Please run train_model.py first.'}), 500
    
    try:
        data = request.get_json()
        
        features_order = [
            'Super_Builtup_Area_SqFt', 'BHK', 'Bathrooms', 'City_Tier',
            'Locality_Rating', 'Distance_to_Metro_Km', 'Distance_to_IT_Park_Km',
            'Property_Age_Years', 'Furnishing_Status', 'Gated_Society_Amenities'
        ]
        
        sqft = float(data.get('Super_Builtup_Area_SqFt', 1200))
        input_dict = {
            'Super_Builtup_Area_SqFt': sqft,
            'BHK': int(data.get('BHK', 2)),
            'Bathrooms': float(data.get('Bathrooms', 2.0)),
            'City_Tier': int(data.get('City_Tier', 2)),
            'Locality_Rating': float(data.get('Locality_Rating', 7.5)),
            'Distance_to_Metro_Km': float(data.get('Distance_to_Metro_Km', 2.5)),
            'Distance_to_IT_Park_Km': float(data.get('Distance_to_IT_Park_Km', 5.0)),
            'Property_Age_Years': int(data.get('Property_Age_Years', 4)),
            'Furnishing_Status': int(data.get('Furnishing_Status', 1)),
            'Gated_Society_Amenities': int(data.get('Gated_Society_Amenities', 1))
        }
        
        input_df = pd.DataFrame([input_dict])[features_order]
        prediction_lakhs = float(model_pipeline.predict(input_df)[0])
        prediction_lakhs = max(15.0, round(prediction_lakhs, 2))
        
        # Calculate INR values
        total_inr = prediction_lakhs * 100000.0
        price_per_sqft = round(total_inr / sqft)
        
        rmse_lakhs = model_metadata.get('metrics', {}).get('rmse', 25.0)
        low_lakhs = max(15.0, round(prediction_lakhs - (0.5 * rmse_lakhs), 2))
        high_lakhs = round(prediction_lakhs + (0.5 * rmse_lakhs), 2)
        
        # Format human readable Indian text (e.g. ₹ 1.45 Crores or ₹ 85 Lakhs)
        def format_indian_currency(lakhs_val):
            if lakhs_val >= 100.0:
                crores = lakhs_val / 100.0
                return f"₹ {crores:.2f} Crores"
            else:
                return f"₹ {lakhs_val:.2f} Lakhs"
        
        return jsonify({
            'status': 'success',
            'predicted_price_lakhs': prediction_lakhs,
            'formatted_price': format_indian_currency(prediction_lakhs),
            'formatted_range': f"{format_indian_currency(low_lakhs)} - {format_indian_currency(high_lakhs)}",
            'price_per_sqft': f"₹ {price_per_sqft:,.0f} / sqft",
            'input_features': input_dict
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

@app.route('/api/analytics', methods=['GET'])
def get_analytics():
    sample_data = []
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        sample_data = df.head(15).to_dict(orient='records')
        
    return jsonify({
        'status': 'success',
        'metadata': model_metadata,
        'sample_data': sample_data
    })

if __name__ == '__main__':
    print("Starting Indian Real Estate Valuation Web Server on http://127.0.0.1:5000 ...")
    app.run(debug=True, port=5000)
