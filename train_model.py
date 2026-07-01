import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def train_and_evaluate():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, 'data', 'housing_data.csv')
    models_dir = os.path.join(base_dir, 'models')
    os.makedirs(models_dir, exist_ok=True)
    
    print("=" * 65)
    print(" INDIAN HOUSE PRICE PREDICTION - MODEL TRAINING PIPELINE ")
    print("=" * 65)
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}. Run generate_data.py first.")
    
    df = pd.read_csv(data_path)
    features = [
        'Super_Builtup_Area_SqFt', 'BHK', 'Bathrooms', 'City_Tier',
        'Locality_Rating', 'Distance_to_Metro_Km', 'Distance_to_IT_Park_Km',
        'Property_Age_Years', 'Furnishing_Status', 'Gated_Society_Amenities'
    ]
    target = 'Price_Lakhs'
    
    X = df[features]
    y = df[target]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Training set size: {len(X_train)} properties | Test set size: {len(X_test)} properties\n")
    
    candidate_models = {
        'Linear Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(n_estimators=180, max_depth=16, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=250, learning_rate=0.07, max_depth=5, random_state=42)
    }
    
    results = {}
    best_model_name = None
    best_r2 = -float('inf')
    best_pipeline = None
    
    for name, regressor in candidate_models.items():
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', regressor)
        ])
        
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        results[name] = {
            'mae': float(mae),
            'rmse': float(rmse),
            'r2': float(r2)
        }
        
        print(f"--- {name} ---")
        print(f"  R2 Score : {r2:.4f} ({r2*100:.2f}% variance explained)")
        print(f"  MAE      : INR {mae:,.2f} Lakhs")
        print(f"  RMSE     : INR {rmse:,.2f} Lakhs\n")
        
        if r2 > best_r2:
            best_r2 = r2
            best_model_name = name
            best_pipeline = pipeline

    print("=" * 65)
    print(f"BEST PERFORMING MODEL: {best_model_name} (R2 = {best_r2:.4f})")
    print("=" * 65)
    
    best_model_obj = best_pipeline.named_steps['model']
    importances = {}
    if hasattr(best_model_obj, 'feature_importances_'):
        raw_imp = best_model_obj.feature_importances_
        importances = {feat: float(imp) for feat, imp in zip(features, raw_imp)}
    elif hasattr(best_model_obj, 'coef_'):
        raw_imp = np.abs(best_model_obj.coef_)
        raw_imp = raw_imp / np.sum(raw_imp)
        importances = {feat: float(imp) for feat, imp in zip(features, raw_imp)}
    
    importances = dict(sorted(importances.items(), key=lambda x: x[1], reverse=True))
    
    model_save_path = os.path.join(models_dir, 'house_price_model.pkl')
    joblib.dump(best_pipeline, model_save_path)
    
    metadata = {
        'best_model': best_model_name,
        'metrics': results[best_model_name],
        'all_model_comparison': results,
        'features': features,
        'feature_importances': importances,
        'training_samples': len(X_train),
        'test_samples': len(X_test),
        'currency': 'INR_Lakhs'
    }
    
    meta_save_path = os.path.join(models_dir, 'model_metadata.json')
    with open(meta_save_path, 'w') as f:
        json.dump(metadata, f, indent=4)
        
    print(f"Model successfully saved to: {model_save_path}")
    print(f"Metadata saved to: {meta_save_path}")
    return best_pipeline, metadata

if __name__ == '__main__':
    train_and_evaluate()
