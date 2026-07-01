import os
import argparse
import joblib
import pandas as pd

def predict_cli():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, 'models', 'house_price_model.pkl')
    
    if not os.path.exists(model_path):
        print(f"[Error] Model file not found at {model_path}.")
        print("Please run python train_model.py first.")
        return
        
    model = joblib.load(model_path)
    
    parser = argparse.ArgumentParser(description="AI Indian Real Estate Price Predictor CLI")
    parser.add_argument("--area", type=float, default=1350, help="Super built-up area in SqFt")
    parser.add_argument("--bhk", type=int, default=3, help="Configuration in BHK (1-5)")
    parser.add_argument("--baths", type=float, default=2.0, help="Number of bathrooms")
    parser.add_argument("--tier", type=int, choices=[1, 2, 3], default=2, help="City Tier (1=Ultra Prime Metro, 2=Major IT Hub, 3=Suburban/Tier-2)")
    parser.add_argument("--rating", type=float, default=7.8, help="Locality rating (2-10)")
    parser.add_argument("--metro", type=float, default=2.0, help="Distance to nearest Metro Station in Km")
    parser.add_argument("--itpark", type=float, default=4.5, help="Distance to major IT Park / Tech Hub in Km")
    parser.add_argument("--age", type=int, default=3, help="Property age in years")
    parser.add_argument("--furnishing", type=int, choices=[0, 1, 2], default=1, help="Furnishing (0=Unfurnished, 1=Semi, 2=Fully)")
    parser.add_argument("--gated", type=int, choices=[0, 1], default=1, help="Premium Gated Society with Clubhouse/Pool (1=Yes, 0=No)")
    
    args = parser.parse_args()
    
    features_order = [
        'Super_Builtup_Area_SqFt', 'BHK', 'Bathrooms', 'City_Tier',
        'Locality_Rating', 'Distance_to_Metro_Km', 'Distance_to_IT_Park_Km',
        'Property_Age_Years', 'Furnishing_Status', 'Gated_Society_Amenities'
    ]
    
    input_data = {
        'Super_Builtup_Area_SqFt': args.area,
        'BHK': args.bhk,
        'Bathrooms': args.baths,
        'City_Tier': args.tier,
        'Locality_Rating': args.rating,
        'Distance_to_Metro_Km': args.metro,
        'Distance_to_IT_Park_Km': args.itpark,
        'Property_Age_Years': args.age,
        'Furnishing_Status': args.furnishing,
        'Gated_Society_Amenities': args.gated
    }
    
    df = pd.DataFrame([input_data])[features_order]
    pred_lakhs = float(model.predict(df)[0])
    pred_lakhs = max(15.0, round(pred_lakhs, 2))
    
    total_inr = pred_lakhs * 100000.0
    rate_sqft = round(total_inr / args.area)
    
    tiers_map = {1: "Tier 1: Ultra Prime Metro", 2: "Tier 2: Major IT Hub", 3: "Tier 3: Suburban / City"}
    furnish_map = {0: "Unfurnished", 1: "Semi-Furnished", 2: "Fully Furnished"}
    
    if pred_lakhs >= 100.0:
        formatted_price = f"INR {pred_lakhs/100.0:.2f} Crores ({pred_lakhs:.2f} Lakhs)"
    else:
        formatted_price = f"INR {pred_lakhs:.2f} Lakhs"
    
    print("\n" + "=" * 60)
    print(" INDIAN REAL ESTATE VALUATION ESTIMATE")
    print("=" * 60)
    print(f"  Super Built-up Area  : {args.area:,.0f} SqFt")
    print(f"  Configuration        : {args.bhk} BHK / {args.baths} Baths")
    print(f"  City & Locality Tier : {tiers_map[args.tier]}")
    print(f"  Locality Score       : {args.rating} / 10")
    print(f"  Distance to Metro    : {args.metro} Km")
    print(f"  Distance to IT Park  : {args.itpark} Km")
    print(f"  Furnishing Status    : {furnish_map[args.furnishing]}")
    print(f"  Gated Society        : {'Yes (Clubhouse & Security)' if args.gated else 'No'}")
    print("-" * 60)
    print(f"  ESTIMATED FAIR VALUE : {formatted_price}")
    print(f"  RATE PER SQFT        : INR {rate_sqft:,.0f} / SqFt")
    print("=" * 60 + "\n")

if __name__ == '__main__':
    predict_cli()
