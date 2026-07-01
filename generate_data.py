import numpy as np
import pandas as pd
import os

def generate_indian_housing_dataset(num_samples=2000, random_seed=42):
    """
    Generates a realistic Indian real estate dataset modeled around major Indian cities,
    BHK configurations, proximity to Metro/IT hubs, furnishing, and society amenities.
    Prices are in Lakhs (INR).
    """
    np.random.seed(random_seed)
    
    # Generate BHK distribution (1 BHK to 5 BHK)
    bhk = np.random.choice([1, 2, 3, 4, 5], num_samples, p=[0.18, 0.45, 0.27, 0.08, 0.02])
    
    # Super built-up area correlated with BHK
    base_sqft = {1: 600, 2: 1100, 3: 1650, 4: 2600, 5: 4200}
    std_sqft = {1: 120, 2: 200, 3: 300, 4: 450, 5: 700}
    
    sqft = np.array([np.random.normal(base_sqft[b], std_sqft[b]) for b in bhk])
    sqft = np.clip(sqft, 450, 6000).astype(int)
    
    # Bathrooms correlated with BHK
    bathrooms = np.clip(bhk - np.random.choice([0, 1], num_samples, p=[0.75, 0.25]) + np.random.choice([0, 1], num_samples, p=[0.8, 0.2]), 1, 6)
    
    # City Tier: 
    # 1 = Ultra-Prime Metro (Mumbai MMR, Bengaluru CBD, South Delhi)
    # 2 = Major IT / Commercial Hubs (Bengaluru IT corridors, Hyderabad Cyberabad, Gurgaon, Pune IT)
    # 3 = Growing Suburbs / Tier-2 Cities (Ahmedabad, Jaipur, Coimbatore, Lucknow)
    city_tier = np.random.choice([1, 2, 3], num_samples, p=[0.25, 0.50, 0.25])
    
    locality_rating = np.random.normal(7.2, 1.6, num_samples)
    locality_rating = np.clip(np.round(locality_rating, 1), 2.0, 10.0)
    
    # Distance metrics in kilometers
    dist_metro_km = np.random.exponential(3.0, num_samples)
    dist_metro_km = np.clip(np.round(dist_metro_km, 1), 0.2, 18.0)
    
    dist_it_park_km = np.random.exponential(5.5, num_samples)
    dist_it_park_km = np.clip(np.round(dist_it_park_km, 1), 0.5, 30.0)
    
    property_age = np.random.exponential(7, num_samples)
    property_age = np.clip(property_age, 0, 35).astype(int)
    
    # Furnishing Status: 0 = Unfurnished, 1 = Semi-Furnished (Wardrobes, Modular Kitchen), 2 = Fully Furnished
    furnishing = np.random.choice([0, 1, 2], num_samples, p=[0.30, 0.50, 0.20])
    
    # Premium Gated Society with Clubhouse, Power Backup & 24/7 Security
    society_prob = np.where(city_tier <= 2, 0.75, 0.45)
    gated_society = np.random.binomial(1, society_prob)
    
    # --- Price Calculation (in Lakhs ₹) ---
    # Base rate per sqft varies drastically by city tier & locality rating
    # Base rate in ₹ / sq. ft.
    tier_base_rate = np.where(city_tier == 1, 16500,
                     np.where(city_tier == 2, 9200, 5400))
    
    # Locality multiplier
    loc_multiplier = 0.60 + (locality_rating ** 1.35) * 0.038
    
    # Metro and IT proximity penalty/premium
    metro_premium = np.maximum(0.75, 1.20 - (dist_metro_km * 0.04))
    it_premium = np.maximum(0.75, 1.18 - (dist_it_park_km * 0.025))
    
    # Furnishing value addition (in Lakhs)
    furnishing_add = furnishing * (1.8 + (sqft / 800))
    
    # Gated society premium (+18% premium for security/clubhouse/backup)
    society_mult = np.where(gated_society == 1, 1.18, 0.96)
    
    # Age depreciation (new launches / ready-to-move < 3 yrs hold premium)
    age_mult = np.where(property_age <= 2, 1.08,
               np.where(property_age <= 10, 1.0 - (property_age * 0.015),
                        0.85 - ((property_age - 10) * 0.008)))
    age_mult = np.maximum(0.65, age_mult)
    
    # Total price in Lakhs
    raw_price_inr = (sqft * tier_base_rate * loc_multiplier * metro_premium * it_premium * society_mult * age_mult) / 100000.0
    raw_price_inr += furnishing_add
    
    # Market fluctuation / noise
    noise = np.random.normal(1.0, 0.07, num_samples)
    price_lakhs = np.round(raw_price_inr * noise, 2)
    price_lakhs = np.clip(price_lakhs, 18.0, 1500.0) # Range from ₹18 Lakhs to ₹15 Crores (1500 Lakhs)
    
    df = pd.DataFrame({
        'Super_Builtup_Area_SqFt': sqft,
        'BHK': bhk,
        'Bathrooms': bathrooms,
        'City_Tier': city_tier,
        'Locality_Rating': locality_rating,
        'Distance_to_Metro_Km': dist_metro_km,
        'Distance_to_IT_Park_Km': dist_it_park_km,
        'Property_Age_Years': property_age,
        'Furnishing_Status': furnishing,
        'Gated_Society_Amenities': gated_society,
        'Price_Lakhs': price_lakhs
    })
    
    return df

if __name__ == '__main__':
    print("Generating Indian Real Estate market dataset...")
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
    os.makedirs(data_dir, exist_ok=True)
    
    df = generate_indian_housing_dataset(num_samples=2200)
    output_path = os.path.join(data_dir, 'housing_data.csv')
    df.to_csv(output_path, index=False)
    
    print(f"Dataset successfully generated and saved to: {output_path}")
    print(f"Total properties: {len(df)}")
    print("\nSample Data Summary (Price in Lakhs INR):")
    print(df.describe().round(2)[['Super_Builtup_Area_SqFt', 'BHK', 'City_Tier', 'Price_Lakhs']])
