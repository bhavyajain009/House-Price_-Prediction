# 🇮🇳 Aether Real Estate India: AI House Price Prediction Project

An end-to-end Machine Learning real estate price prediction project tailored specifically for the **Indian Real Estate Market**. It features authentic Indian housing metrics (BHK, Super Built-up Area, City Tiers, Metro & IT Corridor Proximity), multi-algorithm model evaluation, a command-line predictor, and a sleek glassmorphic web dashboard with automatic **Lakhs & Crores (₹)** formatting.

---

## 🌟 Indian Real Estate Market Features

1. **Authentic Indian Dataset Generator (`generate_data.py`)**:
   - Generates 2,200 sample Indian properties across varied configurations ([housing_data.csv](file:///c:/Users/lenovo/OneDrive/Desktop/bhabvya/data/housing_data.csv)).
   - Evaluates key Indian housing drivers:
     - **Configuration**: 1 BHK to 5 BHK villas/penthouses.
     - **City Tiers**: Tier 1 Ultra Prime Metros (Mumbai, Bengaluru CBD, South Delhi), Tier 2 IT Hub Corridors (Whitefield, Gachibowli, Hinjewadi), and Tier 3 Growing Cities.
     - **Commute & Proximity**: Distance to nearest Metro Station (Km) & Distance to Tech/IT Parks (Km).
     - **Living Comfort**: Furnishing Status (Unfurnished, Semi-Furnished, Fully Furnished) & Gated Society Amenities (24/7 Security, Power Backup, Clubhouse & Swimming Pool).

2. **Champion Machine Learning Model (`train_model.py`)**:
   - Compares Linear Regression, Random Forest, and Gradient Boosting Regressor.
   - The **Gradient Boosting Regressor** achieves **~95.9% R² accuracy** on holdout test properties.
   - Serialized model saved to [models/house_price_model.pkl](file:///c:/Users/lenovo/OneDrive/Desktop/bhabvya/models/house_price_model.pkl).

3. **Interactive Lakhs/Crores Web Dashboard (`app.py`)**:
   - Real-time dynamic valuation engine converting estimates into natural Indian pricing format (e.g. `₹ 1.45 Crores` or `₹ 85.50 Lakhs`).
   - Quick Indian presets: *Bengaluru Koramangala 3 BHK*, *Hyderabad Gachibowli 2 BHK*, *Mumbai Powai Luxury Villa*.

---

## 🚀 Getting Started

### 1. Launch the Web Dashboard
Start the Flask application server:
```powershell
python app.py
```
Open your web browser and navigate to: **http://127.0.0.1:5000**

### 2. Command-Line Valuation Usage
Run instant property valuations via CLI:
```powershell
# Default suburban 3 BHK
python predict_cli.py

# Custom Koramangala / Gachibowli prime property
python predict_cli.py --area 1850 --bhk 3 --tier 1 --metro 0.8 --itpark 3.5 --gated 1
```

---

## 📊 Evaluation Benchmarks on Indian Housing Data

| Algorithm | R² Score | Mean Absolute Error (MAE) |
| :--- | :--- | :--- |
| **Gradient Boosting (Champion)** | **95.90%** | **INR 17.23 Lakhs** |
| Random Forest | 93.78% | INR 22.49 Lakhs |
| Linear Regression | 84.73% | INR 39.04 Lakhs |
