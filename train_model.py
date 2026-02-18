import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
import pickle

# Enhanced historical temperature data with multiple features
# All features are correlated with year
data = {
    'year': [1880, 1890, 1900, 1910, 1920, 1930, 1940, 1950, 1960, 1970, 
             1980, 1990, 2000, 2010, 2015, 2020, 2023],
    'co2_ppm': [290, 292, 295, 298, 301, 305, 310, 312, 316, 325, 
                338, 354, 369, 389, 400, 414, 421],
    'population_billions': [1.5, 1.6, 1.65, 1.75, 1.86, 2.07, 2.3, 2.5, 3.0, 3.7, 
                           4.4, 5.3, 6.1, 6.9, 7.3, 7.8, 8.0],
    'industrial_index': [10, 12, 15, 18, 22, 28, 35, 42, 50, 62, 
                        75, 85, 92, 97, 98, 99, 100],
    'deforestation_rate': [0.5, 0.6, 0.7, 0.8, 0.9, 1.2, 1.5, 1.8, 2.2, 2.8, 
                          3.5, 4.2, 4.8, 5.2, 5.4, 5.5, 5.6],
    'temperature': [13.8, 13.75, 13.85, 13.82, 13.88, 13.95, 14.05, 13.95, 
                   14.0, 14.05, 14.2, 14.35, 14.5, 14.7, 14.8, 14.9, 15.0]
}

df = pd.DataFrame(data)

print("="*70)
print("TRAINING MULTI-FEATURE TEMPERATURE PREDICTION MODEL")
print("="*70)
print("\nDataset shape:", df.shape)
print("\nDataset preview:")
print(df.head(10))

# Step 1: Create polynomial features from YEAR only
# This creates: year, year^2, year^3, etc.
X_year = df[['year']].values
y = df['temperature'].values

poly = PolynomialFeatures(degree=3, include_bias=True)
X_poly = poly.fit_transform(X_year)

print(f"\n{'='*70}")
print(f"FEATURE ENGINEERING")
print(f"{'='*70}")
print(f"Input: Only YEAR")
print(f"Polynomial degree: 3")
print(f"Generated features: {X_poly.shape[1]}")
print(f"Feature names: {poly.get_feature_names_out(['year'])}")

# Step 2: Train the model
model = LinearRegression()
model.fit(X_poly, y)

# Calculate model performance
r2_score = model.score(X_poly, y)
print(f"\n{'='*70}")
print(f"MODEL TRAINING RESULTS")
print(f"{'='*70}")
print(f"Model R² score: {r2_score:.6f}")
print(f"Model intercept: {model.intercept_:.6f}")
print(f"\nModel coefficients:")
for i, (name, coef) in enumerate(zip(poly.get_feature_names_out(['year']), model.coef_)):
    print(f"  {name:15s}: {coef:15.10f}")

# Step 3: Save the model
model_data = {
    'model': model,
    'poly': poly,
    'training_years': X_year.flatten().tolist(),
    'training_temps': y.tolist(),
    'r2_score': r2_score
}

with open('temperature_model.pkl', 'wb') as f:
    pickle.dump(model_data, f)

print(f"\n{'='*70}")
print("✅ Model saved to 'temperature_model.pkl'")
print(f"{'='*70}")

# Step 4: Test predictions
print(f"\n{'='*70}")
print("TEST PREDICTIONS (Input: YEAR only)")
print(f"{'='*70}")

test_years = [1900, 1950, 2000, 2023, 2025, 2030, 2050, 2075, 2100]

print(f"\n{'Year':<10} {'Predicted Temp (°C)':<20} {'Actual (if available)'}")
print("-" * 60)

for test_year in test_years:
    # Transform year to polynomial features
    X_test = poly.transform([[test_year]])
    prediction = model.predict(X_test)[0]
    
    # Check if we have actual data
    actual = None
    if test_year in df['year'].values:
        actual = df[df['year'] == test_year]['temperature'].values[0]
    
    actual_str = f"{actual:.2f}°C" if actual is not None else "N/A"
    print(f"{test_year:<10} {prediction:>8.2f}°C          {actual_str}")

print(f"\n{'='*70}")
print("Model training complete!")
print("Download 'temperature_model.pkl' and place it in your Flask app directory")
print(f"{'='*70}\n")

# Additional Analysis
print(f"\n{'='*70}")
print("PREDICTION ANALYSIS")
print(f"{'='*70}")

predictions = model.predict(X_poly)
residuals = y - predictions
mean_residual = np.mean(np.abs(residuals))

print(f"Mean Absolute Error: {mean_residual:.4f}°C")
print(f"Max Residual: {np.max(np.abs(residuals)):.4f}°C")
print(f"Model explains {r2_score*100:.2f}% of temperature variance")