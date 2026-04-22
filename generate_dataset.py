"""Generate a realistic synthetic India housing dataset.

This script creates a CSV file with 5000 rows of synthetic housing data
across major Indian cities. The data includes realistic price correlations
based on location, property features, and market dynamics.
"""

import pandas as pd
import numpy as np

# Set random seed for reproducibility
np.random.seed(42)

# Define cities and their real localities with price tiers
city_localities = {
    "Bangalore": {
        "localities": ["Whitefield", "Koramangala", "Indiranagar", "Ulsoor", "Jayanagar", "BTM Layout"],
        "base_price": 55,  # Lakhs per 1000 sqft
    },
    "Mumbai": {
        "localities": ["Andheri", "Bandra", "Worli", "Marine Drive", "Borivali", "Thane"],
        "base_price": 85,  # Highest prices in India
    },
    "Delhi": {
        "localities": ["South Delhi", "Dwarka", "Rohini", "Noida", "Gurgaon", "Vasant Kunj"],
        "base_price": 60,
    },
    "Hyderabad": {
        "localities": ["Hitech City", "Jubilee Hills", "Madhapur", "Secunderabad", "Kukatpally", "Dilsukhnagar"],
        "base_price": 40,
    },
    "Chennai": {
        "localities": ["T Nagar", "Anna Nagar", "Mylapore", "Velachery", "Adyar", "Besant Nagar"],
        "base_price": 35,
    },
    "Pune": {
        "localities": ["Hinjewadi", "Kalyani Nagar", "Baner", "Viman Nagar", "Pune City", "Kharadi"],
        "base_price": 38,
    },
    "Kolkata": {
        "localities": ["Salt Lake", "Alipore", "Ballygunge", "New Town", "Rajarhat", "Bhowanipore"],
        "base_price": 28,
    },
}

# Furnishing types
furnishing_types = ["Unfurnished", "Semi-Furnished", "Fully Furnished"]

# Storage for dataset rows
rows = []

# Generate 5000 rows of data
num_rows = 5000

for _ in range(num_rows):
    # Select a random city and locality
    city = np.random.choice(list(city_localities.keys()))
    locality_data = city_localities[city]
    locality = np.random.choice(locality_data["localities"])
    
    # Generate property features
    bhk = np.random.choice([1, 2, 3, 4, 5], p=[0.15, 0.35, 0.30, 0.15, 0.05])
    area_sqft = np.random.randint(300, 5001)
    bathrooms = np.random.randint(1, min(bhk + 2, 6))  # Always <= BHK + 1
    floor = np.random.randint(1, 21)
    total_floors = floor + np.random.randint(0, 10)
    age_of_property = np.random.randint(0, 41)
    furnishing = np.random.choice(furnishing_types)
    parking = np.random.choice([0, 1, 2], p=[0.3, 0.5, 0.2])
    
    # Calculate base price per sqft based on city and locality
    base_price_per_sqft = locality_data["base_price"]
    
    # Premium localities get 30-60% markup
    locality_tier = np.random.uniform(1.0, 1.6)
    
    # BHK multiplier (more rooms = higher price per sqft)
    bhk_multiplier = 1.0 + (bhk - 1) * 0.15
    
    # Furnishing multiplier
    furnishing_multiplier = {
        "Unfurnished": 1.0,
        "Semi-Furnished": 1.15,
        "Fully Furnished": 1.35,
    }[furnishing]
    
    # Age factor (newer properties cost more)
    age_multiplier = max(0.7, 1.0 - (age_of_property / 100))
    
    # Parking adds to price (each spot adds ~2-5 lakhs approximately)
    parking_value = parking * 3
    
    # Calculate price per sqft
    price_per_sqft = (
        base_price_per_sqft 
        * locality_tier 
        * bhk_multiplier 
        * furnishing_multiplier 
        * age_multiplier
    )
    
    # Total price in lakhs
    total_price = (area_sqft / 1000) * price_per_sqft + parking_value
    
    # Add small random noise (±5%)
    noise = np.random.normal(1.0, 0.05)
    total_price = total_price * noise
    
    # Round to nearest lakh
    total_price = round(total_price, 2)
    
    # Ensure price is in reasonable range (20-800 lakhs)
    total_price = max(20, min(800, total_price))
    
    # Append row to dataset
    rows.append({
        "City": city,
        "Locality": locality,
        "BHK": int(bhk),
        "Area_SqFt": area_sqft,
        "Bathrooms": int(bathrooms),
        "Floor": floor,
        "Total_Floors": total_floors,
        "Age_of_Property": age_of_property,
        "Furnishing": furnishing,
        "Parking": int(parking),
        "Price_Lakhs": total_price,
    })

# Create DataFrame and save to CSV
df = pd.DataFrame(rows)
df.to_csv("india_housing.csv", index=False)

print(f"Dataset generated successfully!")
print(f"Total rows: {len(df)}")
print(f"Saved to: india_housing.csv")
print(f"\nDataset preview (first 5 rows):")
print(df.head())
print(f"\nPrice statistics (Lakhs):")
print(df["Price_Lakhs"].describe())
