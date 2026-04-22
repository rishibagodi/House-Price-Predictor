"""Train a Random Forest model on the India housing dataset.

This script:
1. Loads india_housing.csv
2. Encodes categorical features (City, Locality, Furnishing)
3. Trains a Random Forest Regressor (better for mixed categorical + numerical data)
4. Saves the model as model.pkl
5. Saves the label encoders as encoders.pkl (needed for the Flask app to make predictions)
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error


def main():
    print("Loading India housing dataset...")
    
    # Load the CSV file
    df = pd.read_csv("india_housing.csv")
    print(f"Dataset loaded: {len(df)} rows, {len(df.columns)} columns")
    
    # Separate features and target
    X = df.drop("Price_Lakhs", axis=1)
    y = df["Price_Lakhs"]
    
    # Identify categorical and numerical columns
    categorical_cols = ["City", "Locality", "Furnishing"]
    numerical_cols = ["BHK", "Area_SqFt", "Bathrooms", "Floor", "Total_Floors", "Age_of_Property", "Parking"]
    
    # Create label encoders dictionary to store encoders for each categorical column
    label_encoders = {}
    
    print("\nEncoding categorical features...")
    
    # Encode each categorical column
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        # Store the encoder so we can use it later for predictions
        label_encoders[col] = le
        print(f"  - {col}: {len(le.classes_)} unique values")
    
    # Split data into training and testing sets (80/20 split)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"\nTraining set size: {len(X_train)}")
    print(f"Testing set size: {len(X_test)}")
    
    # Train Random Forest model
    print("\nTraining Random Forest Regressor...")
    model = RandomForestRegressor(
        n_estimators=100,  # 100 decision trees
        max_depth=15,      # Limit depth to avoid overfitting
        random_state=42,
        n_jobs=-1          # Use all CPU cores
    )
    model.fit(X_train, y_train)
    
    # Make predictions on test set
    y_pred = model.predict(X_test)
    
    # Calculate performance metrics
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    print(f"\nModel Performance:")
    print(f"  - R² Score: {r2:.4f}")
    print(f"  - RMSE: ₹{rmse:.2f} Lakhs")
    
    # Print feature importance (which features matter most for price prediction)
    print(f"\nTop 5 Most Important Features:")
    feature_importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=False)
    
    for idx, row in feature_importance.head(5).iterrows():
        print(f"  {row['Feature']}: {row['Importance']:.4f}")
    
    # Save the trained model
    print("\nSaving model to model.pkl...")
    joblib.dump(model, "model.pkl")
    
    # Save the label encoders (IMPORTANT: needed for making predictions)
    print("Saving label encoders to encoders.pkl...")
    joblib.dump(label_encoders, "encoders.pkl")
    
    print("\nTraining complete!")
    print("✓ model.pkl created")
    print("✓ encoders.pkl created")
    print("\nNext step: Run 'python app.py' to start the Flask server")


if __name__ == "__main__":
    main()