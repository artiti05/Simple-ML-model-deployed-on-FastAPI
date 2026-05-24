import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

def generate_synthetic_data(filepath, n_samples=100, seed=42):
    """
    Generates a synthetic dataset for student exam pass/fail prediction.
    Features:
      - study_hours: Hours studied per week (2.0 to 40.0)
      - attendance_rate: Attendance percentage (60.0 to 100.0)
      - sleep_hours: Average sleep hours per night (4.0 to 10.0)
      - mock_exam_score: Mock exam score (30.0 to 100.0)
    Target:
      - passed: 1 if passed, 0 if failed
    """
    print("Generating synthetic student dataset...")
    np.random.seed(seed)
    
    study_hours = np.random.uniform(2.0, 40.0, n_samples)
    attendance_rate = np.random.uniform(60.0, 100.0, n_samples)
    sleep_hours = np.random.uniform(4.0, 10.0, n_samples)
    mock_exam_score = np.random.uniform(30.0, 100.0, n_samples)
    
    # Define a logical combination for passing with some random noise
    # Standardize features roughly to compute linear combination
    z = (0.15 * study_hours) + (0.06 * attendance_rate) + (0.10 * sleep_hours) + (0.04 * mock_exam_score) - 10.5
    # Add random noise
    noise = np.random.normal(0, 0.75, n_samples)
    z_noisy = z + noise
    
    # Calculate probability and binary target
    prob = 1 / (1 + np.exp(-z_noisy))
    passed = (prob >= 0.5).astype(int)
    
    # Create DataFrame
    df = pd.DataFrame({
        'study_hours': np.round(study_hours, 1),
        'attendance_rate': np.round(attendance_rate, 1),
        'sleep_hours': np.round(sleep_hours, 1),
        'mock_exam_score': np.round(mock_exam_score, 1),
        'passed': passed
    })
    
    # Ensure directory exists and save CSV
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False)
    print(f"Dataset generated and saved to {filepath}")
    print(f"Class distribution:\n{df['passed'].value_counts(normalize=True)}")
    return df

def train_and_save_model(data_path, model_path):
    # 1. Load data
    if not os.path.exists(data_path):
        df = generate_synthetic_data(data_path)
    else:
        print(f"Loading dataset from {data_path}...")
        df = pd.read_csv(data_path)
        
    # 2. Split features and target
    X = df[['study_hours', 'attendance_rate', 'sleep_hours', 'mock_exam_score']]
    y = df['passed']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print(f"\nTraining set size: {X_train.shape[0]} rows")
    print(f"Testing set size: {X_test.shape[0]} rows")
    
    # 3. Create machine learning pipeline
    # Using StandardScaler to normalize data and RandomForestClassifier for classification
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42))
    ])
    
    # 4. Train model
    print("\nTraining Random Forest model...")
    pipeline.fit(X_train, y_train)
    
    # 5. Evaluate model
    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nModel Accuracy on Test Set: {accuracy:.2%}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # 6. Save model
    print(f"Saving trained model pipeline to {model_path}...")
    with open(model_path, 'wb') as f:
        pickle.dump(pipeline, f)
    print("Model saved successfully!")

if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_file = os.path.join(base_dir, 'data.csv')
    pkl_file = os.path.join(base_dir, 'model.pkl')
    
    # Generate data and train
    generate_synthetic_data(csv_file)
    train_and_save_model(csv_file, pkl_file)
