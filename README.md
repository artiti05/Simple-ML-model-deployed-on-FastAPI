# Student Exam Pass/Fail Predictor

This repository contains a simple Machine Learning model deployment project using **FastAPI** and a **Random Forest Classifier** to predict whether a student will pass or fail their exam. 

---

##  Project Overview
The goal of this project is to understand the end-to-end workflow of a simple Data Science deployment:
1. **Synthetic Dataset Creation**: Generating customized, deterministic academic and lifestyle student profiles with logical targets.
2. **Model Training & Evaluation**: Fitting a standard-scaled random forest model using `scikit-learn` and exporting the pipeline as a reusable `model.pkl` binary.
3. **FastAPI Web Service**: Serving the trained model via a high-performance REST API.
4. **Interactive Swagger Testing**: Verifying prediction logic using the FastAPI built-in Swagger UI.

---

##  Dataset & Features
The synthetic dataset (`data.csv`) is generated deterministically with **100 student records** containing academic performance metrics, sleep patterns, and attendance history.

### Feature Descriptions
* **`study_hours`**: The average number of hours a student spends studying per week (Range: `2.0` - `40.0` hours).
* **`attendance_rate`**: The percentage of lectures attended by the student (Range: `60.0%` - `100.0%`).
* **`sleep_hours`**: The average daily duration of sleep the student gets per night (Range: `4.0` - `10.0` hours).
* **`mock_exam_score`**: The student's score on a mock preparatory exam (Range: `30.0` - `100.0` marks).

### Target Variable
* **`passed`**: Binary classification target.
  * `1` representing **Pass**
  * `0` representing **Fail**
  
*Note: The target is calculated using a logical combination of the features combined with Gaussian noise to simulate real-life unpredictability, which guarantees the model has a robust pattern to learn.*

---

##  Machine Learning Model
We use a **Scikit-Learn Machine Learning Pipeline** consisting of:
1. **`StandardScaler`**: Normalizes all numerical features to have a mean of `0` and a standard deviation of `1`. This improves gradient and convergence stability.
2. **`RandomForestClassifier`**: An ensemble classifier (50 estimators, max depth of 5) that fits multiple decision trees on bootstrap samples to make accurate, robust classifications and provide a probability estimate.

The trained pipeline is serialized into **`model.pkl`** using Python's standard `pickle` module, making model updates and API consumption extremely clean.

---

##  Setup & Execution Instructions

This project is built using its own isolated Python Virtual Environment (`venv`).

### 1. Set Up the Virtual Environment
Activate the environment and verify dependency installations.

On **Windows**:
```bash
# Navigate to the folder (if you are in the root directory)
cd deployment_assignment

# Activate the virtual environment
.\venv\Scripts\activate

# Install the dependencies (if they are not already installed)
pip install -r requirements.txt
```

---

### 2. Train the Machine Learning Model
Execute the training script to generate the dataset and save the model binary:
```bash
python train_model.py
```
*This will create the files `data.csv` and `model.pkl` and display the test set evaluation accuracy.*

---

### 3. Run the FastAPI Application
Start the Uvicorn web server hosting the FastAPI application:
```bash
venv\Scripts\uvicorn main:app --reload --port 8008```
Once started, the API will be active on **`http://127.0.0.1:8008`**.

---

### 4. Test the Prediction Endpoint
FastAPI provides an automatic, interactive API playground.

1. Open your browser and navigate to: **[http://127.0.0.1:8000/docs](http://127.0.0.1:8008/docs)**
2. Locate the `POST /predict` endpoint block.
3. Click the **"Try it out"** button.
4. Input test parameters. Example JSON request:
   ```json
   {
     "study_hours": 18.5,
     "attendance_rate": 88.0,
     "sleep_hours": 7.5,
     "mock_exam_score": 75.0
   }
   ```
5. Click **"Execute"** to view the response. A typical successful payload looks like this:
   ```json
   {
     "passed_prediction": 1,
     "label": "Pass",
     "pass_probability": 0.8876
   }
   ```

---

##  Project Structure
```text
deployment_assignment/
│
├── venv/                 # Python Virtual Environment
├── data.csv              # Generated synthetic dataset (100 rows)
├── model.pkl             # Serialized trained scikit-learn pipeline
├── train_model.py        # Python script to generate dataset & train model
├── main.py               # FastAPI application code
├── requirements.txt      # List of dependencies
└── README.md             # Project documentation (this file)
```
