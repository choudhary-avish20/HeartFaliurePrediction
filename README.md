# Heart Attack Prediction

## Preface
This project is a simple end-to-end machine learning application that predicts the likelihood of heart disease using a logistic regression model. The goal is to combine data science, API development, and a basic web interface so that the prediction workflow is easy to understand and run.

The project demonstrates how a trained model can be saved, served through a backend API, and used from a frontend dashboard for real-time predictions.

---

## Project Overview
The application follows this flow:

1. A notebook trains and evaluates the model.
2. The trained model is stored as a joblib file in `/TrainedOutput`.
3. A FastAPI backend loads the model and serves prediction endpoints.
4. A Streamlit app lets users enter patient data and view prediction results.

---

## Files in This Project

| File | Purpose |
|------|---------|
| `LR_notebook.ipynb` | Jupyter notebook used to train, evaluate, and save the logistic regression model. |
| `TrainedOutput/model.joblib` | Saved trained model used by the API for predictions. |
| `api.py` | FastAPI backend that loads the model and exposes prediction endpoints. |
| `streamlit_app.py` | Streamlit frontend for entering inputs and displaying results. |
| `heart.csv` | Dataset used for training and evaluation. |
| `requirements.txt` | Required Python packages for the project. |
| `README.md` | Documentation for setup, usage, and project details. |

---

## Prerequisites
Before running the project, make sure you have:

- Python 3.9+ installed
- A virtual environment (recommended)
- Internet access (to download dependencies and dataset if needed)
- The dataset file `heart.csv` from the following link

Install all required dependencies:

```bash
pip install -r requirements.txt
```

---

## Step-by-Step Setup

### 1. Clone or Download the Project
Make sure the repository is available on your local machine.

### 2. Create a Virtual Environment (Optional but Recommended)

```bash
python -m venv venv
source venv/bin/activate   # On macOS/Linux
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the Dataset
Download the dataset (https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction) and place the csv file in `Data` folder before training the model.

### 5. Train the Model
Open and run the notebook `LR_notebook.ipynb` from start to finish.

This will:
- load the dataset,
- train the logistic regression model,
- evaluate its performance,
- save the model as `model.joblib` in the folder TrainedOutput.

---

## Running the Project

ONLY TO BE DONE AFTER THE MODEL HAS BEEN TRAINED AND SAVED SUCCESSFULLY

### Option 1: Start the API Server
From the project root, run:

```bash
uvicorn api:app --reload
```

The API will be available at:
- `http://127.0.0.1:8000`

Useful endpoints:
- `GET /health` → checks whether the API is running
- `GET /metrics` → returns model-related metrics
- `POST /predict` → sends patient details and gets prediction output

### Option 2: Launch the Streamlit App
In another terminal, run:

```bash
streamlit run streamlit_app.py
```

The app will open in your browser, typically at:
- `http://localhost:8501`

---

## How to Use the App
1. Open the Streamlit dashboard.
2. Enter or update patient details.
3. Click **Predict Risk**.
4. The app will display:
   - risk category,
   - predicted probability,
   - model accuracy information.

---

## Expected Output
The application should show whether a patient is at:
- Low Risk
- Moderate Risk
- High Risk

The prediction result is based on the logistic regression model and the input values provided by the user.

---

## Screenshots

### Streamlit Interface
![Markdown Logo](dashboardShots/1.png " Basic Streamlit Interface")
### Prediction Result
![Markdown Logo](dashboardShots/2.png "Prediction Result")

---

## Troubleshooting
- If the API does not start, make sure `model.joblib` exists.
- If the Streamlit app cannot connect to the API, verify that the backend is running and that the API URL is correct.
- If the notebook fails, check that the dataset is present and correctly formatted.

---