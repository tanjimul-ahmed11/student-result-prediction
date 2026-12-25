# Student Result Prediction 🎓

A Machine Learning project that predicts a student's final exam marks
from study habits — built with **Python, NumPy, pandas and scikit-learn**.

## What this project does

- Generates a synthetic dataset of 1,000 students with NumPy
- Explores it with pandas (`describe()`, summary statistics)
- Trains three regression models: **Linear Regression**,
  **Decision Tree** and **Random Forest**
- Compares them with MAE, RMSE and R² score
- Shows which feature matters most (Random Forest feature importance)
- Saves the best model and an actual-vs-predicted chart
- Predicts marks + approximate grade for a new student

## Tech stack

- Python
- NumPy — data generation and array math
- pandas — dataset handling
- scikit-learn — models and evaluation
- Matplotlib — chart

## How to run

```bash
pip install -r requirements.txt
python generate_data.py   # creates data/student_results.csv
python train.py           # trains models, saves model.pkl + results.png
python predict.py         # predict marks interactively
```

## Features used

| Feature | Meaning |
|---|---|
| `study_hours` | Study hours per day |
| `attendance_pct` | Class attendance (%) |
| `previous_marks` | Previous exam marks (0–100) |
| `sleep_hours` | Sleep hours per day |
| `assignments_pct` | Assignments completed (%) |
| `final_marks` | Target: final exam marks (0–100) |

## What I learned

- Generating and exploring data with NumPy and pandas
- Regression with three different algorithms
- Why a single Decision Tree can overfit, and how Random Forest helps
- Feature importance — which habits affect results the most

## Future improvements

- Use a real student dataset
- Add subject-wise marks
- Build a small web UI for predictions
