"""Predict one student's final marks with the trained model."""
import pickle

import numpy as np

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

print("Enter student details:")
values = np.array([[
    float(input("Study hours per day: ")),
    float(input("Attendance (%): ")),
    float(input("Previous exam marks (0-100): ")),
    float(input("Sleep hours per day: ")),
    float(input("Assignments completed (%): ")),
]])

marks = float(np.clip(model.predict(values)[0], 0, 100))
grade = ("A+" if marks >= 80 else "A" if marks >= 70 else
         "B" if marks >= 60 else "C" if marks >= 50 else
         "D" if marks >= 40 else "F")
print(f"\nPredicted final marks: {marks:.1f} / 100  (approx. grade {grade})")
