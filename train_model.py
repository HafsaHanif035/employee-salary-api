"""
train_model.py — Run this once locally to generate model.pkl and encoder files.
"""
import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# ── 1. Generate synthetic training data ───────────────────────────────────────
np.random.seed(42)
n = 800

education_levels = ["Bachelor", "Master", "PhD"]
job_roles = ["Engineer", "Manager", "Analyst", "Designer", "Scientist"]
salary_categories = ["Low", "Medium", "High"]

records = []
for _ in range(n):
    edu = np.random.choice(education_levels, p=[0.5, 0.35, 0.15])
    role = np.random.choice(job_roles)
    exp = np.random.randint(0, 30)
    hours = np.random.randint(30, 60)

    # Rule-based label with some noise
    score = 0
    if edu == "PhD":       score += 3
    elif edu == "Master":  score += 2
    else:                  score += 1

    if role in ["Manager", "Scientist"]: score += 2
    elif role == "Engineer":             score += 1

    score += exp * 0.2
    score += (hours - 40) * 0.1
    score += np.random.normal(0, 0.5)   # noise

    if score >= 6:   label = "High"
    elif score >= 4: label = "Medium"
    else:            label = "Low"

    records.append({
        "years_of_experience": exp,
        "education_level": edu,
        "job_role": role,
        "working_hours_per_week": hours,
        "salary_category": label
    })

df = pd.DataFrame(records)
print("Dataset shape:", df.shape)
print(df["salary_category"].value_counts())

# ── 2. Encode categorical features ────────────────────────────────────────────
le_education = LabelEncoder()
le_jobrole   = LabelEncoder()
le_salary    = LabelEncoder()

df["education_encoded"] = le_education.fit_transform(df["education_level"])
df["jobrole_encoded"]   = le_jobrole.fit_transform(df["job_role"])
df["salary_encoded"]    = le_salary.fit_transform(df["salary_category"])

# ── 3. Train / test split ─────────────────────────────────────────────────────
X = df[["years_of_experience", "education_encoded", "jobrole_encoded", "working_hours_per_week"]]
y = df["salary_encoded"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ── 4. Train model ────────────────────────────────────────────────────────────
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le_salary.classes_))

# ── 5. Save artefacts ─────────────────────────────────────────────────────────
pickle.dump(clf,          open("model.pkl",        "wb"))
pickle.dump(le_education, open("le_education.pkl", "wb"))
pickle.dump(le_jobrole,   open("le_jobrole.pkl",   "wb"))
pickle.dump(le_salary,    open("le_salary.pkl",    "wb"))

print("\nSaved: model.pkl, le_education.pkl, le_jobrole.pkl, le_salary.pkl")