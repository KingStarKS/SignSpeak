import csv
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle

# --- Load the dataset ---
data = []
labels = []

with open("dataset.csv", newline='') as f:
    reader = csv.reader(f)
    next(reader)  # skip the header row

    for row in reader:
        data.append([float(x) for x in row[:-1]])  # first 63 columns = landmark numbers
        labels.append(row[-1])                       # last column = label (a or b)

# Convert to numpy arrays (format sklearn needs)
data = np.array(data)
labels = np.array(labels)

print(f"Dataset loaded: {len(data)} samples")
print(f"Labels found: {set(labels)}")

# --- Split into training and testing ---
# 80% of data used to train, 20% used to test accuracy
X_train, X_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, random_state=42
)

print(f"\nTraining samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# --- Train the model ---
print("\nTraining model...")

model = RandomForestClassifier(
    n_estimators=100,   # uses 100 decision trees and combines their answers
    random_state=42     # makes results reproducible
)

model.fit(X_train, y_train)  # this is where the actual learning happens

# --- Test the model ---
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print(f"Model accuracy: {accuracy * 100:.2f}%")

# --- Save the model ---
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\nModel saved as model.pkl")
print("Ready for Phase 5!")