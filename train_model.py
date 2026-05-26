import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
import json
import joblib
import time

# =========================
# Configuration
# =========================
csv_files = [
    r"D:\data\MachineLearningCVE\Monday-WorkingHours.pcap_ISCX.csv",
    r"D:\data\MachineLearningCVE\Tuesday-WorkingHours.pcap_ISCX.csv",
    r"D:\data\MachineLearningCVE\Wednesday-workingHours.pcap_ISCX.csv",
    r"D:\data\MachineLearningCVE\Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    r"D:\data\MachineLearningCVE\Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    r"D:\data\MachineLearningCVE\Friday-WorkingHours-Morning.pcap_ISCX.csv",
    r"D:\data\MachineLearningCVE\Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    r"D:\data\MachineLearningCVE\Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
]

# =========================
# Load and combine CSVs
# =========================
print("[+] Loading CSV files...")
df_list = []
for file in csv_files:
    try:
        print(f"  Loading: {file}")
        df = pd.read_csv(file, low_memory=False)
        df_list.append(df)
    except Exception as e:
        print(f"  [!] Skipped {file}: {e}")

data = pd.concat(df_list, ignore_index=True)
print(f"[+] Combined dataset shape: {data.shape}")

# =========================
# Clean column names
# =========================
data.columns = data.columns.str.strip().str.lower().str.replace(' ', '_')

# =========================
# Detect label column
# =========================
label_column = None
for col in data.columns:
    if "label" in col.lower():
        label_column = col
        break

if label_column is None:
    raise ValueError("No label column found!")

print(f"[+] Label column: '{label_column}'")
print(f"[+] Label distribution:\n{data[label_column].value_counts()}\n")

# =========================
# FIX 1: Smart Sampling (keeps class balance)
# Instead of random 30%, we cap each class at 50,000 samples
# This prevents BENIGN from drowning out attacks
# =========================
print("[+] Applying balanced sampling...")
df_sampled = (
    data.groupby(label_column, group_keys=False)
    .apply(lambda x: x.sample(min(len(x), 50000), random_state=42))
)
print(f"[+] Balanced sample shape: {df_sampled.shape}")
print(f"[+] Class counts after sampling:\n{df_sampled[label_column].value_counts()}\n")

# =========================
# Prepare features
# =========================
X = df_sampled.drop(columns=[label_column])
y = df_sampled[label_column]

# Remove non-numeric columns
X = X.select_dtypes(include=[np.number])

# Replace inf and NaN
X.replace([np.inf, -np.inf], np.nan, inplace=True)
X.fillna(0, inplace=True)

# =========================
# Encode labels
# =========================
le = LabelEncoder()
y_encoded = le.fit_transform(y)
print("[+] Classes found:", list(le.classes_))

# =========================
# Train/test split
# =========================
X_train, X_val, y_train, y_val = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)
print(f"[+] Train: {X_train.shape}, Val: {X_val.shape}")

# =========================
# FIX 2: Sample weights to handle remaining imbalance
# =========================
sample_weights = compute_sample_weight(class_weight='balanced', y=y_train)

# =========================
# FIX 3: Tuned XGBoost (not default settings)
# =========================
print("[+] Training XGBoost with tuned parameters...")
start_time = time.time()

clf = XGBClassifier(
    n_estimators=300,        # more trees than default 100
    max_depth=8,             # controlled depth to avoid overfitting
    learning_rate=0.05,      # slower learning = better generalization
    subsample=0.8,           # use 80% of data per tree
    colsample_bytree=0.8,    # use 80% of features per tree
    min_child_weight=5,      # prevents learning from tiny samples
    use_label_encoder=False,
    eval_metric="mlogloss",
    objective="multi:softmax",
    num_class=len(le.classes_),
    n_jobs=-1,
    random_state=42,
    early_stopping_rounds=20
)

clf.fit(
    X_train, y_train,
    sample_weight=sample_weights,
    eval_set=[(X_val, y_val)],
    verbose=50  # print every 50 rounds
)

end_time = time.time()
print(f"[+] Training done in {(end_time - start_time)/60:.2f} minutes")

# =========================
# Evaluate
# =========================
y_pred = clf.predict(X_val)
acc = accuracy_score(y_val, y_pred)
print(f"\n[+] Validation Accuracy: {acc*100:.2f}%")

unique_labels = np.unique(y_val)
print("\n[+] Classification Report:")
print(classification_report(
    y_val,
    y_pred,
    labels=unique_labels,
    target_names=le.inverse_transform(unique_labels)
))

# =========================
# Save model + label encoder + features
# =========================
joblib.dump(clf, "xgb_firewall_model.pkl")
joblib.dump(le, "label_encoder.pkl")   # <-- saves label encoder too (fixes evaluate_model bug)

features = list(X.columns)
with open("feature_list.json", "w") as f:
    json.dump(features, f)

print("\n[+] Saved: xgb_firewall_model.pkl")
print("[+] Saved: label_encoder.pkl")
print("[+] Saved: feature_list.json")
print("\n[+] Training complete!")