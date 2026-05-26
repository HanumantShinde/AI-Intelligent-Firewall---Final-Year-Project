import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import numpy as np

MODEL_FILE = "xgb_firewall_model.pkl"
TEST_CSV = r"D:\data\MachineLearningCVE\Wednesday-workingHours.pcap_ISCX.csv"
LABEL_COLUMN = "Label"

# Load model
print("[+] Loading model...")
model = joblib.load(MODEL_FILE)
print("[+] Model loaded successfully")

# Load test CSV
print(f"[+] Loading test CSV from {TEST_CSV}...")
df = pd.read_csv(TEST_CSV)
df.columns = df.columns.str.strip()  # clean column names

# Align features
model_features = model.get_booster().feature_names
for col in model_features:
    if col not in df.columns:
        df[col] = 0
X_test = df[model_features]

# Encode labels
label_classes = ['BENIGN','DoS slowloris','DoS Slowhttptest','DoS Hulk','DoS GoldenEye','Heartbleed']
le = LabelEncoder()
le.classes_ = np.array(label_classes)  # fixed
y_test = le.transform(df[LABEL_COLUMN].values)

# Predict
print("[+] Predicting...")
y_pred = model.predict(X_test)

# Accuracy
acc = accuracy_score(y_test, y_pred)
print(f"[+] Accuracy: {acc*100:.2f}%")
