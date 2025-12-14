import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# ==============================
# 1. Column names for NSL-KDD
# ==============================
columns = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes",
    "land","wrong_fragment","urgent","hot","num_failed_logins",
    "logged_in","num_compromised","root_shell","su_attempted","num_root",
    "num_file_creations","num_shells","num_access_files","num_outbound_cmds",
    "is_host_login","is_guest_login","count","srv_count","serror_rate",
    "srv_serror_rate","rerror_rate","srv_rerror_rate","same_srv_rate",
    "diff_srv_rate","srv_diff_host_rate","dst_host_count","dst_host_srv_count",
    "dst_host_same_srv_rate","dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate",
    "dst_host_serror_rate","dst_host_srv_serror_rate",
    "dst_host_rerror_rate","dst_host_srv_rerror_rate",
    "label","difficulty"
]

# ==============================
# 2. Load datasets
# ==============================
train_df = pd.read_csv("data/KDDTrain+.txt", names=columns)
test_df  = pd.read_csv("data/KDDTest+.txt", names=columns)

print("Train shape:", train_df.shape)
print("Test shape :", test_df.shape)

# ==============================
# 3. Attack category mapping
# ==============================
attack_mapping = {
    # DoS
    "neptune":"dos","smurf":"dos","back":"dos","teardrop":"dos","pod":"dos","land":"dos",
    # Probe
    "satan":"probe","ipsweep":"probe","portsweep":"probe","nmap":"probe",
    # R2L
    "guess_passwd":"r2l","ftp_write":"r2l","imap":"r2l","phf":"r2l",
    "multihop":"r2l","warezmaster":"r2l","warezclient":"r2l","spy":"r2l",
    # U2R
    "buffer_overflow":"u2r","rootkit":"u2r","perl":"u2r","loadmodule":"u2r"
}

def map_attack(label):
    if label == "normal":
        return "normal"
    return attack_mapping.get(label, "normal")

train_df["attack_type"] = train_df["label"].apply(map_attack)
test_df["attack_type"] = test_df["label"].apply(map_attack)

print("\nAttack category distribution (Train):")
print(train_df["attack_type"].value_counts())

# ==============================
# 4. Encode categorical features
# ==============================
categorical_cols = ["protocol_type", "service", "flag"]

for col in categorical_cols:
    le = LabelEncoder()
    train_df[col] = le.fit_transform(train_df[col])
    test_df[col] = le.transform(test_df[col])

print("\nAttack categories in TRAIN:", train_df["attack_type"].unique())
print("Attack categories in TEST :", test_df["attack_type"].unique())


# ==============================
# 5. Encode target labels
# ==============================
target_encoder = LabelEncoder()
y_train = target_encoder.fit_transform(train_df["attack_type"])
y_test  = target_encoder.transform(test_df["attack_type"])

# ==============================
# 6. Feature selection
# ==============================
X_train = train_df.drop(columns=["label","difficulty","attack_type"])
X_test  = test_df.drop(columns=["label","difficulty","attack_type"])

# ==============================
# 7. Train Random Forest Model
# ==============================
rf_model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced_subsample",
    max_depth=25
)

rf_model.fit(X_train, y_train)

# ==============================
# 8. Evaluation
# ==============================
y_pred = rf_model.predict(X_test)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=target_encoder.classes_
))

# ==============================
# 9. Save the model
# ==============================
import joblib

# Save model and encoders
joblib.dump(rf_model, "model/ids_rf_model.pkl")
joblib.dump(target_encoder, "model/target_encoder.pkl")

print("\nModel and encoders saved successfully.")

# ==============================
# 10. Final
# ==============================

import pandas as pd

feature_importance = pd.DataFrame({
    "feature": X_train.columns,
    "importance": rf_model.feature_importances_
}).sort_values(by="importance", ascending=False)

print("\nTop 10 Important Features:")
print(feature_importance.head(10))
