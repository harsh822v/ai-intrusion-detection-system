import pandas as pd

# Column names for NSL-KDD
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

# Load datasets
train_df = pd.read_csv("data/KDDTrain+.txt", names=columns)
test_df  = pd.read_csv("data/KDDTest+.txt", names=columns)

# Basic verification
print("Train shape:", train_df.shape)
print("Test shape :", test_df.shape)

print("\nFirst 5 rows:")
print(train_df.head())

# Convert labels to binary
train_df["label"] = train_df["label"].apply(
    lambda x: 0 if x == "normal" else 1
)

test_df["label"] = test_df["label"].apply(
    lambda x: 0 if x == "normal" else 1
)

# Verify conversion
print("\nLabel distribution (Train):")
print(train_df["label"].value_counts())

print("\nLabel distribution (Test):")
print(test_df["label"].value_counts())

from sklearn.preprocessing import LabelEncoder, StandardScaler  

categorical_cols = ["protocol_type", "service", "flag"]

for col in categorical_cols:
    le = LabelEncoder()
    train_df[col] = le.fit_transform(train_df[col])
    test_df[col] = le.transform(test_df[col]) 

print("\nEncoded categorical feature samples:")
print(train_df[categorical_cols].head())

X_train = train_df.drop(columns = ["label", "difficulty"],axis = 1)
y_train = train_df["label"]

X_test = test_df.drop(columns = ["label", "difficulty"],axis = 1)
y_test = test_df["label"]

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nScaled feature sample:")
print(X_train_scaled[:2])

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train_scaled,y_train)

y_pred = rf_model.predict(X_test_scaled)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test,y_pred))

print("\nClassification Report:")
print(classification_report(y_test,y_pred))