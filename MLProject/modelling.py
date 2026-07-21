"""
modelling.py (versi Workflow-CI)
Melatih model machine learning (Scikit-Learn) menggunakan MLflow, dijalankan
otomatis oleh GitHub Actions lewat `mlflow run`. Tracking disimpan lokal
ke folder ./mlruns (artefak) di dalam runner, tidak bergantung pada server manapun.
"""

import pandas as pd
import mlflow
from sklearn.ensemble import RandomForestClassifier

# Catatan: Saat dijalankan lewat `mlflow run`, MLflow sudah otomatis membuat
# experiment & active run sendiri (jangan panggil set_experiment/start_run lagi
# di sini, karena akan konflik dengan run ID yang sudah disiapkan oleh `mlflow run`).

# 2. Load data hasil preprocessing
train_df = pd.read_csv("namadataset_preprocessing/train.csv")
test_df = pd.read_csv("namadataset_preprocessing/test.csv")

X_train = train_df.drop(columns=["target"])
y_train = train_df["target"]
X_test = test_df.drop(columns=["target"])
y_test = test_df["target"]

# 3. Aktifkan autolog dari MLflow (WAJIB untuk level Basic)
mlflow.sklearn.autolog()

# 4. Training model
# Catatan: `mlflow run` sudah otomatis membuka satu active run, jadi di sini
# TIDAK perlu memanggil mlflow.start_run() lagi (akan konflik run ID).
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    random_state=42
)
model.fit(X_train, y_train)

acc = model.score(X_test, y_test)
print(f"Test Accuracy: {acc:.4f}")
print("Training selesai. Artefak MLflow tersimpan di folder ./mlruns.")
