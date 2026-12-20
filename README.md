# Workflow-CI - Telco Customer Churn

Pipeline Continuous Integration (CI) menggunakan **MLflow Project**, **GitHub Actions**, dan **Docker Hub** untuk otomatisasi *retraining* serta pengemasan model klasifikasi **IBM Telco Customer Churn** oleh **Afiq Dzakwan Anasti**.

## Alur Pipeline CI
1. Menjalankan pelatihan ulang model melalui `mlflow run MLProject --env-manager=local`.
2. Menyimpan artefak model dan hasil evaluasi (`model/`, `training_confusion_matrix.png`, `roc_curve.png`, `metric_info.json`, `classification_report.txt`) ke direktori `artifacts/latest_model/` di repositori ini serta sebagai GitHub Actions Artifact.
3. Membangun Docker image model menggunakan `mlflow models build-docker` dan mengunggahnya ke Docker Hub (`afukngerjainprototype/telco-churn`).

## Struktur Direktori
```text
Workflow-CI/
├── .github/workflows/ci.yml
├── MLProject/
│   ├── MLProject
│   ├── conda.yaml
│   ├── modelling.py
│   └── telco_churn_preprocessing/
│       ├── train_processed.csv
│       └── test_processed.csv
├── artifacts/latest_model/
├── docker_hub_link.txt
└── README.md
```

## Tautan Docker Hub
`https://hub.docker.com/r/afukngerjainprototype/telco-churn`

Menjalankan container secara lokal:
```bash
docker pull afukngerjainprototype/telco-churn:latest
docker run -d -p 5005:8080 --name telco-churn-hub afukngerjainprototype/telco-churn:latest
```
