# Workflow-CI (Kriteria 3 - Advance)

Repositori **Kriteria 3 (Advance)** untuk submission akhir kelas *Membangun Sistem Machine Learning* (Dicoding).

## Fitur CI/CD
- Melatih ulang model **IBM Telco Customer Churn** menggunakan **MLflow Project** (`MLProject/`).
- Menyimpan artefak model & evaluasi (`model/`, `training_confusion_matrix.png`, `roc_curve.png`, `metric_info.json`, `classification_report.txt`) ke **repositori GitHub yang sama** (`artifacts/latest_model/`) dan **GitHub Actions Artifacts**.
- Membangun Docker Image menggunakan **`mlflow models build-docker`** dan melakukan push ke **Docker Hub**: `https://hub.docker.com/r/afukngerjainprototype/telco-churn`.

## Struktur Folder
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
├── artifacts/latest_model/   (dibuat otomatis oleh GitHub Actions)
├── docker_hub_link.txt
└── README.md
```

## Konfigurasi GitHub Secrets (Wajib)
Tambahkan secrets berikut di **Settings → Secrets and variables → Actions**:
- `DOCKER_HUB_USERNAME`: `afukngerjainprototype`
- `DOCKER_HUB_ACCESS_TOKEN`: Personal Access Token Docker Hub (izin *Read & Write*)

## Menjalankan Model dari Docker Hub (Lokal)
```bash
docker pull afukngerjainprototype/telco-churn:latest
docker run -d -p 5005:8080 --name telco-churn-hub afukngerjainprototype/telco-churn:latest
```
