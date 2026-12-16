#!/usr/bin/env bash
set -euo pipefail
: "${PROJECT:?Set PROJECT}"
region=${REGION:-asia-northeast1}
gcloud services enable compute.googleapis.com artifactregistry.googleapis.com run.googleapis.com iam.googleapis.com iap.googleapis.com secretmanager.googleapis.com monitoring.googleapis.com logging.googleapis.com bigquery.googleapis.com storage.googleapis.com --project="$PROJECT"
if ! gcloud artifacts repositories describe tradingyote --location="$region" --project="$PROJECT" >/dev/null 2>&1; then
  gcloud artifacts repositories create tradingyote --repository-format=docker --location="$region" --project="$PROJECT"
fi
gcloud beta services identity create --service=iap.googleapis.com --project="$PROJECT" --quiet
if ! gcloud secrets describe tradingyote-relay --project="$PROJECT" >/dev/null 2>&1; then
  openssl rand -hex 32 | tr -d '\n' | gcloud secrets create tradingyote-relay --data-file=- --replication-policy=automatic --project="$PROJECT"
fi
