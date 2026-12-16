data "google_project" "current" { project_id = var.project }
variable "zone_suffix" { default = "b" }
variable "machine_type" { default = "c3-highcpu-4" }
variable "tier_1" { default = false }
variable "notification_channels" {
  type    = list(string)
  default = []
}
locals {
  repo      = "${var.region}-docker.pkg.dev/${var.project}/tradingyote"
  engine    = "${local.repo}/engine:${var.tag}"
  dashboard = "${local.repo}/dashboard:${var.tag}"
  zone      = "${var.region}-${var.zone_suffix}"
}
resource "google_service_account" "engine" { account_id = "tradingyote-engine" }
resource "google_service_account" "web" { account_id = "tradingyote-web" }
resource "google_project_iam_member" "telemetry" {
  for_each = toset(["roles/logging.logWriter", "roles/monitoring.metricWriter"])
  project  = var.project
  role     = each.value
  member   = "serviceAccount:${google_service_account.engine.email}"
}
resource "google_artifact_registry_repository_iam_member" "images" {
  location   = var.region
  repository = "tradingyote"
  role       = "roles/artifactregistry.reader"
  member     = "serviceAccount:${google_service_account.engine.email}"
}
resource "google_secret_manager_secret" "exchange" {
  for_each  = toset(["key", "secret"])
  secret_id = "tradingyote-binance-${each.value}"
  replication {
    auto {}
  }
}
# The relay token is provisioned separately to keep its payload out of state.
resource "google_secret_manager_secret_iam_member" "relay" {
  for_each  = { vm = google_service_account.engine.email, ui = google_service_account.web.email }
  secret_id = "tradingyote-relay"
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${each.value}"
}
resource "google_storage_bucket" "data" {
  for_each                    = toset(["ticks", "models"])
  name                        = "${var.project}-tradingyote-${each.value}"
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  versioning { enabled = true }
  dynamic "lifecycle_rule" {
    for_each = each.key == "ticks" ? [1] : []
    content {
      condition { age = 90 }
      action { type = "Delete" }
    }
  }
}
resource "google_storage_bucket_iam_member" "engine" {
  for_each = { ticks = "roles/storage.objectCreator", models = "roles/storage.objectViewer" }
  bucket   = google_storage_bucket.data[each.key].name
  role     = each.value
  member   = "serviceAccount:${google_service_account.engine.email}"
}
resource "terraform_data" "model" { input = filesha256("${path.module}/../../ml/alpha.onnx") }
resource "google_storage_bucket_object" "model" {
  name     = "alpha.onnx"
  source   = "${path.module}/../../ml/alpha.onnx"
  bucket   = google_storage_bucket.data["models"].name
  metadata = { sha256 = filesha256("${path.module}/../../ml/alpha.onnx") }
  lifecycle { replace_triggered_by = [terraform_data.model] }
}
resource "google_bigquery_dataset" "history" {
  dataset_id                  = "tradingyote"
  location                    = var.region
  default_table_expiration_ms = 7776000000
}
resource "google_logging_project_sink" "history" {
  name                   = "tradingyote-events"
  destination            = "bigquery.googleapis.com/projects/${var.project}/datasets/${google_bigquery_dataset.history.dataset_id}"
  filter                 = "resource.type=\"gce_instance\" AND log_id(\"tradingyote\") AND (jsonPayload.event=\"fill\" OR jsonPayload.event=\"equity\")"
  unique_writer_identity = true
  bigquery_options { use_partitioned_tables = true }
}
resource "google_bigquery_dataset_iam_member" "export" {
  dataset_id = google_bigquery_dataset.history.dataset_id
  role       = "roles/bigquery.dataEditor"
  member     = google_logging_project_sink.history.writer_identity
}
resource "google_compute_network" "net" {
  name                    = "tradingyote"
  auto_create_subnetworks = false
}
resource "google_compute_subnetwork" "subnets" {
  for_each                 = { engine = "10.72.0.0/24", web = "10.72.1.0/24" }
  name                     = "tradingyote-${each.key}"
  ip_cidr_range            = each.value
  network                  = google_compute_network.net.id
  private_ip_google_access = true
}
resource "google_compute_firewall" "private" {
  name                    = "tradingyote-private-relay"
  network                 = google_compute_network.net.name
  source_ranges           = [google_compute_subnetwork.subnets["web"].ip_cidr_range]
  target_service_accounts = [google_service_account.engine.email]
  allow {
    protocol = "tcp"
    ports    = ["8787"]
  }
}
resource "google_compute_instance" "engine" {
  name                      = "tradingyote-engine"
  machine_type              = var.machine_type
  zone                      = local.zone
  allow_stopping_for_update = true
  boot_disk {
    initialize_params {
      image = "projects/debian-cloud/global/images/family/debian-12"
      size  = 50
      type  = "pd-balanced"
    }
  }
  network_interface {
    subnetwork = google_compute_subnetwork.subnets["engine"].id
    nic_type   = "GVNIC"
    access_config { network_tier = "PREMIUM" }
  }
  network_performance_config {
    total_egress_bandwidth_tier = var.tier_1 ? "TIER_1" : "DEFAULT"
  }
  service_account {
    email  = google_service_account.engine.email
    scopes = ["cloud-platform"]
  }
  metadata = { enable-oslogin = "TRUE", block-project-ssh-keys = "TRUE" }
  metadata_startup_script = templatefile("${path.module}/startup.sh.tftpl", {
    engine = local.engine, dashboard = local.dashboard, region = var.region, project = var.project,
    ticks  = google_storage_bucket.data["ticks"].name, models = google_storage_bucket.data["models"].name
  })
  depends_on = [google_artifact_registry_repository_iam_member.images, google_secret_manager_secret_iam_member.relay, google_storage_bucket_object.model, google_storage_bucket_iam_member.engine]
}
resource "google_cloud_run_v2_service" "dashboard" {
  name                = "tradingyote"
  location            = var.region
  iap_enabled         = true
  deletion_protection = false
  template {
    service_account = google_service_account.web.email
    timeout         = "3600s"
    scaling { max_instance_count = 3 }
    vpc_access {
      egress = "PRIVATE_RANGES_ONLY"
      network_interfaces {
        network    = google_compute_network.net.name
        subnetwork = google_compute_subnetwork.subnets["web"].name
      }
    }
    containers {
      image = local.dashboard
      env {
        name  = "RELAY_URL"
        value = "ws://${google_compute_instance.engine.network_interface[0].network_ip}:8787/ws"
      }
      env {
        name = "RELAY_KEY"
        value_source {
          secret_key_ref {
            secret  = "tradingyote-relay"
            version = "latest"
          }
        }
      }
    }
  }
  depends_on = [google_secret_manager_secret_iam_member.relay]
}
resource "google_cloud_run_v2_service_iam_member" "iap" {
  name     = google_cloud_run_v2_service.dashboard.name
  location = var.region
  role     = "roles/run.invoker"
  member   = "serviceAccount:service-${data.google_project.current.number}@gcp-sa-iap.iam.gserviceaccount.com"
}
resource "google_iap_web_cloud_run_service_iam_member" "operator" {
  cloud_run_service_name = google_cloud_run_v2_service.dashboard.name
  location               = var.region
  role                   = "roles/iap.httpsResourceAccessor"
  member                 = "user:${var.operator}"
}
resource "google_monitoring_alert_policy" "health" {
  for_each = {
    latency    = "max(yote_decision_p99_us) > 100"
    disconnect = "min(yote_connected) < 1 or absent(yote_connected)"
    drawdown   = "max(yote_drawdown) > 20"
    halt       = "max(yote_killed) > 0"
  }
  display_name          = "TradingYote ${each.key}"
  combiner              = "OR"
  notification_channels = var.notification_channels
  conditions {
    display_name = each.key
    condition_prometheus_query_language {
      query               = each.value
      duration            = "60s"
      evaluation_interval = "30s"
    }
  }
}
output "dashboard_url" { value = google_cloud_run_v2_service.dashboard.uri }
