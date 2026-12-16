terraform {
  required_version = ">= 1.7"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 7.20"
    }
  }
}
provider "google" {
  project = var.project
  region  = var.region
}
variable "project" { type = string }
variable "region" { default = "asia-northeast1" }
variable "operator" { type = string }
variable "tag" { type = string }
