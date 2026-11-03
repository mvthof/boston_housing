/**
 * Copyright 2021 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

data "google_project" "boston_housing_project" {
  project_id = var.project_id
}

locals {
  image      = var.image
}

module "project-services" {
  source  = "terraform-google-modules/project-factory/google//modules/project_services"
  version = "~> 15.0"

  project_id = var.project_id

  enable_apis                 = true
  disable_services_on_destroy = false
  disable_dependent_services  = false

  activate_apis = [
    "compute.googleapis.com",
    "cloudapis.googleapis.com",
    "cloudbuild.googleapis.com",
    "run.googleapis.com",
    "servicenetworking.googleapis.com",
    "sql-component.googleapis.com",
    "sqladmin.googleapis.com",
    "storage.googleapis.com",
    "vpcaccess.googleapis.com",
  ]
}

resource "google_service_account" "service_account" {
  project      = var.project_id
  account_id   = "${var.deployment_name}-run-sa"
  display_name = "The Service Account for Cloud Run."
}

resource "google_project_iam_member" "project" {
  project  = data.google_project.text_analytics_project.number
  for_each = toset(var.iam_service_account_user_roles_list)
  role     = each.key
  member   = "serviceAccount:${google_service_account.service_account.email}"
}

resource "google_compute_network" "default" {
  project = var.project_id
  name    = "cr-static-ip-network"
}

resource "google_compute_subnetwork" "default" {
  project       = var.project_id
  name          = "cr-static-ip"
  region        = var.region
  network       = google_compute_network.default.id
  ip_cidr_range = "10.124.0.0/28"

  log_config {
    aggregation_interval = "INTERVAL_15_MIN"
    flow_sampling        = 0.025
    metadata             = "INCLUDE_ALL_METADATA"
  }
}

resource "google_project_service" "vpc" {
  project            = var.project_id
  provider           = google-beta
  service            = "vpcaccess.googleapis.com"
  disable_on_destroy = false
}

resource "google_vpc_access_connector" "default" {
  name    = "cr-connector"
  project = var.project_id
  region  = var.region

  subnet {
    name = google_compute_subnetwork.default.name
  }

  depends_on = [google_project_service.vpc]
}

resource "google_compute_router" "default" {
  name    = "cr-static-ip-router"
  project = var.project_id
  region  = google_compute_subnetwork.default.region
  network = google_compute_network.default.name
}

resource "google_compute_address" "default" {
  name         = "cr-static-ip-address"
  project      = var.project_id
  region       = google_compute_subnetwork.default.region
  address_type = "EXTERNAL"
  description  = "Reserve a static IP address."
}

resource "google_compute_router_nat" "default" {
  name    = "cr-static-nat"
  project = var.project_id
  region  = google_compute_subnetwork.default.region
  router  = google_compute_router.default.name

  nat_ip_allocate_option = "MANUAL_ONLY"
  nat_ips                = [google_compute_address.default.self_link]

  source_subnetwork_ip_ranges_to_nat = "LIST_OF_SUBNETWORKS"
  subnetwork {
    name                    = google_compute_subnetwork.default.id
    source_ip_ranges_to_nat = ["ALL_IP_RANGES"]
  }

  log_config {
    enable = true
    filter = "ERRORS_ONLY"
  }
}

resource "google_cloud_run_v2_service" "api" {
  name     = "${var.deployment_name}-api"
  location = var.region
  client   = "terraform"
  project  = var.project_id
  ingress  = "INGRESS_TRAFFIC_ALL"

  depends_on = [
    google_sql_user.users
  ]

  template {
    service_account = google_service_account.service_account.email
    labels          = var.resource_labels
    }
    containers {
      image = local.image
      ports {
        container_port = var.api_container_port
      }
      resources {
        limits = {
          cpu    = var.api_cpu_count
          memory = var.api_maximum_memory_limit
        }
      }
    }
    scaling {
      min_instance_count = 0
      max_instance_count = var.api_maximum_instances_count
    }
    vpc_access {
      connector = google_vpc_access_connector.default.id
      egress    = "ALL_TRAFFIC"
    }
  }
}

resource "google_cloud_run_v2_service" "project" {
  name     = "${var.deployment_name}-project"
  location = var.region
  client   = "terraform"
  project  = var.project_id

  template {
    service_account = google_service_account.service_account.email
    labels          = var.resource_labels
    containers {
      image = local.image
      ports {
        container_port = var.image_container_port
      }
      resources {
        limits = {
          cpu    = var.image_cpu_count
          memory = var.image_maximum_memory_limit
        }
      }
      env {
        name  = "api_base_address"
        value = google_cloud_run_v2_service.api.uri
      }
    }
    scaling {
      min_instance_count = 0
      max_instance_count = var.image_maximum_instances_count
    }
  }
}

resource "google_cloud_run_service_iam_member" "noauth_project" {
  location = google_cloud_run_v2_service.project.location
  project  = google_cloud_run_v2_service.project.project
  service  = google_cloud_run_v2_service.project.name
  role     = "roles/run.invoker"
  member   = "allUsers"
}