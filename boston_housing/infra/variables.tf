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

variable "deployment_name" {
  description = "The name of this particular deployment."
  type        = string
}

variable "project_id" {
  description = "The project identifier used for deployment."
  type        = string
}

variable "region" {
  description = "The Compute Region to deploy to."
  type        = string
}

variable "zone" {
  description = "The Compute Zone to deploy to."
  type        = string
}

variable "image_name" {
  description = "The name of the Docker API image including the tag."
  type        = string
}

variable "image_cpu_count" {
  description = "The number of CPUs that the API Cloud Run service will use. Defaults to 1 CPU."
  type        = string
  default     = "1"
}

variable "image_maximum_memory_limit" {
  description = "The maximum memory limit of the API Cloud Run service. Defaults to maxmimum memory limit of 512 mebibyte (MiB)."
  type        = string
  default     = "512Mi"
}

variable "image_container_port" {
  description = "The API container port."
  type        = number
}

variable "image_maximum_instances_count" {
  description = "The maximum automatic scaling instances count of the API Cloud Run service."
  type        = number
  default     = 8
}

}

variable "resource_labels" {
  description = "A map of labels to apply to contained resources."
  type        = map(string)
}