deployment_name = "boston_housing"
project_id      = "boston_housing-423211"
region          = "europe-west4"
zone            = "europe-west4-a"

image_name              = "europe-west4-docker.pkg.dev/boston_housing-423211/boston_housing-project/boston_housing:v1"
image_cpu_count               = "1"
image_maximum_memory_limit    = "512Mi"
image_container_port          = 80
image_maximum_instances_count = 4

resource_labels = {
  goog-solutions-console-deployment-name : "boston_housing"
  goog-solutions-console-solution-id : "boston_housing_application_v1"
}