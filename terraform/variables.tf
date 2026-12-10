# Variables for Terraform
variable "compartment_id" {
  description = "OCID of the OCI compartment"
  type        = string
  default     = null
}

variable "compartment_name" {
  description = "Name of the OCI compartment"
  type        = string
  default     = "default"
}