# Terraform: OCI Object Storage bucket for WaveFake QA Lakehouse
# ---------------------------------------------------------------
# Provisions a bucket in Oracle Cloud Infrastructure Object Storage
# with versioning enabled, no public access, and lifecycle rules.
# ---------------------------------------------------------------

terraform {
  required_version = ">= 1.6.0"

  required_providers {
    oci = {
      source  = "oracle/oci"
      version = ">= 5.0.0"
    }
  }
}

# Provider configuration: OCI uses instance principals or config file
# The compartment_id and auth profile are read from OCI config (~/.oci/config)
provider "oci" {}

# -----------------------------------------------------------------
# OCI Object Storage Bucket
# -----------------------------------------------------------------
resource "oci_objectstorage_bucket" "wavefake_audio_qa" {
  name          = "mlaad-audio-lakehouse"
  compartment_id = var.compartment_id
  defined_tags = {
    "project" = "wavefake-qc"
  }

  # Enable versioning for idempotent re-ingestion audit trail
  versioning {
    enabled = true
  }

  # Do NOT allow public access (removes bucket-level ACL-based public URLs)
  # This is the default for new buckets in OCI, but explicit for hardening
  # Public access can be re-enabled via OCI Console if needed for sharing
  is_publicly_accessible = false

  # Lifecycle rule: transition to cool storage after 30 days,
  # expire after 365 days (retention for audit/compliance)
  lifecycle_rules {
    enabled = true
    expire  = {
      enabled = true
    }
    move_to_cooler_storage_after_days = 30
  }

  # Bucket-level metadata
  display_name = "WaveFake Audio QA Lakehouse"
  description  = "Silver layer Parquet telemetry from WaveFake ingestion pipeline"
}

# -----------------------------------------------------------------
# IAM: Allow the ingestion pod/role to write to this bucket
# -----------------------------------------------------------------
# This resource depends on the bucket above; assumes an existing
# OCI Resource Principal or Instance Principal has been configured
# with the appropriate policy to allow write access to this bucket.
# Example IAM policy statement:
#
# Allow group <data-eng-writers> to manage objects in bucket "mlaad-audio-lakehouse"
# Allow group <data-eng-writers> to read objects in bucket "mlaad-audio-lakehouse"

# -----------------------------------------------------------------
# OCI Object Storage Namespace data source
# -----------------------------------------------------------------
data "oci_identity_compartment" "default" {
  name = var.compartment_name
}

output "oci_bucket_name" {
  description = "Name of the OCI bucket for WaveFake QA"
  value       = oci_objectstorage_bucket.wavefake_audio_qa.name
}

output "oci_bucket_ocid" {
  description = "OCID of the OCI bucket"
  value       = oci_objectstorage_bucket.wavefake_audio_qa.id
}