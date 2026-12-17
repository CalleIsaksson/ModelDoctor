"""Compatibility import for clients of the original Python API."""

from src.modeldoctor.api.web_service import ModelDoctorService, prepare_upload, report_for_log

__all__ = ["ModelDoctorService", "prepare_upload", "report_for_log"]
