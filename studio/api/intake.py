"""Typed local CSV intake endpoints."""

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field

from studio_data.record_import import RecordImportSpec, import_records, inspect_csv, preview_records
from studio_data.regression import RegressionImportSpec, preview_regression, import_regression


router = APIRouter(prefix="/api/datasets/records", tags=["dataset intake"])
regression_router = APIRouter(prefix="/api/datasets/regression", tags=["dataset intake"])


class CSVInspection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    csv_text: str = Field(min_length=1, max_length=5_000_000)
    filename: str = Field(default="records.csv", max_length=256)


class RecordImport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    spec: RecordImportSpec
    expected_fingerprint: str = Field(pattern=r"^[a-f0-9]{64}$")


class RegressionImport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    spec: RegressionImportSpec
    expected_fingerprint: str = Field(pattern=r"^[a-f0-9]{64}$")


@regression_router.post("/preview")
def preview_numeric(body: RegressionImportSpec):
    return preview_regression(body)


@regression_router.post("/import")
def publish_numeric(body: RegressionImport):
    return import_regression(body.spec, body.expected_fingerprint)


@router.post("/inspect")
def inspect_source(body: CSVInspection):
    return inspect_csv(body.csv_text, body.filename)


@router.post("/preview")
def preview(body: RecordImportSpec):
    return preview_records(body)


@router.post("/import")
def publish(body: RecordImport):
    return import_records(body.spec, body.expected_fingerprint)
