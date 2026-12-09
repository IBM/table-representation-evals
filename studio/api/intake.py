"""Typed local CSV intake endpoints."""

import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from studio_data.record_import import RecordImportSpec, import_records, inspect_csv, preview_records
from studio_data.regression import RegressionImportSpec, preview_regression, import_regression
from studio_data.errors import InputValidationError


router = APIRouter(prefix="/api/datasets/records", tags=["dataset intake"])
regression_router = APIRouter(prefix="/api/datasets/regression", tags=["dataset intake"])
LOGGER = logging.getLogger(__name__)
FAILURE_DETAIL = (
    "Dataset intake could not complete. Your reviewed import may already be saved. "
    "Check the Studio server log, then preview the current files and mappings before retrying."
)


def _call(function, *args):
    try:
        return function(*args)
    except InputValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.public_detail) from exc
    except Exception as exc:
        LOGGER.exception("Dataset intake operation failed")
        raise HTTPException(status_code=500, detail=FAILURE_DETAIL) from exc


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
    return _call(preview_regression, body)


@regression_router.post("/import")
def publish_numeric(body: RegressionImport):
    return _call(import_regression, body.spec, body.expected_fingerprint)


@router.post("/inspect")
def inspect_source(body: CSVInspection):
    return _call(inspect_csv, body.csv_text, body.filename)


@router.post("/preview")
def preview(body: RecordImportSpec):
    return _call(preview_records, body)


@router.post("/import")
def publish(body: RecordImport):
    return _call(import_records, body.spec, body.expected_fingerprint)
