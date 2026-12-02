"""Request / response models for the A/B testing API."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, model_validator


class ProportionTestRequest(BaseModel):
    control_users: int = Field(..., gt=0, examples=[50229])
    control_conversions: int = Field(..., ge=0, examples=[5863])
    treatment_users: int = Field(..., gt=0, examples=[49771])
    treatment_conversions: int = Field(..., ge=0, examples=[6212])
    alpha: float = Field(0.05, gt=0, lt=0.5)
    include_bayesian: bool = True

    @model_validator(mode="after")
    def conversions_not_above_users(self):
        if self.control_conversions > self.control_users or self.treatment_conversions > self.treatment_users:
            raise ValueError("conversions cannot exceed users")
        return self


class MeanTestRequest(BaseModel):
    control_mean: float = Field(..., examples=[7.02])
    control_std: float = Field(..., gt=0, examples=[24.1])
    control_users: int = Field(..., gt=1, examples=[50229])
    treatment_mean: float = Field(..., examples=[7.51])
    treatment_std: float = Field(..., gt=0, examples=[25.0])
    treatment_users: int = Field(..., gt=1, examples=[49771])
    alpha: float = Field(0.05, gt=0, lt=0.5)


class SRMRequest(BaseModel):
    control_users: int = Field(..., ge=0, examples=[50229])
    treatment_users: int = Field(..., ge=0, examples=[49771])
    expected_ratio: float = Field(0.5, gt=0, lt=1)


class SampleSizeRequest(BaseModel):
    baseline_rate: float = Field(..., gt=0, lt=1, examples=[0.117])
    mde_relative: float = Field(..., examples=[0.05], description="Relative lift to detect, e.g. 0.05 = +5%")
    alpha: float = Field(0.05, gt=0, lt=0.5)
    power: float = Field(0.8, gt=0.5, lt=1)
    ratio: float = Field(1.0, gt=0, description="treatment users / control users")
    daily_traffic: Optional[int] = Field(None, gt=0, examples=[4800])
    traffic_share: float = Field(1.0, gt=0, le=1, description="Share of traffic in the experiment")


class HealthResponse(BaseModel):
    status: str
    version: str
    dataset_loaded: bool
