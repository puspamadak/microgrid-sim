"""Electrical component parameters with explicit units and operating bounds."""

from pydantic import BaseModel, ConfigDict, Field, model_validator


class BatterySpec(BaseModel):
    """Battery ratings; power is kW, energy is kWh, efficiency and SOC are fractions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    capacity_kwh: float = Field(gt=0)
    max_charge_power_kw: float = Field(gt=0)
    max_discharge_power_kw: float = Field(gt=0)
    charge_efficiency: float = Field(gt=0, le=1)
    discharge_efficiency: float = Field(gt=0, le=1)
    min_soc: float = Field(ge=0, lt=1)
    max_soc: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def validate_soc_range(self) -> "BatterySpec":
        if self.min_soc >= self.max_soc:
            raise ValueError("min_soc must be less than max_soc")
        return self
