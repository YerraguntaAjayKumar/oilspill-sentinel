from pydantic import AwareDatetime, BaseModel, Field, FiniteFloat


class DriftRequest(BaseModel):
    latitude: FiniteFloat = Field(gt=-90, lt=90)
    longitude: FiniteFloat = Field(ge=-180, le=180)
    observed_at: AwareDatetime
    target_at: AwareDatetime
    current_east: FiniteFloat
    current_north: FiniteFloat
    wind_east: FiniteFloat
    wind_north: FiniteFloat
    windage: FiniteFloat = Field(default=0.03, ge=0, le=1)
