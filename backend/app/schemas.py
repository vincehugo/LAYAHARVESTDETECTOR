from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field, model_validator

Veggie = Literal["tomato", "chili", "pepper"]
State = Literal["ripe", "unripe", "damaged"]
Overall = Literal["ready", "not_ready", "mixed", "damaged", "retake"]
SummarySource = Literal["llm", "template"]
Box = tuple[float, float, float, float]


class RawDetection(TypedDict):
    class_name: str
    confidence: float
    box_norm: Box
    box_px: Box


class ImageInfo(BaseModel):
    width: int
    height: int


class Detection(TypedDict):
    veggie: Veggie
    state: State
    confidence: float
    box_norm: Box
    box_px: Box


class VerdictItem(Detection):
    ready: bool
    damaged: bool
    low_confidence: bool


class VeggieCounts(TypedDict):
    total: int
    ready: int
    not_ready: int
    damaged: int


class AnalyzeResponse(BaseModel):
    image: ImageInfo
    overall: Overall
    items: list[VerdictItem]
    per_veggie: dict[Veggie, VeggieCounts]
    damaged_count: int
    summary: str
    summary_source: SummarySource
    inference_ms: float
    llm_ms: float


class DetectResponse(BaseModel):
    image: ImageInfo
    detections: list[Detection]
    inference_ms: float


Unit = Annotated[float, Field(ge=0, le=1)]
Point = tuple[Unit, Unit]
OutlineMode = Literal["none", "ellipse", "sam"]


class EllipseGeometry(BaseModel):
    cx: Unit
    cy: Unit
    rx: Unit
    ry: Unit
    angle: float


class DamageDetection(BaseModel):
    defect_source: Literal["main_model", "defect_model"]
    confidence: Unit
    status: Literal["check", "damaged"]
    box: tuple[Unit, Unit, Unit, Unit]


class CombinedDetection(BaseModel):
    id: int = Field(ge=1)
    crop: Literal["tomato", "chili", "bellpepper"]
    stage: Literal["unripe", "half", "ripe"]
    status: Literal["ready", "not_ready", "check", "damaged"]
    damage_conf: Unit | None
    linked_defects: list[DamageDetection]
    defective: bool
    possible_damage: bool
    defect_source: Literal["main_model", "defect_model", "none"]
    defect_count: int = Field(ge=0)
    main_conf: Unit | None
    defect_conf: Unit | None
    box: tuple[Unit, Unit, Unit, Unit]
    shape_type: Literal["polygon", "ellipse"]
    polygon: Annotated[list[Point], Field(min_length=3, max_length=80)] | None
    ellipse: EllipseGeometry

    @model_validator(mode="after")
    def check_shape(self):
        if (self.shape_type == "polygon") != (self.polygon is not None):
            raise ValueError("A polygon is required only for polygon outlines.")
        return self


class HarvestCounts(BaseModel):
    unripe: int
    half: int
    ripe: int
    ready: int
    not_ready: int
    check: int
    damaged: int
    defective: int
    possible_damage: int
    ready_to_harvest: int


class SuppressedFruit(BaseModel):
    crop: Literal["tomato", "chili", "bellpepper"]
    stage: Literal["unripe", "half", "ripe"]
    main_conf: Unit
    box: tuple[Unit, Unit, Unit, Unit]


class DetectionThresholds(BaseModel):
    conf_main: Unit
    check_conf: Unit
    damaged_conf: Unit


class CombinedResponse(BaseModel):
    thresholds: DetectionThresholds
    image: ImageInfo
    detections: list[CombinedDetection]
    suppressed: list[SuppressedFruit]
    unlinked_defects: list[DamageDetection]
    summary: dict[Literal["tomato", "chili", "bellpepper"], HarvestCounts]
    timing_ms: float
    sam_available: bool
    sam_fallbacks: int


class CombinedHealth(BaseModel):
    status: Literal["ok", "degraded"]
    device: str | None
    models_loaded: bool


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_path: str
    classes: list[str]
    ollama_reachable: bool
    ollama_model: str
    ollama_model_available: bool


class ErrorResponse(BaseModel):
    error: str
