"""Pydantic v2 request/response schemas for the unified EVE-3 Agent Toolkit."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


DomainType = Literal["python_pure", "dsl"]
RecallDomainType = Literal["all", "python_pure", "dsl"]


class ExamplePair(BaseModel):
    """Single input-output specification pair."""

    input: Any = Field(..., description="Input value. For multi-argument Python functions, pass a list or dict of args (tuple-unpacked if list/tuple? Pass list as single arg unless using args list).")
    output: Any = Field(..., description="Expected output value.")


class VerifyRequest(BaseModel):
    code: str = Field(..., description="Candidate function/expression source code to verify.")
    examples: List[ExamplePair] = Field(default_factory=list, description="Input/output test pairs to verify against.")
    domain: DomainType = Field(default="python_pure", description="Execution domain: 'python_pure' (default) or 'dsl' (S-expression).")
    timeout_seconds: float = Field(default=1.5, ge=0.05, le=30.0, description="Hard subprocess wall-clock timeout in seconds.")


class VerifyFailure(BaseModel):
    input: Any = None
    expected: Any = None
    actual: Any = None
    error_type: Optional[str] = None
    error_message: Optional[str] = None


class VerifyResponse(BaseModel):
    ok: bool
    passed: bool
    domain: DomainType
    passed_count: int
    total_count: int
    pass_rate: float
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    failures: List[VerifyFailure] = Field(default_factory=list)
    elapsed_ms: float = 0.0


class DistinguishRequest(BaseModel):
    candidates: List[str] = Field(..., min_length=1, description="List of candidate implementations to compare.")
    examples: List[ExamplePair] = Field(default_factory=list, description="Already-confirmed input/output examples used to filter candidates.")
    domain: DomainType = Field(default="python_pure", description="Execution domain: 'python_pure' (default) or 'dsl'.")
    input_types: Optional[List[str]] = Field(default=None, description="Optional coarse input type hints (e.g., ['list[int]'], ['str'], ['int', 'int']).")
    max_probes: int = Field(default=64, ge=4, le=256, description="Maximum probe inputs to evaluate.")
    timeout_seconds: float = Field(default=3.0, ge=0.2, le=30.0, description="Total time budget in seconds.")


class DistinguishProbeItem(BaseModel):
    probe_input: Any
    information_gain: float
    distinguishes_count: int
    candidate_outputs: Dict[str, Any] = Field(default_factory=dict)


class DistinguishResponse(BaseModel):
    status: Literal["distinguished", "agreed", "no_valid_candidates", "error"]
    domain: DomainType
    best_probe_input: Any = None
    candidate_outputs: Dict[str, Any] = Field(default_factory=dict)
    information_gain: float = 0.0
    distinguishes_count: int = 0
    surviving_indices: List[int] = Field(default_factory=list)
    rejected_candidates: Dict[str, str] = Field(default_factory=dict)
    summary: str = ""
    top_probes: List[DistinguishProbeItem] = Field(default_factory=list)
    probes_evaluated: int = 0
    elapsed_ms: float = 0.0


class SynthesizeRequest(BaseModel):
    examples: List[ExamplePair] = Field(..., min_length=1, description="Input/output examples specifying the desired rule/program.")
    domain: DomainType = Field(default="dsl", description="Synthesis domain. Currently 'dsl' runs full CEGIS/OE synthesis.")
    max_rounds: int = Field(default=5, ge=1, le=20, description="Maximum active falsification rounds.")
    timeout_seconds: float = Field(default=5.0, ge=0.5, le=60.0, description="Time budget in seconds.")


class SynthesizeResponse(BaseModel):
    status: str
    domain: DomainType
    best_program: Optional[str] = None
    surviving_candidates: List[str] = Field(default_factory=list)
    distinguishing_probe: Any = None
    distinguishing_outputs: Dict[str, Any] = Field(default_factory=dict)
    information_gain: float = 0.0
    summary: str = ""
    elapsed_ms: float = 0.0


class CrystallizeRequest(BaseModel):
    programs: List[str] = Field(..., min_length=1, description="Verified program strings to crystallize into the reusable knowledge library.")
    task_family: str = Field(default="general", description="Task family tag used for diversity weighting and retrieval.")
    domain: DomainType = Field(default="python_pure", description="Domain of the programs: 'python_pure' or 'dsl'.")
    descriptions: Optional[List[str]] = Field(default=None, description="Optional human-readable descriptions matching each program.")


class CrystallizedItem(BaseModel):
    name: str
    domain: DomainType
    pattern: str
    signature: str = ""
    task_family: str = "general"
    benefit_score: float = 0.0


class CrystallizeResponse(BaseModel):
    ok: bool
    domain: DomainType
    stored_count: int
    items: List[CrystallizedItem] = Field(default_factory=list)
    db_path: str
    summary: str = ""


class RecallRequest(BaseModel):
    query: str = Field(default="", description="Keywords, function name, task family, or type signature to search.")
    domain: RecallDomainType = Field(default="all", description="Filter by domain: 'all', 'python_pure', or 'dsl'.")
    top_k: int = Field(default=5, ge=1, le=50, description="Maximum number of reusable items to return.")


class RecalledItem(BaseModel):
    name: str
    domain: DomainType
    pattern: str
    signature: str = ""
    task_family: str = "general"
    description: str = ""
    score: float = 0.0
    reuse_count: int = 0


class RecallResponse(BaseModel):
    ok: bool
    query: str
    total_found: int
    items: List[RecalledItem] = Field(default_factory=list)
    db_path: str

