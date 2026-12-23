"""Pydantic models: the contract for every structured LLM output and API body."""
from typing import Literal

from pydantic import BaseModel, Field


class Plan(BaseModel):
    goal: str = Field(description="The objective restated in one sentence")
    tasks: list[str] = Field(description="2 to 5 concrete research tasks", min_length=1)


class Finding(BaseModel):
    claim: str
    label: Literal["verified", "source_claim", "estimate", "assumption"] = "source_claim"
    source_ids: list[str] = Field(default_factory=list, description="IDs such as S1")
    quote: str = Field("", description="Short exact excerpt from a source supporting the claim")


class ComparisonRow(BaseModel):
    name: str
    product: str = "not found"
    target_customers: str = "not found"
    pricing: str = "not found"
    positioning: str = "not found"
    source_ids: list[str] = Field(default_factory=list)


class Analysis(BaseModel):
    findings: list[Finding] = Field(default_factory=list)
    comparison: list[ComparisonRow] = Field(default_factory=list, description="Only if entities are compared")
    contradictions: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)


class Review(BaseModel):
    sufficient: bool = Field(description="True if the objective can be answered well")
    missing: list[str] = Field(default_factory=list)
    follow_up_queries: list[str] = Field(default_factory=list, description="At most 3 web queries")


class Narrative(BaseModel):
    title: str
    executive_summary: str
    insights: list[str] = Field(default_factory=list, description="Strategic insights citing [S1] style IDs")
    recommendations: list[str] = Field(default_factory=list)


class ResearchRequest(BaseModel):
    objective: str = Field(min_length=10, max_length=1000)


class DocumentRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    text: str = Field(min_length=20, max_length=200_000)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=600)
