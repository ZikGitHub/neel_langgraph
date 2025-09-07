from pydantic import BaseModel, Field
from typing import List

class Reflection(BaseModel):
    missing: str = Field(description="Critique of what is missing.")
    superfluous: str = Field (description="Critique of what is superfluous")



class AnswerQuestion(BaseModel):
    """Answer the question."""

    answer: str = Field(
        description="~250 word detailed answer to the question."
    )
    search_queries: List[str] = Field(
        description="1-3 search queries for researching imporvements to address the critique of your current answer."
    )
    reflection: Reflection = Field(
        description="your reflection on the initial answer."
    )


class RevisedAnswer(BaseModel):
    """Revise your original answer to your question, including reflections and new search queries."""

    answer: str = Field(
        description="The revised ~250 word detailed answer to the question, with numerical citations."
    )
    references: List[str]= Field(
        description="A list of reference URLs used for the revision. E.g., ['https://example.com', 'https://another.com']"
    )
    search_queries: List[str] = Field(
        description="1-3 new search queries for researching further improvements to the revised answer."
    )
    reflection: Reflection = Field(
        description="Your reflection on the revised answer, critiquing what's missing and superfluous."
    )