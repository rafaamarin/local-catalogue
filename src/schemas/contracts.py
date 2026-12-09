from typing import Optional

from pydantic import BaseModel


class ClaimExtraction(BaseModel):
    claim_text: str
    group_label: str
    reported_value: Optional[str] = None
    timepoint: Optional[str] = None
    page_or_table: Optional[str] = None
