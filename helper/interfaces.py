from dataclasses import dataclass
from typing import Optional

@dataclass
class WebResult:
    url: str
    title: str
    score: float
    snippet: Optional[str]
    domain: str
    image_url: Optional[str]