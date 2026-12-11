from pydantic import BaseModel, Field
from typing import Literal, Optional

class Ticket(BaseModel):
  category:Literal["billing","delivery","technical","account","other"]
  priority:Literal["low","medium","high"]
  sentiment: Literal["positive","neutral","negative","angry"]
  order_id: Optional[str] = Field(default=None)
  summary:str