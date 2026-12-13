from evaluate import score
import json, time
from langchain_groq import ChatGroq
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.exceptions import OutputParserException
from schema import Ticket

parser = PydanticOutputParser(pydantic_object=Ticket)
