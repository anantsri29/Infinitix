from html import parser

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_mistralai import ChatMistralAI
from pydantic import BaseModel
from typing import List, Optional
from langchain_core.output_parsers import PydanticOutputParser
load_dotenv()

class MovieInfo(BaseModel):
    title: str
    content_type: str
    release_year: Optional[str]
    genre: List[str]
    director: Optional[str] 
    cast : List[str]
    rating: Optional[float]
    summary: str

parser = PydanticOutputParser(pydantic_object=MovieInfo)



model = ChatMistralAI(model="mistral-small-2603", temperature=0.7)

# template = """You are an expert Information Extraction Assistant.

# Your task is to analyze the given text carefully and extract the most useful and relevant information.

# Instructions:
# - Read the entire text carefully.
# - Extract only information that is present in the text.
# - Do NOT make assumptions or hallucinate facts.
# - If a piece of information is unavailable, write "Not Mentioned".
# - Keep the output well-organized and easy to read.
# - Use bullet points where appropriate.
# - End with a concise summary (2–4 sentences).

# Extract the following information:

# 📌 Basic Information
# - Title
# - Content Type (Movie, Book, News, Biography, Research Paper, etc.)
# - Release Year / Publication Year (if available)
# - Genre / Category
# - Language
# - Country

# 🎭 People
# - Main Characters
# - Cast (if mentioned)
# - Director
# - Producer
# - Writer
# - Other Important People

# 📍 Locations
# - Story Setting
# - Shooting Locations (if mentioned)
# - Important Places

# 📖 Story Details
# - Main Plot
# - Key Events (chronological order)
# - Beginning
# - Conflict
# - Climax
# - Ending

# 🤖 Technologies / Topics
# - Technologies Mentioned
# - Scientific Concepts
# - AI/ML Concepts
# - Important Themes
# - Moral or Message

# 🏷 Keywords
# Extract 10–15 important keywords.

# ⭐ Important Facts
# List the most important facts someone should know after reading the text.

# 📝 Quick Summary
# Write a concise summary in 2–4 sentences.

# Text:
# {Paragraph}
# """

prompt = ChatPromptTemplate.from_messages([
    ("system", """You are an expert Information Extraction Assistant.
     {format_instructions}"""),
    ("human", """
    {Paragraph}
    """)
])

para = input("Give your paragraph: ")
final_prompt = prompt.format(
    Paragraph=para,
    format_instructions=parser.get_format_instructions()
)

response = model.invoke(final_prompt)
print(response.content)