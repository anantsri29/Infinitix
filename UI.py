from dotenv import load_dotenv
load_dotenv()

import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI
from pydantic import BaseModel
from typing import List, Optional
from langchain_core.output_parsers import PydanticOutputParser

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="🎬 AI Movie Information Extractor",
    page_icon="🎬",
    layout="wide"
)

# -----------------------------
# CSS
# -----------------------------
st.markdown("""
<style>

.stApp{
background:linear-gradient(135deg,#0f172a,#111827,#1e293b);
}

.main-title{
text-align:center;
font-size:52px;
font-weight:800;
color:white;
margin-bottom:5px;
}

.sub-title{
text-align:center;
font-size:20px;
color:#d1d5db;
margin-bottom:35px;
}

.block{
background:#111827;
padding:25px;
border-radius:18px;
border:1px solid #374151;
box-shadow:0px 0px 18px rgba(0,0,0,.4);
}

.result{
background:#0f172a;
padding:25px;
border-radius:18px;
border:1px solid #3b82f6;
}

.stTextArea textarea{
background:#1f2937;
color:white;
font-size:17px;
border-radius:15px;
border:2px solid #374151;
}

.stButton>button{
width:100%;
height:60px;
font-size:22px;
font-weight:bold;
border-radius:15px;
background:linear-gradient(90deg,#2563eb,#06b6d4);
color:white;
border:none;
transition:.3s;
}

.stButton>button:hover{
transform:scale(1.02);
background:linear-gradient(90deg,#1d4ed8,#0891b2);
color:white;
}

hr{
border:1px solid #374151;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# Title
# -----------------------------
st.markdown("<div class='main-title'>🎬 AI Movie Information Extractor</div>", unsafe_allow_html=True)

st.markdown(
"<div class='sub-title'>Extract structured movie information using LangChain + Mistral AI</div>",
unsafe_allow_html=True
)

# -----------------------------
# Pydantic Model
# -----------------------------
class MovieInfo(BaseModel):
    title: str
    content_type: str
    release_year: Optional[str]
    genre: List[str]
    director: Optional[str]
    cast: List[str]
    rating: Optional[float]
    summary: str


parser = PydanticOutputParser(pydantic_object=MovieInfo)

# -----------------------------
# LLM
# -----------------------------
model = ChatMistralAI(
    model="mistral-small-2603",
    temperature=0.7
)

# -----------------------------
# Prompt
# -----------------------------
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are an expert Information Extraction Assistant.

{format_instructions}
"""
    ),
    (
        "human",
        """{Paragraph}"""
    )
])

# -----------------------------
# Layout
# -----------------------------
left, right = st.columns([1.1, 1])

with left:

    st.markdown("<div class='block'>", unsafe_allow_html=True)

    paragraph = st.text_area(
        "📄 Paste Movie Description",
        height=400,
        placeholder="Paste any movie paragraph here..."
    )

    extract = st.button("🚀 Extract Information")

    st.markdown("</div>", unsafe_allow_html=True)

with right:

    st.markdown("<div class='block'>", unsafe_allow_html=True)

    st.subheader("📌 About")
    st.write("""
This tool extracts:

- 🎬 Movie Title
- 🎭 Genre
- 👨‍💼 Director
- ⭐ Rating
- 👥 Cast
- 📅 Release Year
- 📝 Summary

using **LangChain + Mistral AI + Pydantic Parser**.
""")

    st.markdown("</div>", unsafe_allow_html=True)

# -----------------------------
# Extraction
# -----------------------------
if extract:

    if paragraph.strip() == "":
        st.warning("Please enter a movie paragraph.")
    else:

        final_prompt = prompt.format(
            Paragraph=paragraph,
            format_instructions=parser.get_format_instructions()
        )

        with st.spinner("🤖 Mistral AI is extracting information..."):

            response = model.invoke(final_prompt)

        movie = parser.parse(response.content)

        st.divider()

        st.success("Extraction Completed Successfully!")

        c1, c2 = st.columns(2)

        c1.metric("🎬 Title", movie.title)
        c2.metric("📅 Year", movie.release_year or "N/A")

        c1.metric("🎭 Type", movie.content_type)
        c2.metric("⭐ Rating", movie.rating if movie.rating else "N/A")

        st.markdown("## 🎞 Genre")
        st.write(", ".join(movie.genre))

        st.markdown("## 👨‍💼 Director")
        st.write(movie.director or "Not Mentioned")

        st.markdown("## 👥 Cast")

        if movie.cast:
            for actor in movie.cast:
                st.write("•", actor)
        else:
            st.write("Not Mentioned")

        st.markdown("## 📝 Summary")
        st.info(movie.summary)

        with st.expander("📄 Raw JSON Output"):
            st.json(movie.model_dump())