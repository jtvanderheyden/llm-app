import io
import re
import time
import streamlit as st
from langchain_groq import ChatGroq
from pypdf import PdfReader
from docx import Document
from bs4 import BeautifulSoup

# Create the model (Instantiation) - the same open-source Llama 3.1 8B,
# now hosted by Groq so the app can run on the internet without a GPU
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=st.secrets["GROQ_API_KEY"],   # stored in Streamlit Cloud, not in the code
    temperature=0,
)


# Call the model; if Groq's free-tier limit is hit, wait and try again
def call_llm(prompt):
    for attempt in range(5):
        try:
            return llm.invoke(prompt).content
        except Exception as e:
            if "rate" in str(e).lower() or "429" in str(e):
                time.sleep(20)
            else:
                raise
    return ""


# Read the uploaded file into plain text
def read_file(uploaded_file):
    name = uploaded_file.name.lower()
    data = uploaded_file.read()

    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        return re.sub(r"-\n", "", text)    # re-join words split across lines
    elif name.endswith(".docx"):
        doc = Document(io.BytesIO(data))
        return "\n".join(p.text for p in doc.paragraphs)
    elif name.endswith((".html", ".htm")):
        soup = BeautifulSoup(data, "html.parser")
        return soup.get_text(separator="\n")
    else:   # .txt
        return data.decode("utf-8", errors="ignore")


# Ask the LLM a question (Q1)
def ask_llm(question, context):
    prompt = f"""Answer the question using the context below.
If the context is empty or does not contain the answer, answer the question directly.

Context:
{context}

Question: {question}"""

    return call_llm(prompt)


# ---------- Q2: abbreviation index ----------

# Split a long document into smaller pieces the model can read accurately
def split_text(text, size=10000):
    return [text[i:i + size] for i in range(0, len(text), size)]


# Ask the LLM to list the abbreviations defined in one piece of text
def find_abbreviations(chunk):
    prompt = f"""Find every abbreviation that is defined in the text below.
Abbreviations are usually written as "full term (ABBREVIATION)".

List each one on its own line in exactly this format:
ABBREVIATION: full term

Only list abbreviations whose full term appears in the text.
Do not add explanations. If there are none, write NONE.

Text:
{chunk}"""

    return call_llm(prompt)


# Turn the LLM's lines into a dictionary {ABBREVIATION: full term}
def parse_abbreviations(llm_output, full_text):
    index = {}
    for line in
