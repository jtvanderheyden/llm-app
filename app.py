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
    for line in llm_output.split("\n"):
        m = re.match(r"^\s*[-*•]?\s*\**([A-Za-z0-9&./-]+)\**\s*:\s*(.+)$", line)
        if m:
            abbr = m.group(1).strip()
            term = m.group(2).strip().strip("*").strip()
            # keep it only if it looks like an abbreviation and really is in the article
            if sum(c.isupper() for c in abbr) >= 2 and abbr in full_text:
                index.setdefault(abbr, term)
    return index


def build_index(text, progress):
    chunks = split_text(text)
    index = {}
    for i, chunk in enumerate(chunks):
        found = parse_abbreviations(find_abbreviations(chunk), text)
        for abbr, term in found.items():
            index.setdefault(abbr, term)     # keep the first definition found
        progress.progress((i + 1) / len(chunks), text=f"Reading part {i + 1} of {len(chunks)}")
    return dict(sorted(index.items(), key=lambda x: x[0].lower()))


# ---------- Web page ----------
st.title("Input to AI")

abbrev_mode = st.checkbox("Generate an abbreviation index for the uploaded document")
question = st.text_input("Enter your question:", disabled=abbrev_mode)
file = st.file_uploader("Upload attachment:", type=["txt", "pdf", "docx", "html", "htm"])

if abbrev_mode:
    if file is not None and st.button("Generate index"):
        text = read_file(file)
        progress = st.progress(0, text="Starting...")
        index = build_index(text, progress)

        st.header(f"Abbreviation Index: {file.name}")
        result = "\n".join(f"- {abbr}: {term}" for abbr, term in index.items())
        st.markdown(result)
        st.download_button("Download index", result, file_name=f"{file.name}_abbreviations.txt")

elif question:
    context = read_file(file) if file is not None else ""
    with st.spinner("Thinking..."):
        answer = ask_llm(question, context)
    st.header("AI Response:")
    st.write(answer)
