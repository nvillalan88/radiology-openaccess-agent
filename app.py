import os
import json
import time
import io
import requests
import streamlit as st
from openai import OpenAI
from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.enums import TA_LEFT
from pathlib import Path

# --- Load .env if present ---
_env_file = Path(__file__).parent / ".env"
if _env_file.exists():
    for line in _env_file.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

# --- Constants ---
PUBMED_ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
UNPAYWALL_BASE_URL = "https://api.unpaywall.org/v2"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "google/gemini-3.1-flash-lite"
RADIOLOGY_JOURNALS = (
    '("Radiology"[Journal] OR "Radiographics"[Journal] '
    'OR "AJNR Am J Neuroradiol"[Journal])'
)

# --- Page config ---
st.set_page_config(
    page_title="Radiology Research Agent",
    page_icon="🩻",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# --- CSS ---
st.markdown("""
<style>
    /* Clean, spacious feel */
    .stApp {
        max-width: 720px;
        margin: 0 auto;
    }

    /* Big comfortable inputs */
    .stTextInput > div > div > input {
        font-size: 1.15rem;
        padding: 0.9rem 1rem;
        border-radius: 10px;
        border: 2px solid #e0e0e0;
    }
    .stTextInput > div > div > input:focus {
        border-color: #2c6e49;
        box-shadow: 0 0 0 3px rgba(44, 110, 73, 0.1);
    }

    /* Primary button */
    .stButton > button {
        font-size: 1.1rem;
        font-weight: 600;
        border-radius: 10px;
        padding: 0.7rem 0;
        transition: all 0.2s;
    }

    /* Example chips */
    .chip-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-bottom: 1.5rem;
    }
    .chip {
        background-color: #f0f7f4;
        border: 1px solid #c8dccd;
        color: #2c6e49;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-size: 0.9rem;
        cursor: pointer;
        transition: all 0.15s;
    }
    .chip:hover {
        background-color: #2c6e49;
        color: white;
        border-color: #2c6e49;
    }

    /* Status steps */
    .step-done {
        color: #2c6e49;
    }
    .step-pending {
        color: #999;
    }
</style>
""", unsafe_allow_html=True)

# --- Session state ---
if "last_summary" not in st.session_state:
    st.session_state.last_summary = ""
if "last_query" not in st.session_state:
    st.session_state.last_query = ""

# --- Env vars ---
openrouter_key = os.environ.get("OPENROUTER_API_KEY", "")
unpaywall_email = os.environ.get("UNPAYWALL_EMAIL", "")
ncbi_api_key = os.environ.get("NCBI_API_KEY", "")
max_results = 5

EXAMPLE_QUERIES = [
    "Intracranial aneurysm vessel wall imaging",
    "MRI prostate cancer detection",
    "CT coronary angiography",
    "Brain tumour perfusion MRI",
    "Pulmonary embolism dual-energy CT",
]


# --- Tool 1: PubMed search ---
def _pubmed_get(url, params):
    delay = 0.11 if ncbi_api_key else 0.34
    time.sleep(delay)
    params = {**params, "retmode": "json"}
    if ncbi_api_key:
        params["api_key"] = ncbi_api_key
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def search_radiology_pubmed(query: str, max_results: int = 5) -> str:
    full_query = f"({query}) AND {RADIOLOGY_JOURNALS}"
    try:
        esearch_res = _pubmed_get(
            PUBMED_ESEARCH_URL,
            {"db": "pubmed", "term": full_query, "retmax": max_results},
        )
    except Exception as e:
        return json.dumps({"articles": [], "error": f"PubMed esearch failed: {e}"})

    pmids = esearch_res.get("esearchresult", {}).get("idlist", [])
    if not pmids:
        return json.dumps({"articles": [], "message": "No matching articles found."})

    try:
        summaries = _pubmed_get(
            PUBMED_ESUMMARY_URL,
            {"db": "pubmed", "id": ",".join(pmids)},
        ).get("result", {})
    except Exception as e:
        return json.dumps({"articles": [], "error": f"PubMed esummary failed: {e}"})

    articles = []
    for pmid in pmids:
        item = summaries.get(pmid, {})
        doi = next(
            (aid["value"] for aid in item.get("articleids", []) if aid["idtype"] == "doi"),
            None,
        )
        articles.append({
            "pmid": pmid,
            "title": item.get("title"),
            "journal": item.get("source"),
            "pubdate": item.get("pubdate"),
            "doi": doi,
            "pubmed_url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        })
    return json.dumps({"articles": articles})


# --- Tool 2: Unpaywall ---
def get_unpaywall_pdf(doi: str, email: str) -> str:
    if not doi:
        return json.dumps({"is_oa": False, "error": "No DOI provided"})
    try:
        url = f"{UNPAYWALL_BASE_URL}/{doi}"
        resp = requests.get(url, params={"email": email}, timeout=30)
        if resp.status_code == 404:
            return json.dumps({"doi": doi, "is_oa": False, "status": "DOI not found in Unpaywall"})
        resp.raise_for_status()
    except Exception as e:
        return json.dumps({"doi": doi, "is_oa": False, "error": f"Unpaywall request failed: {e}"})

    data = resp.json()
    best_loc = data.get("best_oa_location") or {}
    return json.dumps({
        "doi": doi,
        "is_oa": data.get("is_oa"),
        "pdf_url": best_loc.get("url_for_pdf"),
        "landing_page": best_loc.get("url"),
        "host_type": best_loc.get("host_type"),
        "oa_status": data.get("oa_status"),
    })


# --- Tool definitions ---
tools = [
    {
        "type": "function",
        "function": {
            "name": "search_radiology_pubmed",
            "description": (
                "Search PubMed for articles in Radiology, RadioGraphics, and AJNR "
                "to retrieve titles, dates, and DOIs."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Medical or radiology search keywords"},
                    "max_results": {"type": "integer", "default": 5},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_unpaywall_pdf",
            "description": (
                "Query Unpaywall API using an article DOI to check for a free "
                "open-access PDF link."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "doi": {"type": "string", "description": "Article DOI, e.g. 10.1148/rg.2023220105"},
                },
                "required": ["doi"],
            },
        },
    },
]

TOOL_FUNCS = {
    "search_radiology_pubmed": lambda args: search_radiology_pubmed(**args),
    "get_unpaywall_pdf": lambda args: get_unpaywall_pdf(args.get("doi"), unpaywall_email),
}


# --- Export helpers ---
def _summary_to_docx(query: str, summary: str) -> bytes:
    doc = Document()
    doc.add_heading("Radiology Research Summary", 0)
    doc.add_paragraph("Prepared for: Jan")
    doc.add_paragraph(f"Search query: {query}")
    doc.add_paragraph(f"Date: {time.strftime('%Y-%m-%d %H:%M')}")
    doc.add_paragraph("")
    doc.add_heading("Summary", level=1)
    doc.add_paragraph(summary)
    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.getvalue()


def _summary_to_pdf(query: str, summary: str) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, topMargin=2 * cm, bottomMargin=2 * cm)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="SummaryBody",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        alignment=TA_LEFT,
        spaceAfter=6,
    ))
    story = [
        Paragraph("<b>Radiology Research Summary</b>", styles["Title"]),
        Spacer(1, 0.3 * cm),
        Paragraph("Prepared for: Jan", styles["Normal"]),
        Paragraph(f"Search query: {query}", styles["Normal"]),
        Paragraph(f"Date: {time.strftime('%Y-%m-%d %H:%M')}", styles["Normal"]),
        Spacer(1, 0.5 * cm),
    ]
    for line in summary.split("\n"):
        line = line.strip()
        if not line:
            story.append(Spacer(1, 0.2 * cm))
        elif line.startswith("#"):
            text = line.lstrip("#").strip()
            story.append(Paragraph(f"<b>{text}</b>", styles["Heading2"]))
            story.append(Spacer(1, 0.1 * cm))
        elif line.startswith("- ") or line.startswith("* "):
            story.append(Paragraph(f"&bull; {line[2:]}", styles["SummaryBody"]))
        else:
            safe = line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            story.append(Paragraph(safe, styles["SummaryBody"]))
    doc.build(story)
    buf.seek(0)
    return buf.getvalue()


# ===================== UI =====================

# Header
st.markdown("# 🩻 Radiology Research Agent")
st.markdown(
    "Hi Jan — this tool searches three radiology journals "
    "(*Radiology*, *RadioGraphics*, and *AJNR*) on PubMed, "
    "then checks each result against Unpaywall for a free, legal open-access PDF."
)

# How it works (collapsed by default)
with st.expander("How to use this — click to expand"):
    st.markdown("""
**Three steps:**

1. **Type a topic** in the search box below — anything clinical works, e.g. *"intracranial aneurysm"*, *"MRI prostate cancer"*, or *"CT coronary angiography"*
2. **Click Search** (or tap one of the example buttons)
3. **Download the results** as a PDF or Word document when the search finishes

**What you'll get:**
- A list of matching articles with title, journal, publication date, and a PubMed link
- For each article, a check whether a free open-access PDF exists
- If a free PDF is found, a direct download link
- If no free copy exists (common for recent RSNA/AJNR articles), you'll still get the abstract link on PubMed

**Tips:**
- Be specific — *"vessel wall imaging in intracranial aneurysms"* finds more relevant papers than just *"aneurysm"*
- If you get too few results, broaden the terms
- The AI reads the results and writes a summary for you — you don't need to scan through them yourself
""")

st.markdown("")

# Search bar
st.markdown("#### What are you looking for?")
user_query = st.text_input(
    "",
    placeholder="Type a topic, condition, or imaging technique...",
    label_visibility="collapsed",
)

# Example chips
st.markdown("**Or tap an example to get started:**")
cols = st.columns(len(EXAMPLE_QUERIES))
for i, q in enumerate(EXAMPLE_QUERIES):
    if cols[i].button(q, key=f"chip_{i}", use_container_width=True):
        user_query = q
        st.session_state["_trigger"] = True

st.markdown("")

# Search button
if st.button("🔍  Search", use_container_width=True, type="primary"):
    st.session_state["_trigger"] = True

# Run search
if st.session_state.get("_trigger") and user_query:
    st.session_state["_trigger"] = False

    if not openrouter_key:
        st.error("OpenRouter API key not found. Set OPENROUTER_API_KEY in the .env file.")
    elif not unpaywall_email or "@" not in unpaywall_email:
        st.error("Unpaywall email not set. Set UNPAYWALL_EMAIL in the .env file.")
    else:
        client = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=openrouter_key)

        messages = [
            {
                "role": "system",
                "content": (
                    "You are Jan's personal radiology research assistant. "
                    "Always search PubMed first, then check Unpaywall for every returned DOI. "
                    "Present results clearly with title, journal, date, PubMed link, and "
                    "direct clickable links to any free open-access PDFs found. "
                    "If no OA copy exists, say so honestly. "
                    "Format with clear headings and bullet points."
                ),
            },
            {"role": "user", "content": f"Find relevant publications for: {user_query}"},
        ]

        # Progress indicators
        progress = st.status("Searching...", expanded=True)
        progress.update(label="Searching PubMed across Radiology, RadioGraphics & AJNR...")

        max_iterations = 20
        final_content = ""
        for _ in range(max_iterations):
            response = client.chat.completions.create(
                model=DEFAULT_MODEL,
                messages=messages,
                tools=tools,
                tool_choice="auto",
            )
            msg = response.choices[0].message
            messages.append(msg)

            if not msg.tool_calls:
                final_content = msg.content or ""
                break

            for tool_call in msg.tool_calls:
                fn_name = tool_call.function.name
                if fn_name == "search_radiology_pubmed":
                    progress.update(label="Found articles — now checking Unpaywall for free PDFs...")
                elif fn_name == "get_unpaywall_pdf":
                    progress.update(label="Checking Unpaywall for open-access copies...")

                try:
                    fn_args = json.loads(tool_call.function.arguments)
                except json.JSONDecodeError:
                    fn_args = {}

                result = TOOL_FUNCS.get(
                    fn_name, lambda _: json.dumps({"error": "Unknown tool"})
                )(fn_args)

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                })
        else:
            st.warning("Reached max tool-call iterations. Results may be incomplete.")

        progress.update(label="Done!", state="complete", expanded=False)

        if final_content:
            st.session_state.last_summary = final_content
            st.session_state.last_query = user_query


# --- Results ---
if st.session_state.last_summary:
    st.markdown("---")
    st.markdown(f"### Results for: *{st.session_state.last_query}*")

    with st.chat_message("assistant", avatar="🩻"):
        st.markdown(st.session_state.last_summary)

    st.markdown("")
    st.markdown(
        "Finished reading? Download a copy for your records:"
    )
    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "📄 Download PDF",
            data=_summary_to_pdf(st.session_state.last_query, st.session_state.last_summary),
            file_name=f"radiology_summary_{time.strftime('%Y%m%d_%H%M')}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    with col2:
        st.download_button(
            "📝 Download Word",
            data=_summary_to_docx(st.session_state.last_query, st.session_state.last_summary),
            file_name=f"radiology_summary_{time.strftime('%Y%m%d_%H%M')}.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            use_container_width=True,
        )
