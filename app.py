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
PUBMED_ELINK_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/elink.fcgi"
UNPAYWALL_BASE_URL = "https://api.unpaywall.org/v2"
EUROPE_PMC_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
SEMANTIC_SCHOLAR_URL = "https://api.semanticscholar.org/graph/v1/paper"
BIORXIV_URL = "https://api.biorxiv.org/details"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "google/gemini-3.1-flash-lite"
RADIOLOGY_JOURNALS = (
    '("Radiology"[Journal] OR "Radiographics"[Journal] '
    'OR "AJNR Am J Neuroradiol"[Journal])'
)

# --- Page config ---
st.set_page_config(
    page_title="Jan's Second Opinion",
    page_icon="🩻",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# --- CSS ---
st.markdown("""
<style>
    /* Constrain content width on desktop without breaking scrollbar */
    @media (min-width: 768px) {
        .stMainBlock {
            max-width: 720px;
            margin: 0 auto;
        }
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

    /* Prevent tiny button text on mobile */
    @media (max-width: 480px) {
        .stButton > button {
            font-size: 1rem;
        }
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


def search_radiology_pubmed(query: str, max_results: int = 5, date_filter: str = "any") -> str:
    full_query = f"({query}) AND {RADIOLOGY_JOURNALS}"
    current_year = time.strftime("%Y")
    if date_filter == "recent":
        full_query += f' AND ("{current_year}"[pdat] OR "{int(current_year)-1}"[pdat])'
    elif date_filter == "1-3years":
        full_query += f' AND ("{int(current_year)-2}"[pdat] OR "{int(current_year)-3}"[pdat])'
    elif date_filter == "older":
        full_query += f' AND ("{int(current_year)-4}"[pdat] OR "{int(current_year)-5}"[pdat] OR "{int(current_year)-6}"[pdat] OR "{int(current_year)-7}"[pdat] OR "{int(current_year)-8}"[pdat] OR "{int(current_year)-9}"[pdat] OR "{int(current_year)-10}"[pdat])'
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


# --- Tool 2: Consolidated open-access checker ---
def get_free_pdf(doi: str, pmid: str) -> str:
    """Check all legal open-access sources at once for a free PDF.
    Returns the first free PDF link found, or None if no free copy exists."""
    result = {"doi": doi, "pmid": pmid, "free_pdf_url": None, "sources_checked": [], "sources_found": []}

    # 1) Unpaywall
    if doi:
        try:
            resp = requests.get(f"{UNPAYWALL_BASE_URL}/{doi}", params={"email": unpaywall_email}, timeout=15)
            if resp.status_code == 200:
                data = resp.json()
                loc = data.get("best_oa_location") or {}
                pdf_url = loc.get("url_for_pdf")
                result["sources_checked"].append("Unpaywall")
                if pdf_url:
                    result["free_pdf_url"] = pdf_url
                    result["sources_found"].append("Unpaywall")
                    return json.dumps(result)
        except Exception:
            result["sources_checked"].append("Unpaywall (error)")

    # 2) PubMed Central (PMC)
    if pmid:
        try:
            resp = _pubmed_get(PUBMED_ELINK_URL, {"dbfrom": "pubmed", "db": "pmc", "id": pmid})
            pmc_ids = []
            for ls in resp.get("linksets", []):
                for lb in ls.get("linksetdbs", []):
                    pmc_ids.extend(lb.get("links", []))
            result["sources_checked"].append("PubMed Central")
            if pmc_ids:
                pmc_url = f"https://www.ncbi.nlm.nih.gov/pmc/articles/PMC{pmc_ids[0]}/pdf/"
                result["free_pdf_url"] = pmc_url
                result["sources_found"].append("PubMed Central")
                return json.dumps(result)
        except Exception:
            result["sources_checked"].append("PubMed Central (error)")

    # 3) Europe PMC
    if doi:
        try:
            resp = requests.get(
                EUROPE_PMC_URL,
                params={"query": f"DOI:{doi}", "format": "json", "resultType": "core"},
                timeout=15,
            )
            if resp.status_code == 200:
                results = resp.json().get("resultList", {}).get("result", [])
                result["sources_checked"].append("Europe PMC")
                if results:
                    item = results[0]
                    for url_obj in item.get("fullTextUrlList", {}).get("fullTextUrl", []):
                        if url_obj.get("availability") == "Free" or url_obj.get("availabilityCode") == "OA":
                            result["free_pdf_url"] = url_obj.get("url")
                            result["sources_found"].append("Europe PMC")
                            return json.dumps(result)
        except Exception:
            result["sources_checked"].append("Europe PMC (error)")

    # 4) Semantic Scholar
    if doi:
        try:
            resp = requests.get(
                f"{SEMANTIC_SCHOLAR_URL}/DOI:{doi}",
                params={"fields": "openAccessPdf,isOpenAccess"},
                timeout=15,
            )
            if resp.status_code == 200:
                data = resp.json()
                oa_pdf = data.get("openAccessPdf") or {}
                result["sources_checked"].append("Semantic Scholar")
                if oa_pdf.get("url"):
                    result["free_pdf_url"] = oa_pdf.get("url")
                    result["sources_found"].append("Semantic Scholar")
                    return json.dumps(result)
        except Exception:
            result["sources_checked"].append("Semantic Scholar (error)")

    # 5) Preprint servers (medRxiv/bioRxiv)
    if doi:
        for server in ["medrxiv", "biorxiv"]:
            try:
                resp = requests.get(f"{BIORXIV_URL}/{server}/{doi}", timeout=10)
                if resp.status_code == 200 and resp.json().get("collection"):
                    result["sources_checked"].append(f"{server}")
                    result["free_pdf_url"] = f"https://www.{server}.org/content/{doi}v1.full.pdf"
                    result["sources_found"].append(f"{server}")
                    return json.dumps(result)
            except Exception:
                pass
        result["sources_checked"].append("medRxiv/bioRxiv")

    return json.dumps(result)


# --- Tool 3: Google Scholar link ---
def get_google_scholar_link(query: str) -> str:
    """Generate a Google Scholar search URL for finding additional free copies."""
    scholar_url = f"https://scholar.google.com/scholar?q={query.replace(' ', '+')}"
    return json.dumps({"google_scholar_url": scholar_url})


# --- Tool definitions ---
tools = [
    {
        "type": "function",
        "function": {
            "name": "search_radiology_pubmed",
            "description": (
                "Search PubMed for articles in Radiology, RadioGraphics, and AJNR "
                "to retrieve titles, dates, DOIs, and PMIDs. "
                "Use date_filter to control recency: 'recent' (<1 year), '1-3years' (1-3 years), 'older' (>3 years), 'any' (all dates)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Medical or radiology search keywords"},
                    "max_results": {"type": "integer", "default": 5},
                    "date_filter": {"type": "string", "enum": ["any", "recent", "1-3years", "older"], "default": "any", "description": "Date range filter"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_free_pdf",
            "description": (
                "Check ALL legal open-access sources at once for a free PDF: "
                "Unpaywall, PubMed Central, Europe PMC, Semantic Scholar, and medRxiv/bioRxiv. "
                "Returns the first free PDF link found, or null if no free copy exists. "
                "Call this ONCE per article with both DOI and PMID."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "doi": {"type": "string", "description": "Article DOI (may be null if not available)"},
                    "pmid": {"type": "string", "description": "PubMed ID of the article"},
                },
                "required": ["pmid"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_google_scholar_link",
            "description": (
                "Generate a Google Scholar search URL for a query. "
                "Use this ONCE at the end as a fallback for the user to search manually "
                "for any articles where no free copy was found."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query, e.g. article title or keywords"},
                },
                "required": ["query"],
            },
        },
    },
]

TOOL_FUNCS = {
    "search_radiology_pubmed": lambda args: search_radiology_pubmed(**args),
    "get_free_pdf": lambda args: get_free_pdf(args.get("doi", ""), args.get("pmid", "")),
    "get_google_scholar_link": lambda args: get_google_scholar_link(args.get("query")),
}


# --- Export helpers ---
def _summary_to_docx(query: str, summary: str) -> bytes:
    doc = Document()
    doc.add_heading("Jan's Second Opinion — Radiology Summary", 0)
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
        Paragraph("<b>Jan's Second Opinion — Radiology Summary</b>", styles["Title"]),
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
st.markdown("# 🩻 Jan's Second Opinion")
st.markdown(
    "Hi Jan — this tool searches three radiology journals "
    "(*Radiology*, *RadioGraphics*, and *AJNR*) on PubMed, "
    "then checks **six legal open-access sources** for free PDFs: "
    "Unpaywall, PubMed Central, Europe PMC, Semantic Scholar, medRxiv/bioRxiv, and Google Scholar."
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
- For each article, the AI checks six legal sources for a free PDF: Unpaywall, PubMed Central, Europe PMC, Semantic Scholar, medRxiv/bioRxiv
- If a free PDF is found on any source, a direct download link
- If no free copy exists anywhere, you'll still get the PubMed abstract link and a Google Scholar fallback link to search manually
- An AI-written summary of all findings

**Tips:**
- Be specific — *"vessel wall imaging in intracranial aneurysms"* finds more relevant papers than just *"aneurysm"*
- If you get too few results, broaden the terms
- The AI reads the results and writes a summary for you — you don't need to scan through them yourself
- **Use the date filter** — RSNA/AJNR journals have a 12-month embargo on free access. Recent articles (last 1 year) are unlikely to have free copies. Articles 3+ years old are far more likely to be free.
""")

st.markdown("")

# Search bar
st.markdown("#### What are you looking for?")
user_query = st.text_input(
    "",
    placeholder="Type a topic, condition, or imaging technique...",
    label_visibility="collapsed",
)

# Free PDF filter toggle
date_filter = st.radio(
    "Publication date range",
    options=["recent", "1-3years", "older", "any"],
    format_func=lambda x: {
        "recent": "Last 1 year (most recent, fewer free PDFs)",
        "1-3years": "1-3 years (balanced)",
        "older": "3+ years (most likely to be free)",
        "any": "All dates",
    }[x],
    index=3,
    help="RSNA/AJNR journals have a 12-month embargo. Older articles are more likely to have free open-access copies.",
    horizontal=True,
)

st.markdown("")

# Example chips — 2 columns on mobile, 5 on desktop
st.markdown("**Or tap an example to get started:**")
for i in range(0, len(EXAMPLE_QUERIES), 2):
    pair = EXAMPLE_QUERIES[i:i+2]
    cols = st.columns(len(pair))
    for j, q in enumerate(pair):
        if cols[j].button(q, key=f"chip_{i+j}", use_container_width=True):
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
                    "Step 1: Search PubMed with the date_filter provided. "
                    "Step 2: For EVERY article, call get_free_pdf once with its PMID and DOI. "
                    "This function checks all 5 legal OA sources at once (Unpaywall, PMC, "
                    "Europe PMC, Semantic Scholar, medRxiv/bioRxiv) and returns the first "
                    "free PDF link found. "
                    "Step 3: If any articles had no free copy, call get_google_scholar_link "
                    "ONCE with the original search query as a fallback. "
                    "Present results: for each article show title, journal, date, PubMed link, "
                    "and the free PDF link if found. If no free copy, say 'No free copy found' "
                    "and include the Google Scholar link. "
                    "Format with clear headings and bullet points."
                ),
            },
            {"role": "user", "content": f"Find relevant publications for: {user_query} (date_filter={date_filter})"},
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
                    progress.update(label="Found articles — checking free PDF sources...")
                elif fn_name == "get_free_pdf":
                    progress.update(label="Checking Unpaywall, PMC, Europe PMC, Semantic Scholar & preprints...")
                elif fn_name == "get_google_scholar_link":
                    progress.update(label="Generating Google Scholar fallback link...")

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
            file_name=f"jans_second_opinion_{time.strftime('%Y%m%d_%H%M')}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    with col2:
        st.download_button(
            "📝 Download Word",
            data=_summary_to_docx(st.session_state.last_query, st.session_state.last_summary),
            file_name=f"jans_second_opinion_{time.strftime('%Y%m%d_%H%M')}.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            use_container_width=True,
        )
