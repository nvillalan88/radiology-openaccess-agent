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
    /* Responsive: constrain on desktop, full width on mobile */
    @media (min-width: 768px) {
        .stApp {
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


# --- Tool 3: PubMed Central (PMC) full-text ---
def get_pmc_fulltext(pmid: str) -> str:
    """Check if a free full-text copy exists in PubMed Central via PMID."""
    if not pmid:
        return json.dumps({"has_pmc": False, "error": "No PMID provided"})
    try:
        resp = _pubmed_get(
            PUBMED_ELINK_URL,
            {"dbfrom": "pubmed", "db": "pmc", "id": pmid},
        )
    except Exception as e:
        return json.dumps({"has_pmc": False, "error": f"PMC elink failed: {e}"})

    linksets = resp.get("linksets", [])
    pmc_ids = []
    for ls in linksets:
        for lb in ls.get("linksetdbs", []):
            pmc_ids.extend(lb.get("links", []))

    if not pmc_ids:
        return json.dumps({"has_pmc": False, "pmid": pmid})

    pmc_id = pmc_ids[0]
    return json.dumps({
        "has_pmc": True,
        "pmid": pmid,
        "pmc_id": pmc_id,
        "pmc_url": f"https://www.ncbi.nlm.nih.gov/pmc/articles/PMC{pmc_id}/",
        "full_text_url": f"https://www.ncbi.nlm.nih.gov/pmc/articles/PMC{pmc_id}/pdf/",
    })


# --- Tool 4: Europe PMC ---
def get_europe_pmc_oa(doi: str) -> str:
    """Check Europe PMC for free full-text availability via DOI."""
    if not doi:
        return json.dumps({"is_oa": False, "error": "No DOI provided"})
    try:
        resp = requests.get(
            EUROPE_PMC_URL,
            params={"query": f"DOI:{doi}", "format": "json", "resultType": "core"},
            timeout=30,
        )
        resp.raise_for_status()
    except Exception as e:
        return json.dumps({"is_oa": False, "error": f"Europe PMC failed: {e}"})

    results = resp.json().get("resultList", {}).get("result", [])
    if not results:
        return json.dumps({"is_oa": False, "doi": doi, "status": "Not found in Europe PMC"})

    item = results[0]
    is_oa = item.get("isOpenAccess", "N") == "Y"
    in_epmc = item.get("inEPMC", "N") == "Y"
    in_pmc = item.get("inPMC", "N") == "Y"

    full_text_urls = []
    for url_obj in item.get("fullTextUrlList", {}).get("fullTextUrl", []):
        if url_obj.get("availability") == "Free" or url_obj.get("availabilityCode") == "OA":
            full_text_urls.append(url_obj.get("url"))

    return json.dumps({
        "doi": doi,
        "is_oa": is_oa,
        "in_epmc": in_epmc,
        "in_pmc": in_pmc,
        "free_urls": full_text_urls,
        "pmcid": item.get("pmcid"),
    })


# --- Tool 5: Semantic Scholar ---
def get_semantic_scholar_oa(doi: str) -> str:
    """Check Semantic Scholar for open-access PDF via DOI."""
    if not doi:
        return json.dumps({"is_oa": False, "error": "No DOI provided"})
    try:
        resp = requests.get(
            f"{SEMANTIC_SCHOLAR_URL}/DOI:{doi}",
            params={"fields": "openAccessPdf,isOpenAccess,title"},
            timeout=30,
        )
        if resp.status_code == 404:
            return json.dumps({"is_oa": False, "doi": doi, "status": "Not found in Semantic Scholar"})
        resp.raise_for_status()
    except Exception as e:
        return json.dumps({"is_oa": False, "error": f"Semantic Scholar failed: {e}"})

    data = resp.json()
    oa_pdf = data.get("openAccessPdf") or {}
    return json.dumps({
        "doi": doi,
        "is_oa": data.get("isOpenAccess", False),
        "pdf_url": oa_pdf.get("url"),
        "license": oa_pdf.get("license"),
        "status": oa_pdf.get("status"),
    })


# --- Tool 6: Preprint servers (medRxiv/bioRxiv) ---
def get_preprint(doi: str) -> str:
    """Check if a DOI is a preprint on medRxiv or bioRxiv, or has a preprint version."""
    if not doi:
        return json.dumps({"found": False, "error": "No DOI provided"})

    for server in ["medrxiv", "biorxiv"]:
        try:
            resp = requests.get(f"{BIORXIV_URL}/{server}/{doi}", timeout=15)
            if resp.status_code == 200:
                collection = resp.json().get("collection", [])
                if collection:
                    item = collection[0]
                    return json.dumps({
                        "found": True,
                        "server": server,
                        "doi": doi,
                        "title": item.get("title"),
                        "abstract": item.get("abstract", "")[:300],
                        "pdf_url": f"https://www.{server}.org/content/{doi}v1.full.pdf",
                        "landing_page": f"https://www.{server}.org/content/{doi}v1",
                        "published": item.get("date", ""),
                    })
        except Exception:
            pass

    return json.dumps({"found": False, "doi": doi})


# --- Tool 7: Google Scholar link ---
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
    {
        "type": "function",
        "function": {
            "name": "get_pmc_fulltext",
            "description": (
                "Check if a free full-text copy exists in PubMed Central (PMC) "
                "using the article PMID."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pmid": {"type": "string", "description": "PubMed ID of the article"},
                },
                "required": ["pmid"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_europe_pmc_oa",
            "description": (
                "Check Europe PMC for free full-text availability using the article DOI. "
                "Europe PMC often has free copies that Unpaywall misses."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "doi": {"type": "string", "description": "Article DOI"},
                },
                "required": ["doi"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_semantic_scholar_oa",
            "description": (
                "Check Semantic Scholar for open-access PDF using the article DOI. "
                "May find copies on publisher websites or institutional repositories."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "doi": {"type": "string", "description": "Article DOI"},
                },
                "required": ["doi"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_preprint",
            "description": (
                "Check if a preprint version exists on medRxiv or bioRxiv using the DOI. "
                "Preprints are always free to read."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "doi": {"type": "string", "description": "Article DOI"},
                },
                "required": ["doi"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_google_scholar_link",
            "description": (
                "Generate a Google Scholar search URL for a query. "
                "Use this as a last resort to find free copies that other sources missed. "
                "Present the URL so the user can click it to search manually."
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
    "get_unpaywall_pdf": lambda args: get_unpaywall_pdf(args.get("doi"), unpaywall_email),
    "get_pmc_fulltext": lambda args: get_pmc_fulltext(args.get("pmid")),
    "get_europe_pmc_oa": lambda args: get_europe_pmc_oa(args.get("doi")),
    "get_semantic_scholar_oa": lambda args: get_semantic_scholar_oa(args.get("doi")),
    "get_preprint": lambda args: get_preprint(args.get("doi")),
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
- Not every article will have a free copy — RSNA/AJNR journals are subscription-based with 12-month embargoes. Older articles are more likely to be available for free.
""")

st.markdown("")

# Search bar
st.markdown("#### What are you looking for?")
user_query = st.text_input(
    "",
    placeholder="Type a topic, condition, or imaging technique...",
    label_visibility="collapsed",
)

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
                    "Always search PubMed first to get articles with PMIDs and DOIs. "
                    "Then for EVERY article found, check ALL of these open-access sources in order: "
                    "1) Unpaywall (via DOI) "
                    "2) PubMed Central / PMC (via PMID) "
                    "3) Europe PMC (via DOI) "
                    "4) Semantic Scholar (via DOI) "
                    "5) Preprint servers medRxiv/bioRxiv (via DOI) "
                    "Only call get_google_scholar_link once at the end as a fallback for the user. "
                    "Present results clearly: for each article show title, journal, date, PubMed link, "
                    "and the FIRST free PDF link you find across all sources. "
                    "If a free copy exists on multiple sources, just show one link. "
                    "If NO free copy is found after checking ALL sources, say 'No free copy found' "
                    "and provide the PubMed abstract link instead. "
                    "Format with clear headings and bullet points. "
                    "Be honest — never claim a copy is free if the API says otherwise."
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
                    progress.update(label="Found articles — now checking free PDF sources...")
                elif fn_name == "get_pmc_fulltext":
                    progress.update(label="Checking PubMed Central for free full-text...")
                elif fn_name == "get_europe_pmc_oa":
                    progress.update(label="Checking Europe PMC for open-access copies...")
                elif fn_name == "get_semantic_scholar_oa":
                    progress.update(label="Checking Semantic Scholar for free PDFs...")
                elif fn_name == "get_preprint":
                    progress.update(label="Checking medRxiv & bioRxiv for preprints...")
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
