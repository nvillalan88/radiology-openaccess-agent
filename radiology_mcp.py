import os
import time
import requests
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("Radiology & AJNR Unpaywall Finder")

PUBMED_ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
UNPAYWALL_BASE_URL = "https://api.unpaywall.org/v2"
RADIOLOGY_JOURNALS = (
    '("Radiology"[Journal] OR "Radiographics"[Journal] '
    'OR "AJNR Am J Neuroradiol"[Journal])'
)
UNPAYWALL_EMAIL = os.environ.get("UNPAYWALL_EMAIL", "researcher@example.com")
NCBI_API_KEY = os.environ.get("NCBI_API_KEY", "")


def _pubmed_get(url, params):
    delay = 0.11 if NCBI_API_KEY else 0.34
    time.sleep(delay)
    params = {**params, "retmode": "json"}
    if NCBI_API_KEY:
        params["api_key"] = NCBI_API_KEY
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    return r.json()


@mcp.tool()
def search_radiology_pubmed(query: str, max_results: int = 5) -> list[dict]:
    """Search PubMed for articles in Radiology, RadioGraphics, and AJNR."""
    full_query = f"({query}) AND {RADIOLOGY_JOURNALS}"

    try:
        res = _pubmed_get(
            PUBMED_ESEARCH_URL,
            {"db": "pubmed", "term": full_query, "retmax": max_results},
        )
    except Exception as e:
        return [{"error": f"PubMed esearch failed: {e}"}]

    pmids = res.get("esearchresult", {}).get("idlist", [])
    if not pmids:
        return []

    try:
        summaries = _pubmed_get(
            PUBMED_ESUMMARY_URL,
            {"db": "pubmed", "id": ",".join(pmids)},
        ).get("result", {})
    except Exception as e:
        return [{"error": f"PubMed esummary failed: {e}"}]

    articles = []
    for pmid in pmids:
        item = summaries.get(pmid, {})
        doi = next(
            (aid["value"] for aid in item.get("articleids", []) if aid["idtype"] == "doi"),
            None,
        )
        articles.append(
            {
                "pmid": pmid,
                "title": item.get("title"),
                "journal": item.get("source"),
                "pubdate": item.get("pubdate"),
                "doi": doi,
                "pubmed_url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            }
        )
    return articles


@mcp.tool()
def get_unpaywall_pdf(doi: str) -> dict:
    """Query Unpaywall API using a DOI to find a free open-access PDF link."""
    if not doi:
        return {"error": "No DOI provided"}

    try:
        response = requests.get(
            f"{UNPAYWALL_BASE_URL}/{doi}",
            params={"email": UNPAYWALL_EMAIL},
            timeout=30,
        )
        if response.status_code == 404:
            return {"doi": doi, "is_oa": False, "status": "DOI not found in Unpaywall"}
        response.raise_for_status()
    except Exception as e:
        return {"doi": doi, "is_oa": False, "error": f"Unpaywall request failed: {e}"}

    data = response.json()
    best_loc = data.get("best_oa_location") or {}
    return {
        "doi": doi,
        "is_oa": data.get("is_oa"),
        "pdf_url": best_loc.get("url_for_pdf"),
        "landing_page": best_loc.get("url"),
        "host_type": best_loc.get("host_type"),
        "oa_status": data.get("oa_status"),
    }


if __name__ == "__main__":
    mcp.run()
