"""LinkedIn job scraping via python-jobspy."""

from __future__ import annotations

import os
from dataclasses import dataclass

import pandas as pd
from jobspy import scrape_jobs


@dataclass
class SearchParams:
    keywords: str
    location: str = "United States"
    results_wanted: int = 25
    hours_old: int | None = 72  # jobs posted in last 3 days
    remote_only: bool = False
    job_type: str | None = None  # fulltime, parttime, contract, internship


def search_jobs(params: SearchParams, li_at_cookie: str = "") -> pd.DataFrame:
    """Search LinkedIn for jobs matching the given parameters."""
    kwargs: dict = {
        "site_name": ["linkedin"],
        "search_term": params.keywords,
        "location": params.location,
        "results_wanted": params.results_wanted,
        "linkedin_fetch_description": True,
    }

    if params.hours_old:
        kwargs["hours_old"] = params.hours_old
    if params.remote_only:
        kwargs["is_remote"] = True
    if params.job_type:
        kwargs["job_type"] = params.job_type
    if li_at_cookie:
        os.environ["LI_AT_COOKIE"] = li_at_cookie

    df = scrape_jobs(**kwargs)
    return df


def format_jobs_for_llm(df: pd.DataFrame, max_jobs: int = 15) -> str:
    """Format job results as a text block for the LLM to analyze."""
    if df.empty:
        return "No jobs found matching your criteria."

    df = df.head(max_jobs)
    parts: list[str] = []

    for i, row in df.iterrows():
        desc = str(row.get("description") or "")
        if len(desc) > 800:
            desc = desc[:800] + "..."

        parts.append(
            f"--- Job {int(str(i)) + 1} ---\n"
            f"Title: {row.get('title', 'N/A')}\n"
            f"Company: {row.get('company_name', 'N/A')}\n"
            f"Location: {row.get('location', 'N/A')}\n"
            f"Remote: {row.get('is_remote', 'N/A')}\n"
            f"Posted: {row.get('date_posted', 'N/A')}\n"
            f"URL: {row.get('job_url', 'N/A')}\n"
            f"Description:\n{desc}\n"
        )

    return "\n".join(parts)
