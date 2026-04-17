import os
from datetime import datetime
from dotenv import load_dotenv
from crewai.tools import BaseTool
from firecrawl import FirecrawlApp

load_dotenv()

SEARCH_API_KEY_NAME = "FIRECRAWL_API_KEY"
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# Today's date injected at runtime — forces Firecrawl to fetch fresh results
TODAY = datetime.now().strftime("%B %d, %Y")        # e.g. "April 17, 2026"
TODAY_SHORT = datetime.now().strftime("%Y-%m-%d")   # e.g. "2026-04-17"


class FirecrawlSnippetTool(BaseTool):
    name: str = "firecrawl_news_search"
    description: str = (
        "Search the web for current news articles. "
        "Input: a search query string. "
        "Returns: a list of news headlines, URLs, and short descriptions."
    )

    def _run(self, query: str) -> str:
        # Always append today's date to every query so Firecrawl returns fresh results
        dated_query = f"{query} {TODAY_SHORT}"

        app = FirecrawlApp(api_key=os.getenv("FIRECRAWL_API_KEY"))
        response = app.search(dated_query, params={"limit": 5})

        if not response or "data" not in response:
            return "No results found."

        results = []
        for item in response["data"]:
            title = item.get("title", "No title")
            url   = item.get("url", "")
            desc  = item.get("description") or item.get("snippet") or ""
            desc  = desc[:300].strip()
            results.append(f"- {title}\n  URL: {url}\n  Summary: {desc}")

        return "\n\n".join(results) if results else "No results found."


search_tool = FirecrawlSnippetTool()