import os, json, re
from datetime import datetime
from dotenv import load_dotenv
from crewai.tools import BaseTool
from firecrawl import FirecrawlApp
load_dotenv()

SEARCH_API_KEY_NAME = "FIRECRAWL_API_KEY"
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

TODAY = datetime.now().strftime("%B %d, %Y")       
TODAY_SHORT = datetime.now().strftime("%Y-%m-%d") 

# Tool 1: FirecrawlSnippetTool
class FirecrawlSnippetTool(BaseTool):
    name: str = "firecrawl_news_search"
    description: str = (
        "Search the web for current news articles. "
        "Input: a search query string. "
        "Returns: a list of news headlines, URLs, and short descriptions."
    )

    def _run(self, query: str) -> str:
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


# Tool 2: FactCheckTool
class FactCheckTool(BaseTool):
    name: str = "fact_check_tool"
    description: str = (
        "Fact-check a news claim by cross-validating it against multiple "
        "independent web sources. "
        "Input: a JSON-style string with 'headline' and 'claim' keys, e.g. "
        "'{\"headline\": \"...\", \"claim\": \"...\"}'. "
        "Returns: confidence score (HIGH/MEDIUM/LOW/UNVERIFIED), "
        "corroborating sources, contradicting sources, and a verdict."
    )
    HIGH_THRESHOLD: int   = 3
    MEDIUM_THRESHOLD: int = 1

    def _run(self, input_str: str) -> str:
        
        headline, claim = self._parse_input(input_str)
        if not headline and not claim:
            return "ERROR: Could not parse input."
        app = FirecrawlApp(api_key=os.getenv("FIRECRAWL_API_KEY"))
        query_a = f"{headline} {TODAY_SHORT}"
        query_b = f"{claim[:120]} confirmed report {TODAY_SHORT}"
        raw_sources: list[dict] = []
        for query in (query_a, query_b):
            try:
                resp = app.search(query, params={"limit": 4})
                if resp and "data" in resp:
                    raw_sources.extend(resp["data"])
            except Exception as e:
                raw_sources.append({"title": f"Search error: {e}", "url": "", "description": ""})
        seen_urls: set[str] = set()
        unique_sources: list[dict] = []
        for src in raw_sources:
            url = src.get("url", "").strip()
            if url and url not in seen_urls:
                seen_urls.add(url)
                unique_sources.append(src)
        if not unique_sources:
            return self._format_report(headline, claim, "UNVERIFIED", [], [], "No sources found.")
        corroborating: list[str] = []
        contradicting: list[str] = []
        claim_keywords = self._extract_keywords(claim + " " + headline)
        for src in unique_sources:
            title = src.get("title", "")
            desc  = (src.get("description") or src.get("snippet") or "")[:400]
            url   = src.get("url", "")
            domain = self._domain(url)
            text_blob = (title + " " + desc).lower()
            match_score = sum(1 for kw in claim_keywords if kw in text_blob)
            negation_phrases = ["false","denied","no evidence","debunked","misleading","incorrect","not true","disputed","fake","misinformation","unconfirmed"]
            has_negation = any(p in text_blob for p in negation_phrases)
            if has_negation and match_score >= 2:
                contradicting.append(f"{domain} — {title[:80]}  [{url}]")
            elif match_score >= 2:
                corroborating.append(f"{domain} — {title[:80]}  [{url}]")
        n_corr = len(corroborating)
        n_cont = len(contradicting)
        if n_cont > 0 and n_corr == 0:
            confidence, note = "LOW", f"{n_cont} source(s) actively contradict this claim."
        elif n_cont > 0 and n_corr > 0:
            confidence, note = "MEDIUM", f"Mixed signals: {n_corr} support, {n_cont} contradict."
        elif n_corr >= self.HIGH_THRESHOLD:
            confidence, note = "HIGH", f"{n_corr} independent source(s) corroborate this claim."
        elif n_corr >= self.MEDIUM_THRESHOLD:
            confidence, note = "MEDIUM", f"Only {n_corr} source(s) found. Claim is plausible but not widely confirmed."
        else:
            confidence, note = "UNVERIFIED", "No sources corroborated this specific claim."
        return self._format_report(headline, claim, confidence, corroborating, contradicting, note)

    def _parse_input(self, input_str: str) -> tuple[str, str]:
        try:
            data = json.loads(input_str)
            return data.get("headline", ""), data.get("claim", "")
        except Exception:
            stripped = input_str.strip().strip("'\"")
            return stripped, stripped

    def _extract_keywords(self, text: str) -> list[str]:
        stop = {"about","after","again","also","been","before","being","between","could","every","first","found","from","have","into","more","most","other","over","said","some","such","than","that","their","them","then","there","these","they","this","those","through","under","were","what","when","where","which","while","will","with","would","your"}
        words = re.findall(r"[a-zA-Z]{5,}", text.lower())
        return list({w for w in words if w not in stop})

    def _domain(self, url: str) -> str:
        m = re.search(r"https?://(?:www\.)?([^/]+)", url)
        return m.group(1) if m else url[:40]

    def _format_report(self, headline, claim, confidence, corroborating, contradicting, note):
        emoji_map = {"HIGH": "✅", "MEDIUM": "⚠️", "LOW": "❌", "UNVERIFIED": "❓"}
        emoji = emoji_map.get(confidence, "❓")
        corr_block = "\n".join(f"  • {s}" for s in corroborating) or "  None found."
        cont_block = "\n".join(f"  • {s}" for s in contradicting) or "  None found."
        return (
            f"=== FACT-CHECK REPORT ===\n"
            f"Headline : {headline}\nClaim    : {claim[:200]}\n"
            f"\n{emoji} CONFIDENCE: {confidence}\nVerdict  : {note}\n"
            f"\nCorroborating Sources ({len(corroborating)}):\n{corr_block}\n"
            f"\nContradicting Sources ({len(contradicting)}):\n{cont_block}\n"
            f"========================="
        )

# Instantiate tools for import by agents
search_tool     = FirecrawlSnippetTool()
fact_check_tool = FactCheckTool()

# Tool 3: DuplicateCheckTool
class DuplicateCheckTool(BaseTool):

    name: str = "duplicate_check_tool"
    description: str = (
        "Check whether two news stories cover the same event. "
        "Input: a JSON string with keys 'story_a' and 'story_b', each containing "
        "'headline' and optionally 'summary'. Example: "
        "'{\"story_a\": {\"headline\": \"...\", \"summary\": \"...\"}, "
        "\"story_b\": {\"headline\": \"...\", \"summary\": \"...\"}}'. "
        "Returns: similarity score, verdict (DUPLICATE/SIMILAR/UNIQUE), "
        "overlapping keywords, and a recommendation."
    )

    # similarity thresholds
    DUPLICATE_THRESHOLD: float = 0.55   # ≥ 0.55 → same event, drop one
    SIMILAR_THRESHOLD:   float = 0.30   # ≥ 0.30 → overlapping, review needed

    # Words to always ignore (domain-neutral stopwords + news filler words)
    STOPWORDS: set = {
        "about", "after", "again", "also", "amid", "as", "at", "been",
        "before", "being", "between", "both", "but", "by", "could",
        "during", "each", "every", "first", "for", "from", "have",
        "into", "its", "just", "more", "most", "new", "not", "now",
        "of", "on", "one", "other", "our", "over", "report", "said",
        "says", "since", "some", "such", "than", "that", "the", "their",
        "them", "then", "there", "these", "they", "this", "those",
        "through", "today", "under", "up", "were", "what", "when",
        "where", "which", "while", "will", "with", "would", "your",
    }

    def _run(self, input_str: str) -> str:
        import json

        # parse input
        try:
            data = json.loads(input_str)
            story_a = data.get("story_a", {})
            story_b = data.get("story_b", {})
        except Exception:
            return "ERROR: Invalid JSON input. Provide {\"story_a\": {...}, \"story_b\": {...}}"

        if not story_a or not story_b:
            return "ERROR: Both 'story_a' and 'story_b' must be provided."

        # build text blobs from headline + summary
        text_a = (story_a.get("headline", "") + " " + story_a.get("summary", "")).strip()
        text_b = (story_b.get("headline", "") + " " + story_b.get("summary", "")).strip()

        if not text_a or not text_b:
            return "ERROR: Each story must have at least a 'headline'."

        # extract keyword sets
        keywords_a = self._extract_keywords(text_a)
        keywords_b = self._extract_keywords(text_b)

        if not keywords_a or not keywords_b:
            return "ERROR: Could not extract keywords from one or both stories."

        # Jaccard similarity
        intersection = keywords_a & keywords_b
        union        = keywords_a | keywords_b
        score        = len(intersection) / len(union) if union else 0.0
        score_pct    = round(score * 100, 1)

        # verdict
        if score >= self.DUPLICATE_THRESHOLD:
            verdict = "🔴 DUPLICATE"
            recommendation = (
                "These two stories cover the same event. "
                "Remove one and keep the story from the more credible source."
            )
        elif score >= self.SIMILAR_THRESHOLD:
            verdict = "🟡 SIMILAR"
            recommendation = (
                "These stories share significant overlap. "
                "Review both — they may be different angles on the same event. "
                "Keep both only if they offer clearly distinct perspectives."
            )
        else:
            verdict = "🟢 UNIQUE"
            recommendation = "These stories cover distinct events. Both can be included."

        # format output
        overlap_words = ", ".join(sorted(intersection)) or "None"

        return (
            f"=== DUPLICATE CHECK REPORT ===\n"
            f"Story A : {story_a.get('headline', 'N/A')[:100]}\n"
            f"Story B : {story_b.get('headline', 'N/A')[:100]}\n"
            f"\nSimilarity Score : {score_pct}%  "
            f"(DUPLICATE ≥ {int(self.DUPLICATE_THRESHOLD*100)}% | "
            f"SIMILAR ≥ {int(self.SIMILAR_THRESHOLD*100)}% | "
            f"UNIQUE < {int(self.SIMILAR_THRESHOLD*100)}%)\n"
            f"\n{verdict}\n"
            f"Recommendation : {recommendation}\n"
            f"\nOverlapping Keywords ({len(intersection)}): {overlap_words}\n"
            f"=============================="
        )

    # helpers

    def _extract_keywords(self, text: str) -> set[str]:
        """Lowercase meaningful words (> 4 chars) minus stopwords."""
        import re
        words = re.findall(r"[a-zA-Z]{5,}", text.lower())
        return {w for w in words if w not in self.STOPWORDS}

duplicate_check_tool = DuplicateCheckTool()