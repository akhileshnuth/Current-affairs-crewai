import os
import sys
from dotenv import load_dotenv
from crewai import Task, Crew, Process

load_dotenv()

from config import SEARCH_API_KEY_NAME, TODAY
missing = [k for k in ("OPENAI_API_KEY", SEARCH_API_KEY_NAME) if not os.getenv(k)]
if missing:
    print(f"[ERROR] Missing environment variables: {', '.join(missing)}")
    print("Copy .env.example → .env and fill in your API keys.")
    sys.exit(1)

from agents.researcher   import researcher
from agents.fact_checker import fact_checker
from agents.summarizer   import summarizer


# Task definitions
def build_tasks(user_query: str) -> tuple[Task, Task, Task]:

    # Task 1 — Research
    research_task = Task(
        description=(
            f"Today's date is {TODAY}.\n"
            f"The user wants: '{user_query}'\n\n"
            "Search the web and collect the top 5 most important current affairs "
            "stories from TODAY only. Do not return old or outdated news.\n\n"
            "For each story you must collect:\n"
            "  - Headline\n"
            "  - Source name and URL\n"
            "  - Description of what happened (2-3 sentences)\n"
            "  - Key facts (at least 3 specific data points, numbers, or quotes)\n"
            "  - Topic category (Politics / Economy / Technology / Science / "
            "Conflict / Climate / Society / International)\n\n"
            "Run multiple searches with varied queries to ensure broad topic coverage. "
            "Do not duplicate stories. Prioritise credible sources: Reuters, AP, BBC, "
            "The Guardian, Bloomberg, NYT, Al Jazeera, NDTV, The Hindu."
        ),
        expected_output=(
            "A list of exactly 5 news stories from today, each containing:\n"
            "1. Headline\n"
            "2. Source + URL\n"
            "3. Description (2-3 sentences)\n"
            "4. Key facts (3 bullet points with specifics)\n"
            "5. Category"
        ),
        agent=researcher,
    )

    # Task 2 — Fact-Checking
    fact_check_task = Task(
        description=(
            f"Today's date is {TODAY}.\n\n"
            "You have received 5 news stories from the researcher. "
            "Your job is to fact-check each story using the fact_check_tool.\n\n"
            "For EACH of the 5 stories:\n"
            "  1. Identify the single most important factual claim in the story.\n"
            "  2. Call the fact_check_tool with a JSON input:\n"
            '     {"headline": "<story headline>", "claim": "<key claim to verify>"}\n'
            "  3. Record the tool's output: confidence score, corroborating sources, "
            "     contradicting sources, and verdict.\n\n"
            "After checking all 5 stories, produce a Fact-Check Summary with:\n"
            "  - Story number and headline\n"
            "  - Confidence level: ✅ HIGH / ⚠️ MEDIUM / ❌ LOW / ❓ UNVERIFIED\n"
            "  - Key corroborating sources (up to 3)\n"
            "  - Any contradicting sources\n"
            "  - A one-line verdict\n"
            "  - A ⚠️ FLAGGED label for any story that scores LOW or UNVERIFIED\n\n"
            "Do NOT skip any story. Do NOT fabricate sources. "
            "If the tool returns an error, mark the story as UNVERIFIED and explain why."
        ),
        expected_output=(
            "A Fact-Check Summary for all 5 stories, each with:\n"
            "- Story number and headline\n"
            "- Confidence level (HIGH / MEDIUM / LOW / UNVERIFIED)\n"
            "- Corroborating sources list\n"
            "- Contradicting sources list (if any)\n"
            "- One-line verdict\n"
            "- FLAGGED label for LOW or UNVERIFIED stories"
        ),
        agent=fact_checker,
        context=[research_task],
    )

    # Task 3 — Summarise & Publish
    summarize_task = Task(
        description=(
            f"Today's date is {TODAY}.\n\n"
            "Using the researcher's raw findings AND the fact-checker's validation "
            "report, produce a polished Top 5 Current Affairs Briefing in Markdown.\n\n"

            # DUPLICATE CHECK INSTRUCTION
            "STEP 1 — DUPLICATE CHECK (do this before writing anything):\n"
            "Use the duplicate_check_tool to verify no two stories cover the same event.\n"
            "Compare every pair of stories by passing this JSON to the tool:\n"
            '  {"story_a": {"headline": "<headline 1>", "summary": "<summary 1>"}, '
            '   "story_b": {"headline": "<headline 2>", "summary": "<summary 2>"}}\n'
            "You must check ALL 10 possible pairs: (1,2),(1,3),(1,4),(1,5),(2,3),(2,4),(2,5),(3,4),(3,5),(4,5).\n"
            "  - If a pair is DUPLICATE: drop the story from the less credible source. "
            "    Note the removal at the top of your briefing.\n"
            "  - If a pair is SIMILAR: keep both but add a note under each story: "
            "    '📎 Note: Related coverage — see Story [N].'\n"
            "  - If a pair is UNIQUE: proceed normally, no action needed.\n\n"
            # -------------------------------------------------------------

            "STEP 2 — FORMAT each story exactly like this:\n\n"
            "## [NUMBER]. [HEADLINE]\n"
            "🏷️ **Category:** [CATEGORY]\n"
            "🔗 **Source:** [Source Name](URL)\n"
            "🔎 **Fact-Check:** [✅ HIGH | ⚠️ MEDIUM | ❌ LOW | ❓ UNVERIFIED]\n\n"
            "**📌 Summary**\n"
            "[2-3 sentence clear factual summary of what happened]\n\n"
            "**🔍 Why It Matters**\n"
            "[1-2 sentences on global or regional significance]\n\n"
            "**📋 Key Facts**\n"
            "- [Specific fact 1 with number or detail]\n"
            "- [Specific fact 2 with number or detail]\n"
            "- [Specific fact 3 with number or detail]\n\n"
            "⚠️ **Disclaimer** *(only include this line if confidence is LOW or UNVERIFIED)*\n"
            "This story could not be independently verified across multiple sources. "
            "Treat with caution and refer to the original source.\n\n"
            "---\n\n"
            "After all 5 stories, add a **📊 Quick Digest** section with:\n"
            "- A single italic sentence capturing the overall tone of the day\n"
            "- 3-4 bullet points on the day's major themes\n"
            "- A 'Geographies in Focus' line listing the key regions/countries\n"
            "- An '🔎 Overall Fact-Check Health' line: e.g. "
            "  '4/5 stories HIGH confidence, 1/5 UNVERIFIED'\n\n"
            "Rules:\n"
            "  - Neutral, factual, no opinion\n"
            "  - Never fabricate details not present in the research\n"
            "  - Always include the source URL\n"
            "  - Only include stories from today — reject anything older\n"
            "  - Always show the fact-check badge on every story\n"
            "  - Always add the disclaimer for LOW or UNVERIFIED stories"
        ),
        expected_output=(
            "A complete Markdown-formatted Top 5 Current Affairs Briefing "
            f"dated {TODAY} with 5 numbered stories. Each story must have: "
            "category, fact-check badge, summary, why it matters, 3 key facts, "
            "source link, and a disclaimer for LOW/UNVERIFIED stories. "
            "Ends with Quick Digest including overall fact-check health. "
            "Duplicate stories are removed or flagged as related before publishing."
        ),
        agent=summarizer,
        context=[research_task, fact_check_task],
    )

    return research_task, fact_check_task, summarize_task


# Crew
def build_crew(user_query: str) -> Crew:
    research_task, fact_check_task, summarize_task = build_tasks(user_query)

    crew = Crew(
        agents=[researcher, fact_checker, summarizer],
        tasks=[research_task, fact_check_task, summarize_task],
        process=Process.sequential,
        verbose=False,
    )

    return crew


def main() -> None:
    print("\n📰 Current Affairs Multi-Agent System")
    print("Researcher  →  Fact-Checker  →  Summarizer")
    print("-" * 50)
    print(f"📅 Today: {TODAY}")
    print("-" * 50)

    print("\nExample queries:")
    print("  • Give me today's top 5 current affairs")
    print("  • What are the top 5 news stories from yesterday?")
    print("  • Top 5 technology and AI news this week")
    print()

    try:
        user_query = input("Enter your query (press Enter for default): ").strip()
    except (EOFError, KeyboardInterrupt):
        sys.exit(0)

    if not user_query:
        user_query = "Give me today's top 5 current affairs"

    print(f"\n🚀 Running agents for: {user_query}")
    print("This takes 2-4 minutes — research, fact-checking, and summarising...\n")

    crew = build_crew(user_query)
    result = crew.kickoff()

    print("\n" + "=" * 50)
    print("📰 YOUR BRIEFING")
    print("=" * 50 + "\n")
    print(str(result))


if __name__ == "__main__":
    main()