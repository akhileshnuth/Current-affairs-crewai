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

from agents.researcher import researcher
from agents.summarizer import summarizer


def build_tasks(user_query: str) -> tuple[Task, Task]:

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

    summarize_task = Task(
        description=(
            f"Today's date is {TODAY}.\n\n"
            "Using the research provided, produce a polished Top 5 Current Affairs "
            "Briefing in Markdown format.\n\n"
            "Format each story exactly like this:\n\n"
            "## [NUMBER]. [HEADLINE]\n"
            "🏷️ **Category:** [CATEGORY]\n"
            "🔗 **Source:** [Source Name](URL)\n\n"
            "**📌 Summary**\n"
            "[2-3 sentence clear factual summary of what happened]\n\n"
            "**🔍 Why It Matters**\n"
            "[1-2 sentences on global or regional significance]\n\n"
            "**📋 Key Facts**\n"
            "- [Specific fact 1 with number or detail]\n"
            "- [Specific fact 2 with number or detail]\n"
            "- [Specific fact 3 with number or detail]\n\n"
            "---\n\n"
            "After all 5 stories, add a **📊 Quick Digest** section with:\n"
            "- A single italic sentence capturing the overall tone of the day\n"
            "- 3-4 bullet points on the day's major themes\n"
            "- A 'Geographies in Focus' line listing the key regions/countries\n\n"
            "Rules:\n"
            "  - Neutral, factual, no opinion\n"
            "  - Each summary must be self-contained\n"
            "  - Never fabricate details not present in the research\n"
            "  - Always include the source URL\n"
            "  - Only include stories from today — reject anything older"
        ),
        expected_output=(
            "A complete Markdown-formatted Top 5 Current Affairs Briefing "
            f"dated {TODAY} with 5 numbered stories, category, summary, "
            "why it matters, 3 key facts, source link, and a Quick Digest section."
        ),
        agent=summarizer,
        context=[research_task],
    )

    return research_task, summarize_task


def build_crew(user_query: str) -> Crew:
    research_task, summarize_task = build_tasks(user_query)

    crew = Crew(
        agents=[researcher, summarizer],
        tasks=[research_task, summarize_task],
        process=Process.sequential,
        verbose=False,
    )

    return crew


def main() -> None:
    print("\n📰 Current Affairs Multi-Agent System")
    print("Researcher (Firecrawl)  →  Summarizer (GPT-4o-mini)")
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
    print("This takes 1-3 minutes while agents search and summarise...\n")

    crew = build_crew(user_query)
    result = crew.kickoff()

    print("\n" + "=" * 50)
    print("📰 YOUR BRIEFING")
    print("=" * 50 + "\n")
    print(str(result))


if __name__ == "__main__":
    main()