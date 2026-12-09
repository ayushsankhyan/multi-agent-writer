import os
from datetime import datetime, timezone

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from tavily import TavilyClient
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()

def model_client():
    return ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0)


def search(query: str) -> list[dict]:
    client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    return client.search(query=query, max_results=3).get("results", [])


# ─────────────────────────────────────────────────────────
# AGENT 1 — RESEARCHER
# Job: search the web and return structured research notes
# ─────────────────────────────────────────────────────────
def researcher_agent(topic: str) -> dict:
    llm = model_client()
    today = datetime.now(timezone.utc).date().isoformat()
    print(f"\n🔍 RESEARCHER AGENT starting on: {topic}")

    # Step 1: Generate smart search queries for this topic
    query_messages = [
        SystemMessage(content=f"""You are a research planning expert.
Given a topic, generate 2 specific search queries that will find
the most relevant and current information about it.
Today is {today}.
Reply with ONLY 2 search queries, one per line, nothing else."""),
        HumanMessage(content=f"Topic: {topic}")
    ]

    queries_response = llm.invoke(query_messages).content.strip()
    queries = [q.strip() for q in queries_response.split('\n') if q.strip()][:2]
    print(f"📋 Search queries: {queries}")

    # Step 2: Search for each query
    all_results = []
    for query in queries:
        print(f"🌐 Searching: {query}")
        results = search(query)
        for r in results:
            all_results.append({
                "query": query,
                "content": r.get("content", ""),
                "url": r.get("url", "")
            })

    # Step 3: Synthesize raw search results into clean research notes
    raw_text = "\n\n".join([
        f"Source: {r['url']}\n{r['content']}"
        for r in all_results
    ])

    synthesis_messages = [
        SystemMessage(content="""You are a research analyst.
Synthesize the provided search results into clean, structured research notes.
Organize by key themes. Include specific facts, numbers, and dates where available.
Flag any conflicting information.
Write in a neutral, factual tone."""),
        HumanMessage(content=f"""Topic: {topic}

Raw search results:
{raw_text}

Please synthesize these into structured research notes.""")
    ]

    research_notes = llm.invoke(synthesis_messages).content.strip()
    print(f"✅ RESEARCHER done — {len(research_notes)} chars of notes")

    return {
        "topic": topic,
        "queries_used": queries,
        "sources": [r["url"] for r in all_results],
        "research_notes": research_notes
    }


# ─────────────────────────────────────────────────────────
# AGENT 2 — WRITER
# Job: take research notes and write a polished article
# ─────────────────────────────────────────────────────────
def writer_agent(topic: str, research: dict) -> dict:
    llm = model_client()
    print(f"\n✍️  WRITER AGENT starting on: {topic}")

    writing_messages = [
        SystemMessage(content="""You are a professional tech writer.
Write clear, engaging, well-structured articles based on research notes.

Your articles must have:
- A compelling headline
- An introduction that hooks the reader
- 3-4 main sections with subheadings
- Specific facts and examples from the research
- A conclusion with key takeaways

Write for a technically-informed audience.
Use markdown formatting with ## for section headers.
Length: 400-600 words."""),
        HumanMessage(content=f"""Write an article about: {topic}

Based on these research notes:
{research['research_notes']}

Sources available:
{chr(10).join(research['sources'][:3])}

Write a complete, polished article now.""")
    ]

    article = llm.invoke(writing_messages).content.strip()
    print(f"✅ WRITER done — {len(article)} chars")

    # Count words
    word_count = len(article.split())

    return {
        "headline": article.split('\n')[0].replace('#', '').strip(),
        "article": article,
        "word_count": word_count
    }
