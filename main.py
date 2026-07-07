# main.py
# Stage 7 — Multi-Agent System
# Agent 1: Researcher | Agent 2: Writer

import os
from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from pydantic import BaseModel
from langchain_groq import ChatGroq
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.messages import HumanMessage, SystemMessage

# ─────────────────────────────────────────────────────────
# SHARED RESOURCES
# ─────────────────────────────────────────────────────────
llm         = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
search_tool = TavilySearchResults(max_results=3)

# ─────────────────────────────────────────────────────────
# AGENT 1 — RESEARCHER
# Job: search the web and return structured research notes
# ─────────────────────────────────────────────────────────
def researcher_agent(topic: str) -> dict:
    print(f"\n🔍 RESEARCHER AGENT starting on: {topic}")

    # Step 1: Generate smart search queries for this topic
    query_messages = [
        SystemMessage(content="""You are a research planning expert.
Given a topic, generate 2 specific search queries that will find
the most relevant and current information about it.
The current year is 2026.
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
        results = search_tool.invoke(query)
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


# ─────────────────────────────────────────────────────────
# FASTAPI APP
# ─────────────────────────────────────────────────────────
app = FastAPI(title="Multi-Agent Writer API")


class TopicRequest(BaseModel):
    topic: str


@app.get("/")
def root():
    return {"message": "Multi-Agent Writer API is running!",
            "agents": ["Researcher", "Writer"],
            "endpoint": "POST /write"}


@app.post("/write")
def write_article(request: TopicRequest):
    print(f"\n{'='*50}")
    print(f"NEW REQUEST: {request.topic}")
    print(f"{'='*50}")

    # ── Step 1: Researcher Agent gathers information ──
    research = researcher_agent(request.topic)

    # ── Step 2: Writer Agent creates the article ──
    article  = writer_agent(request.topic, research)

    # ── Step 3: Return complete result ──
    return {
        "topic"         : request.topic,
        "headline"      : article["headline"],
        "article"       : article["article"],
        "word_count"    : article["word_count"],
        "sources_used"  : research["sources"],
        "queries_used"  : research["queries_used"],
        "pipeline"      : "Researcher → Writer"
    }