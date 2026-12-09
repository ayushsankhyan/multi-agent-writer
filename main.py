from fastapi import FastAPI
from pydantic import BaseModel, Field

from workflow import researcher_agent, writer_agent


app = FastAPI(title="Multi-Agent Writer API")


class TopicRequest(BaseModel):
    topic: str = Field(min_length=1, max_length=1000)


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
