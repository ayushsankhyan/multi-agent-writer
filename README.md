# Multi-Agent Writer

A sequential researcher-to-writer workflow with a FastAPI entry point. The researcher generates two queries, collects Tavily results, and synthesizes notes. The writer turns the notes into a Markdown article.

## Run locally

From the repository root, create and activate a virtual environment. On macOS or Linux, use `source .venv/bin/activate`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
# Fill in GROQ_API_KEY and TAVILY_API_KEY in .env.
python -m uvicorn main:app --reload
```

## Try it

Open [Swagger UI](http://127.0.0.1:8000/docs) and submit to `POST /write`:

```json
{"topic":"How retrieval-augmented generation works"}
```

The response includes the headline, article, word count, search queries, source URLs, and pipeline name. `GET /` describes the two stages.

## Repository layout

```text
main.py            HTTP routes and request validation
workflow.py        Researcher and writer stages
.env.example       Groq and Tavily configuration
requirements.txt   Runtime dependencies
Procfile           Uvicorn entry point for deployment
```

## Scope and limitations

`GROQ_MODEL` defaults to `openai/gpt-oss-120b`. Choose another model from [Groq's supported model list](https://console.groq.com/docs/models) if needed. Provider calls use your API accounts and may incur charges. Keep `.env` out of version control. Use the returned source list to review claims before publishing. There is no automated fact-check or publishing step.

Built by [Ayush Sankhyan](https://github.com/ayushsankhyan).
