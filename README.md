# SiteSelect Knowledge Assistant

A Streamlit chatbot for clinical trial site selection training. Ask about follow-up, confidentiality, questionnaires or handover and check the cited procedure in the chat. The assistant can ask for clarification or decline unsupported requests.

**Use fictional examples only.** The 15 included documents are training materials. Do not enter real site, patient, company or study information.

## 1. Run locally without API keys

Tested with Python 3.14.7 on macOS. Install Git and Python, then run these commands in Terminal.

```bash
git clone https://github.com/akilasundaramurthy-collab/Site_Selection_RAG.git
cd Site_Selection_RAG
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install --no-deps -e .
python -m pip check
python -m siteselect.ingestion --write
python -m siteselect.indexing
streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8519
```

Open [SiteSelect on this computer](http://127.0.0.1:8519/). Keep **Enable live requests** off for the offline walkthrough. Press Control-C in Terminal to stop the server.

- **Chat Assistant** — click **Can I send it?** and then **Ask** to see a clarification. **New chat** clears the conversation. A question that needs model generation will display a connection notice while offline.
- **Knowledge Base** — browse 15 documents and 45 sections. Index verification dates appear only after a successful deployment.
- **RAG Playground** — choose **BM25 keyword** with reranking off. Search for `handover acceptance Site Owner` and expand the passages.
- **Course Summary** — view saved aggregate results without generating new answers. The detailed Evaluation Dashboard requires private run files, which are intentionally excluded.

## 2. Optional live chatbot setup

Live answers require your own Gemini, Mistral and Pinecone accounts. Requests may incur charges. Use an isolated Pinecone project where you have permission to create an index. Stop Streamlit first or use another terminal in the project folder with the virtual environment activated.

```bash
git check-ignore .env
test -e .env || (umask 077 && cp .env.example .env)
chmod 600 .env
open -e .env
```

The first command should print `.env`. Set the three blank variables in your local editor and save. Never commit or share the file.

| Local variable | Purpose |
|---|---|
| GEMINI_API_KEY | Query and document embeddings, optional comparison answers and evaluation |
| MISTRAL_API_KEY | Primary answer generation |
| PINECONE_API_KEY | Vector index, search and optional hosted reranking |

Run the offline checks first. The doctor checks Git protection, file permissions, installed packages and credential presence without printing key values.

```bash
python -m siteselect.doctor
python -m siteselect.ingestion --write
python -m siteselect.indexing
```

Only if you authorize cloud requests, inspect your Pinecone project with `python -m siteselect.indexing --inspect`. Review the index name, dimensions and deployment plan. The optional command below **creates an index if absent and writes data**. It sends fictional chunks to Gemini, stores the embeddings and metadata in Pinecone, then verifies both namespaces.

```bash
python -m siteselect.indexing --publish
```

The deployment uses `siteselect-knowledge`, serverless AWS us-east-1, cosine similarity and 1,536 dimensions. It creates separate namespaces for 45 whole sections and 45 fixed windows. Keep the generated local manifests and verification receipts in `artifacts/indexing/`. A fresh clone cannot adopt an existing namespace without its matching local manifest. If a conflict appears, stop and check your project and original deployment files.

Restart Streamlit using the command above. In **Chat Assistant**, turn on **Enable live requests**, choose **Mistral** and ask “What is the follow-up interval?” Expand **Source excerpts** and check the cited document, version and section. Disable live requests after use.

## How it works

The loader validates the [15 fictional TXT originals](starter_kit/knowledge_corpus/) against the [document register](starter_kit/document_register.csv) and [45 labeled sections](starter_kit/corpus_sections.json). The JSON is required for validation. The prompt stays separate from the searchable corpus.

LangGraph routes each question. The default uses Gemini Embedding 2 and Pinecone to rank ten section candidates and retain five. Mistral Small selects source sentences. The validator checks text, source offsets and citations before displaying them. Gemini 3.1 Flash-Lite is the comparison model. The retrieval module also supports BM25, hybrid rank fusion and optional hosted reranking.

For a document update, keep the original release intact. Update the versioned register, section JSON and TXT originals together in a separate working copy. Rebuild local snapshots, inspect the new namespace plan and verify both new namespaces before switching. Keep previous receipts for rollback.

## Evaluation snapshot

Ten development questions informed configuration selection. A separate ten-question holdout was evaluated once. Complete retrieval reached 7/7 answerable holdout questions. The median response time was 1.643 seconds. Eight responses passed, one failed and **Q11 remains pending**. The assistant handled four of five fallback cases across both splits. Faithfulness remains unresolved because one case is unscored.

[Aggregate metrics](docs/evidence/metrics.csv) include the original and reviewed versions of the same runs. Do not add those versions together. Private questions, answer keys, detailed exports, deployment data, local credentials and submission materials are excluded. The evaluation source is included for transparency. The private benchmark is unavailable in this checkout.
