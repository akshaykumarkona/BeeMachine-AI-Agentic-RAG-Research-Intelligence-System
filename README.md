# BeeMachine AI — Adaptive RAG Research Assistant using LangGraph

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Workflow%20Orchestration-1C3C3C)
![Gemini](https://img.shields.io/badge/Google-Gemini-4285F4?logo=google)
![Streamlit](https://img.shields.io/badge/Streamlit-Application-FF4B4B?logo=streamlit&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Database-orange)
![Hugging Face](https://img.shields.io/badge/HuggingFace-Embeddings-FFD21E?logo=huggingface)
![LangSmith](https://img.shields.io/badge/LangSmith-Observability-purple)
![Architecture](https://img.shields.io/badge/Architecture-Adaptive%20RAG-blue)
![Version](https://img.shields.io/badge/Version-2.0-brightgreen)

An intelligent, cost-optimized research assistant powered by Adaptive Retrieval-Augmented Generation (RAG), LangGraph, Google Gemini, semantic retrieval, LLM-as-a-Judge evaluation, and intelligent source routing.

BeeMachine AI transforms laboratory information, scientific literature, entomology knowledge, and external information sources into an accessible conversational research experience.

---

## Live Application

**[Launch BeeMachine AI](https://ai-research-chatbot-using-langgraph.streamlit.app/)**

### Application Preview

![BeeMachine AI Application](assets/Application%20Screenshot.png)

### Application Demonstration

![Application Demonstration](assets/Demo_1.gif)

[Watch the Complete Application Walkthrough](assets/Demo.mp4)

---

## Performance Highlights

| Performance Metric | Result |
|---|---:|
| Average response latency reduction | **48.6%** |
| Preferred knowledge source utilization | **93.33%** |
| Improvement in preferred source utilization | **20 percentage points** |
| Internal answer acceptance rate | **100%** |
| Average internal answer quality score | **9.993/10** |
| Reduction in total retries | **26.7%** |
| Paid search requests during optimized benchmark | **0** |
| Scientific knowledge base source text | **~300,000 lines** |

Results are based on a 90-question entomology benchmark comparing earlier and optimized backend implementations. Paid search was disabled during the optimized evaluation. Internal quality scores do not represent independently verified scientific accuracy.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Project Evolution](#project-evolution)
- [Architecture Comparison](#architecture-comparison)
- [Current System Architecture](#current-system-architecture)
- [Adaptive Query Routing](#adaptive-query-routing)
- [Knowledge Bases and Retrieval](#knowledge-bases-and-retrieval)
- [LLM-as-a-Judge Evaluation](#llm-as-a-judge-evaluation)
- [Intelligent Retry Mechanism](#intelligent-retry-mechanism)
- [Cost Optimization](#cost-optimization)
- [Observability and Monitoring](#observability-and-monitoring)
- [Evaluation and Performance Benchmark](#evaluation-and-performance-benchmark)
- [Security and Reliability](#security-and-reliability)
- [Technology Stack](#technology-stack)
- [Repository Structure](#repository-structure)
- [Installation and Local Setup](#installation-and-local-setup)
- [Deployment](#deployment)
- [Example Use Cases](#example-use-cases)
- [Limitations](#limitations)
- [Future Enhancements](#future-enhancements)
- [Author](#author)

---

## Project Overview

BeeMachine AI is a domain-aware Generative AI research assistant designed to support researchers, students, educators, and individuals interested in entomology, bee biology, pollinator science, and laboratory research.

The application combines Large Language Models, persistent vector databases, scientific literature retrieval, and external web search through a stateful LangGraph workflow.

Unlike conventional RAG applications that follow a fixed retrieval pipeline, BeeMachine AI dynamically determines how to retrieve information based on the nature of the user's question, available evidence, answer quality, and external search requirements.

The system emphasizes:

- Adaptive information retrieval.
- Evidence-grounded response generation.
- Structured answer quality evaluation.
- Intelligent retrieval and regeneration.
- External API cost optimization.
- Retrieval transparency and source attribution.
- Workflow observability.
- Modular application architecture.

---

## Problem Statement

Research information is often distributed across laboratory websites, scientific publications, educational resources, textbooks, and external information sources.

Users must manually search multiple platforms, identify relevant information, evaluate source credibility, and consolidate findings.

Conventional LLM-based applications introduce additional challenges:

- Hallucinated or unsupported responses.
- Outdated scientific information.
- Inefficient retrieval pipelines.
- Unnecessary external API requests.
- High response latency.
- Limited answer quality validation.
- Lack of transparency into retrieval decisions.
- Difficulty monitoring token usage and operational costs.

BeeMachine AI addresses these challenges through an adaptive, evaluation-driven RAG architecture that prioritizes relevant knowledge sources and validates generated responses before presenting them to users.

---

## Project Evolution

The project has evolved from a hierarchical Hybrid RAG application into a modular, evaluation-driven Adaptive RAG system.

Both implementations are preserved in this repository to demonstrate the architectural evolution and engineering improvements.

| Version | GitHub Branch | Architecture |
|---|---|---|
| V1.0 — Original Implementation | [v1-legacy](https://github.com/akshaykumarkona/AI-Research-Assistant-using-LangGraph/tree/v1-legacy) | Hierarchical Hybrid RAG |
| V2.0 — Current Implementation | [main](https://github.com/akshaykumarkona/AI-Research-Assistant-using-LangGraph/tree/main) | Adaptive RAG with LLM-as-a-Judge, cost controls and observability |

**[Compare V1.0 and V2.0 Source Code](https://github.com/akshaykumarkona/AI-Research-Assistant-using-LangGraph/compare/v1-legacy...main)**

### V1.0 — Hierarchical Hybrid RAG

The original implementation followed a predefined retrieval hierarchy.

The system attempted to retrieve information from the laboratory knowledge base, followed by the scientific knowledge base, Wikipedia, and Google Search when additional information was required.

The original architecture established the foundation for combining domain-specific semantic retrieval with external knowledge sources.

### V2.0 — Adaptive, Evaluation-Driven RAG

The redesigned implementation introduces intelligent query classification, category-dependent retrieval strategies, evidence aggregation, structured answer evaluation, conditional retries, controlled paid search, and workflow monitoring.

Instead of treating every question identically, the application dynamically adapts its execution strategy based on the user's information requirements.

---

## Architecture Comparison

### Previous Architecture — V1.0

![Original V1 Architecture](https://raw.githubusercontent.com/akshaykumarkona/AI-Research-Assistant-using-LangGraph/v1-legacy/my_graph.png)

The original workflow used a predefined hierarchy of retrieval sources.

```mermaid
flowchart TD
    A([User Question]) --> B[Lab Knowledge Base - DB1]
    B --> C{Relevant Information?}

    C -->|Yes| H[LLM Answer Generation]
    C -->|No| D[Scientific Knowledge Base - DB2]

    D --> E{Relevant Information?}
    E -->|Yes| H
    E -->|No| F[Wikipedia]

    F --> G{Sufficient Information?}
    G -->|Yes| H
    G -->|No| I[Google Search - SerpAPI]

    I --> H
    H --> J([Final Answer])

    classDef process fill:#e3f1fa,stroke:#cbdde8,color:#005a9c
    classDef decision fill:#fcf3ec,stroke:#f0e2d7,color:#914d26
    classDef output fill:#edf7ee,stroke:#d8ead9,color:#306b38

    class A,B,D,F,H,I process
    class C,E,G decision
    class J output
```

### Current Architecture — V2.0

The updated architecture introduces dynamic query routing, evidence-driven generation, independent answer evaluation, and adaptive retry strategies.

![BeeMachine AI V2 Architecture](assets/architecture.png)

### Architectural Improvements

| Component | V1.0 — Previous | V2.0 — Current |
|---|---|---|
| Architecture | Hierarchical Hybrid RAG | Adaptive, evaluation-driven RAG |
| Query processing | Predefined retrieval hierarchy | Gemini-based query classification |
| Retrieval routing | Fixed source order | Category-dependent source selection |
| Query categories | Common retrieval workflow | Four distinct query categories |
| Local retrieval | Two vector databases | Two vector databases with adaptive prioritization |
| External retrieval | Wikipedia and Google | Wikipedia, DDGS, CrossRef, Semantic Scholar and Google |
| Scientific literature | Limited dedicated retrieval | Scholarly publication retrieval |
| Evidence management | Sequential retrieval | Evidence accumulation and deduplication |
| Answer generation | LLM-generated responses | Evidence-aware Gemini generation |
| Answer evaluation | Limited validation | Structured LLM-as-a-Judge |
| Quality assessment | Limited | Five weighted evaluation dimensions |
| Acceptance criteria | Basic response handling | Strict multidimensional quality gate |
| Retry mechanism | Retrieval fallback | Evaluation-driven adaptive retries |
| Evaluator failures | Limited handling | Evaluator-specific retry strategy |
| Paid search | Hierarchical fallback | Conditional authorization |
| Search budget | No dedicated budget mechanism | SQLite-backed daily request accounting |
| Search caching | Limited | Configurable caching and freshness controls |
| Token monitoring | Limited | Token usage tracking |
| Observability | Limited | LangSmith integration |
| Citation handling | Basic references | Evidence-linked citations and validation |
| Failure handling | Basic fallback | Controlled rejection and predefined fallback |
| Application structure | Single application script | Modular backend and frontend |
| User interface | Original chatbot | Redesigned conversational interface |

### Engineering Decisions

| Engineering Decision | Motivation |
|---|---|
| Adaptive retrieval instead of fixed retrieval | Reduce unnecessary retrieval operations |
| Query-specific source prioritization | Improve relevance of retrieved information |
| Separate generator and evaluator models | Introduce explicit answer quality assessment |
| Evidence accumulation | Combine useful information across retrieval sources |
| Evidence deduplication | Reduce repeated context |
| Free-source prioritization | Reduce dependency on paid search APIs |
| Conditional paid search | Control unnecessary external API consumption |
| Bounded retries | Balance answer quality, latency and cost |
| Modular frontend and backend | Improve maintainability and extensibility |
| LangSmith integration | Improve visibility into AI workflow execution |

---

## Current System Architecture

BeeMachine AI V2.0 consists of six major architectural layers.

### 1. Presentation Layer

- Streamlit conversational interface.
- User question submission.
- Answer and reference visualization.
- Response quality and execution metadata.
- Session-based conversation display.

### 2. Orchestration Layer

- LangGraph StateGraph.
- Stateful workflow execution.
- Conditional node transitions.
- Intelligent query classification.
- Adaptive source routing.
- Retry and termination management.

### 3. Knowledge Retrieval Layer

- Laboratory ChromaDB knowledge base.
- Scientific ChromaDB knowledge base.
- Hugging Face semantic embeddings.
- Wikipedia retrieval.
- DDGS web search.
- CrossRef and Semantic Scholar retrieval.
- Conditionally authorized SerpAPI search.

### 4. Evidence and Generation Layer

- Evidence collection.
- Evidence accumulation.
- Normalized-text and URL-based deduplication.
- Source metadata preservation.
- Context preparation.
- Gemini answer generation.

### 5. Evaluation and Quality Control Layer

- Separate Gemini evaluator.
- Pydantic-validated structured evaluation.
- Weighted quality scoring.
- Individual quality thresholds.
- Completeness assessment.
- Citation validation.
- Critical-error detection.
- Adaptive retry decisions.

### 6. Operational Layer

- LangSmith observability.
- Token usage monitoring.
- Response latency tracking.
- Search caching.
- SQLite-backed search budget.
- API credential management.
- Controlled failure handling.

### Executable LangGraph Workflow

The following diagram is generated directly from the compiled LangGraph implementation.

![Executable LangGraph Workflow](assets/langgraph_workflow.png)

The detailed system architecture describes the internal responsibilities of the application, while the executable workflow represents the actual graph nodes and conditional transitions.

---

## Adaptive Query Routing

The system uses Gemini to classify incoming questions into four categories.

| Category | Purpose | Example |
|---|---|---|
| LAB_SPECIFIC | Laboratory members, projects, publications and research activities | What research projects does the laboratory conduct? |
| SCHOLARLY | Scientific literature, entomology and domain-specific knowledge | How does Varroa destructor affect honey bee colonies? |
| GENERAL | Stable general knowledge and conceptual questions | What is a Python dictionary? |
| WEB_SEARCH | Current information and time-sensitive questions | What are the latest developments in pollinator conservation? |

### Category-Dependent Retrieval

| Query Category | Initial Strategy | Additional Sources |
|---|---|---|
| LAB_SPECIFIC | Laboratory KB — DB1 | Scientific KB and eligible external sources |
| SCHOLARLY | Scientific KB — DB2 | Laboratory KB, Wikipedia, scholarly and web retrieval |
| GENERAL | General knowledge generation | External retrieval when additional evidence is needed |
| WEB_SEARCH | Free web retrieval | Other eligible external sources and conditional paid search |

The workflow does not execute every retrieval source for every question.

Additional retrieval is determined by available evidence, source eligibility, evaluation feedback, and retry constraints.

This approach reduces unnecessary retrieval operations while maintaining access to multiple information sources.

---

## Knowledge Bases and Retrieval

### DB1 — Laboratory Knowledge Base

A persistent ChromaDB vector database containing laboratory-specific information.

Knowledge domains include:

- Laboratory information.
- Researcher and faculty profiles.
- Research projects.
- Scientific publications.
- Laboratory activities and resources.

Directory:

`small_db_using_HF_baai_bge/`

### DB2 — Scientific Knowledge Base

A larger persistent ChromaDB vector database derived from approximately 300,000 lines of scientific and educational source text.

Knowledge domains include:

- Entomology.
- Bee biology.
- Pollinator science.
- Agriculture.
- Insect behavior.
- Scientific and educational resources.

Directory:

`large_embeddings_baai_bge/`

### Semantic Retrieval

The application uses Hugging Face BAAI BGE embeddings to represent user questions and retrieve semantically relevant information.

| Configuration | Value |
|---|---|
| Vector database | ChromaDB |
| Default embedding model | BAAI/bge-small-en-v1.5 |
| Local retrieval strategy | Semantic similarity search |
| Top-k retrieval | 5 |
| Maximum accumulated evidence | 20 items |
| Deduplication | Normalized text and URL |
| Embedding configuration | Environment-configurable |

Embedding models must remain compatible with the models used to construct the corresponding persistent vector indexes.

### External Knowledge Sources

| Knowledge Source | Purpose |
|---|---|
| Wikipedia | Established factual and educational information |
| DDGS | Free external web retrieval |
| CrossRef | Scientific publication metadata and available abstracts |
| Semantic Scholar | Scientific literature and available abstracts |
| SerpAPI | Conditionally authorized Google Search |

### Evidence Management

Retrieved evidence is accumulated across eligible retrieval operations.

The evidence management mechanism:

- Preserves useful information from previous retrieval attempts.
- Removes duplicate content.
- Preserves available source metadata.
- Limits the maximum accumulated evidence.
- Provides supporting context to the answer generator.
- Supports source-linked citations.

---

## LLM-as-a-Judge Evaluation

A central improvement in V2.0 is the introduction of an explicit answer quality evaluation mechanism.

Instead of directly presenting every generated answer, the application evaluates the response against the original question and available evidence.

The evaluator is separately configurable from the generator.

### Evaluation Dimensions

| Evaluation Dimension | Weight | Minimum Score |
|---|---:|---:|
| Accuracy | 30% | 8/10 |
| Groundedness | 30% | 8/10 |
| Relevance | 20% | 8/10 |
| Completeness | 10% | 8/10 |
| Clarity | 10% | 7/10 |

### Weighted Quality Score

```text
Quality Score =
    (0.30 × Accuracy)
  + (0.30 × Groundedness)
  + (0.20 × Relevance)
  + (0.10 × Completeness)
  + (0.10 × Clarity)
```

### Answer Acceptance Criteria

A generated answer must satisfy the following conditions:

- Weighted quality score strictly greater than 8.0/10.
- All individual minimum evaluation scores satisfied.
- No critical errors identified.
- All substantive question requirements addressed.
- No unresolved missing requirements.
- No additional evidence required.
- Valid citation mappings where applicable.
- Valid structured evaluator output.

The evaluator produces structured responses validated through Pydantic.

This allows the workflow to make programmatic decisions based on evaluation results rather than relying solely on unstructured model feedback.

The evaluator is an internal quality-control mechanism and does not guarantee factual correctness.

---

## Intelligent Retry Mechanism

When an answer fails the quality gate, the system determines an appropriate retry strategy.

| Failure Condition | Retry Strategy |
|---|---|
| Insufficient supporting evidence | Retrieve from the next eligible source |
| Incomplete answer | Regenerate or retrieve additional evidence |
| Poor relevance or clarity | Regenerate using evaluation feedback |
| Invalid evaluation output | Retry the evaluator when applicable |
| Generation failure | Retry answer generation when applicable |
| Retry budget exhausted | Reject the generated answer and return a predefined fallback |

The system supports a maximum of three retries after the initial attempt.

```mermaid
flowchart TD
    A[Generated Answer] --> B[Gemini Evaluator]
    B --> C{Quality Gate}

    C -->|Passed| D[Approved Answer]
    C -->|Failed| E{Retries Remaining?}

    E -->|Yes| F{Failure Type}
    E -->|No| G[Predefined Safe Fallback]

    F -->|Evidence Gap| H[Additional Retrieval]
    F -->|Answer Quality| I[Regenerate Answer]
    F -->|Evaluator Failure| B

    H --> I
    I --> B

    classDef process fill:#e3f1fa,stroke:#cbdde8,color:#005a9c
    classDef decision fill:#fcf3ec,stroke:#f0e2d7,color:#914d26
    classDef success fill:#edf7ee,stroke:#d8ead9,color:#306b38
    classDef failure fill:#fceeee,stroke:#f4dada,color:#932f2f

    class A,B,H,I process
    class C,E,F decision
    class D success
    class G failure
```

Unapproved generated answers are not presented as accepted answers.

---

## Cost Optimization

The application introduces multiple mechanisms to reduce unnecessary external API consumption and improve retrieval efficiency.

### Free-Source Prioritization

The workflow prioritizes eligible local knowledge bases and free external sources before considering paid Google Search.

### Conditional Paid Search Authorization

Paid search is treated as a controlled fallback rather than an unconditional retrieval step.

Authorization considers factors such as:

- Query category.
- Information freshness requirements.
- Existing evidence availability.
- Unresolved information requirements.
- Previously attempted retrieval sources.
- Paid search eligibility.
- Available search budget.

Stable questions are restricted from paid search by default.

Model generation or evaluation failures alone do not justify paid search escalation.

### Search Budget Management

SQLite is used for local paid-search request accounting.

The daily paid search limit is configurable through environment variables or Streamlit Secrets.

| Configuration | Purpose |
|---|---|
| SERPAPI_DAILY_LIMIT | Maximum daily paid search requests |
| SERPAPI_CACHE_TTL | Paid search cache expiration |
| SERPAPI_ALLOW_STABLE | Paid search eligibility for stable questions |

Paid search is disabled in the public example configuration.

### Search Caching

Caching reduces repeated external retrieval operations for equivalent queries.

The application supports:

- Normalized search queries.
- Configurable paid search cache expiration.
- Freshness-aware caching for current-information queries.
- Cached external retrieval results.
- Cached Gemini clients.
- Cached vector database resources.
- Cached compiled LangGraph workflow.

The default paid search cache duration is seven days, with additional freshness handling for time-sensitive questions.

### Paid Search Workflow

```mermaid
flowchart TD
    A[Additional Evidence Required] --> B{Paid Search Authorized?}

    B -->|No| C[Continue Eligible Free Retrieval]
    B -->|Yes| D{Cached Result Available?}

    D -->|Yes| E[Reuse Cached Evidence]
    D -->|No| F{Daily Budget Available?}

    F -->|Yes| G[SerpAPI Google Search]
    F -->|No| H[Skip Paid Search]

    G --> I[Update Budget and Cache]
    I --> J[Evidence Collection]
    E --> J
    C --> J

    classDef process fill:#e3f1fa,stroke:#cbdde8,color:#005a9c
    classDef decision fill:#fcf3ec,stroke:#f0e2d7,color:#914d26
    classDef success fill:#edf7ee,stroke:#d8ead9,color:#306b38

    class A,C,E,G,I,J process
    class B,D,F decision
    class H success
```

---

## Observability and Monitoring

LangSmith integration provides visibility into the execution of the AI workflow.

Monitoring capabilities include:

| Monitoring Area | Information |
|---|---|
| Query classification | Predicted query category |
| Retrieval | Selected knowledge sources |
| Workflow execution | LangGraph execution paths |
| Generation | Gemini generation operations |
| Evaluation | Quality scores and evaluation outcomes |
| Retry mechanism | Retry decisions and execution attempts |
| Token usage | Input, output and cached token counts |
| External search | Search attempts and authorization decisions |
| Performance | Response latency and execution metadata |

Observability helps identify inefficient retrieval paths, repeated failures, excessive token consumption, and opportunities for workflow optimization.

LangSmith tracing is configurable, with raw trace inputs and outputs hidden by default in the example configuration.

---

## Evaluation and Performance Benchmark

The backend was evaluated using a 15-question benchmark covering entomology, bee biology, and scientific knowledge.

The evaluation compared an earlier backend implementation against the optimized backend.

### Benchmark Results

| Evaluation Metric | Earlier Backend | Optimized Backend | Improvement |
|---|---:|---:|---:|
| Questions evaluated | 15 | 15 | — |
| Accepted answers | 15 | 15 | Maintained |
| Internal acceptance rate | 100% | 100% | Maintained |
| Mean internal quality score | 9.9667 | 9.9933 | +0.0266 |
| Average response latency | 12.24s | 6.29s | **48.6% reduction** |
| Preferred source utilization | 73.33% | 93.33% | **+20 percentage points** |
| Preferred source answers | 11/15 | 14/15 | +3 answers |
| Total retries | 15 | 11 | **26.7% reduction** |
| Average retries per question | 1.00 | 0.73 | 26.7% reduction |
| Answers finalized using Google Search | 3 | 0 | 3 fewer |

### Retrieval Source Distribution

| Final Retrieval Source | Earlier Backend | Optimized Backend |
|---|---:|---:|
| Scientific KB — DB2 | 9 | 9 |
| Wikipedia | 2 | 5 |
| Free Web Search | 0 | 1 |
| Scholarly Search | 1 | 0 |
| Google Search | 3 | 0 |
| Total | 15 | 15 |

### Response Latency

```text
Earlier Backend     12.24s  ████████████████████
Optimized Backend    6.29s  ██████████
```

### Preferred Source Utilization

```text
Earlier Backend     73.33%  ███████████████
Optimized Backend   93.33%  ███████████████████
```

### Total Retries

```text
Earlier Backend     15  ███████████████
Optimized Backend   11  ███████████
```

### Optimized Benchmark Configuration

| Configuration | Value |
|---|---|
| Generator model | Gemini 3.5 Flash-Lite |
| Evaluator model | Gemini 3.1 Flash-Lite |
| Evaluation threshold | Greater than 8.0 |
| Maximum retries | 3 |
| Questions evaluated | 15 |
| Paid search daily limit | 0 |

### Token Usage

| Token Metric | Optimized Backend |
|---|---:|
| Gemini API attempts | 60 |
| API usage reports received | 60 |
| Input tokens | 85,082 |
| Output tokens | 5,643 |
| Total tokens | 90,725 |
| Cached input tokens | 1,836 |
| Average total tokens per question | 6,048.33 |

### Key Findings

- Reduced average response latency by approximately 48.6%.
- Increased preferred source utilization from 73.33% to 93.33%.
- Reduced total retries by approximately 26.7%.
- Maintained 100% internal answer acceptance.
- Maintained a high internal evaluator score.
- Completed the optimized benchmark without paid search requests.

### Benchmark Limitations

- The benchmark contains only 15 domain-specific questions.
- Quality scores are generated by the internal LLM evaluator.
- Scientific accuracy has not been independently verified across the entire benchmark.
- Paid search was disabled during the optimized evaluation.
- Zero paid requests do not independently demonstrate the effectiveness of the paid search authorization mechanism.
- Performance depends on model availability, network conditions, retrieval behavior, and API response times.
- The benchmark compares earlier and optimized backend experiments, not a controlled comparison of the original V1.0 GitHub release against V2.0.
- The results should not be interpreted as a guarantee of production-wide performance.

---

## Security and Reliability

The application incorporates several security and operational reliability mechanisms.

| Mechanism | Purpose |
|---|---|
| Environment-based credentials | Prevent hardcoded API keys |
| Streamlit Secrets | Secure deployment configuration |
| Pydantic validation | Validate structured model outputs |
| Prompt-injection mitigation instructions | Reduce susceptibility to malicious retrieved instructions |
| Citation validation | Validate evidence-reference mappings |
| Quality thresholds | Reject responses that fail defined requirements |
| Bounded retries | Prevent unlimited execution loops |
| HTTP timeouts | Limit prolonged external requests |
| Sanitized provider errors | Reduce exposure of internal error details |
| Search budget controls | Limit paid search consumption |
| Configurable tracing | Control observability behavior |
| Safe fallback responses | Avoid presenting rejected answers as approved |
| Git ignore configuration | Prevent accidental credential commits |

These mechanisms reduce operational risks but do not constitute a comprehensive enterprise security framework.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.11 |
| Frontend | Streamlit |
| Generative AI | Google Gemini |
| AI Architecture | Adaptive Retrieval-Augmented Generation |
| Workflow Orchestration | LangGraph |
| LLM Integration | Google GenAI SDK |
| Answer Evaluation | LLM-as-a-Judge |
| Vector Database | ChromaDB |
| Semantic Retrieval | LangChain Chroma |
| Embeddings | Hugging Face BAAI BGE |
| Embedding Framework | Sentence Transformers |
| Scientific Retrieval | CrossRef, Semantic Scholar |
| Web Retrieval | Wikipedia, DDGS, SerpAPI |
| Structured Validation | Pydantic |
| HTTP Integration | Requests |
| Runtime Database | SQLite |
| Caching | Streamlit caching and SQLite-backed search caching |
| Observability | LangSmith |
| Version Control | Git, GitHub |
| Large File Management | Git LFS |
| Development Environment | GitHub Codespaces |
| Application Deployment | Streamlit Community Cloud |

---

## Repository Structure

```text
AI-Research-Assistant-using-LangGraph/
│
├── .devcontainer/
│   └── devcontainer.json
│
├── .streamlit/
│   └── config.toml
│
├── assets/
│   ├── Application Screenshot.png
│   ├── Demo_1.gif
│   ├── Demo.mp4
│   ├── architecture.png
│   ├── architecture.mmd
│   └── langgraph_workflow.png
│
├── large_embeddings_baai_bge/
│   └── Persistent scientific vector database
│
├── small_db_using_HF_baai_bge/
│   └── Persistent laboratory vector database
│
├── .gitattributes
├── .gitignore
├── backend.py
├── frontend.py
├── requirements.txt
├── runtime.txt
├── secrets.example.toml
└── README.md
```

### Core Application Components

| File | Responsibility |
|---|---|
| backend.py | LangGraph workflow, retrieval, generation, evaluation, retries, caching and monitoring |
| frontend.py | Streamlit interface, user interaction and response visualization |
| requirements.txt | Python application dependencies |
| secrets.example.toml | Public configuration template |
| config.toml | Streamlit application configuration |
| runtime.txt | Python runtime specification |
| devcontainer.json | GitHub Codespaces development environment |
| .gitattributes | Git LFS tracking configuration |
| .gitignore | Credentials and runtime artifact exclusions |

---

## Installation and Local Setup

### Prerequisites

- Python 3.11.
- Git.
- Git LFS.
- Google Gemini API key.
- Internet connectivity for external retrieval and model inference.

### Step 1 — Clone the Repository

```bash
git clone https://github.com/akshaykumarkona/AI-Research-Assistant-using-LangGraph.git

cd AI-Research-Assistant-using-LangGraph
```

### Step 2 — Download Large Repository Files

```bash
git lfs install

git lfs pull
```

Ensure that both persistent ChromaDB knowledge bases contain their actual database and vector index files rather than Git LFS pointers.

### Step 3 — Create a Virtual Environment

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### Step 4 — Install Dependencies

```bash
python -m pip install --upgrade pip

python -m pip install -r requirements.txt

python -m pip check
```

### Step 5 — Configure API Credentials

Copy the public configuration template to `.streamlit/secrets.toml`.

Windows:

```powershell
Copy-Item secrets.example.toml .streamlit/secrets.toml
```

Linux/macOS:

```bash
cp secrets.example.toml .streamlit/secrets.toml
```

Configure the required credentials.

```toml
GOOGLE_API_KEY = "your-google-api-key"

GEMINI_GENERATOR_MODEL = "gemini-3.5-flash-lite"
GEMINI_EVALUATOR_MODEL = "gemini-3.1-flash-lite"

DB1_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
DB2_EMBED_MODEL = "BAAI/bge-small-en-v1.5"

SERPAPI_API_KEY = ""
SERPAPI_DAILY_LIMIT = "0"
SERPAPI_CACHE_TTL = "604800"
SERPAPI_ALLOW_STABLE = "false"

SEMANTIC_SCHOLAR_API_KEY = ""

LANGSMITH_TRACING = "false"
LANGSMITH_API_KEY = ""
LANGSMITH_PROJECT = "BeeMachine-AI"

LANGSMITH_HIDE_INPUTS = "true"
LANGSMITH_HIDE_OUTPUTS = "true"
```

Model availability depends on the configured Google API account. Embedding model settings must match the existing vector indexes.

### API Credential Requirements

| API | Requirement |
|---|---|
| Google Gemini | Required |
| SerpAPI | Optional |
| Semantic Scholar | Optional |
| LangSmith | Optional; required for authenticated tracing |

Never commit actual API credentials to GitHub.

### Step 6 — Run the Application

```bash
streamlit run frontend.py
```

Open the application at:

http://localhost:8501

---

## Deployment

BeeMachine AI is designed for deployment on Streamlit Community Cloud.

### Deployment Configuration

| Configuration | Value |
|---|---|
| Repository | akshaykumarkona/AI-Research-Assistant-using-LangGraph |
| Branch | main |
| Application entry point | frontend.py |
| Python version | 3.11 |
| Credentials | Streamlit Cloud Secrets |
| Vector database | Persistent ChromaDB directories |
| Legacy implementation | v1-legacy |

### Deployment Steps

1. Connect the GitHub repository to Streamlit Community Cloud.
2. Select the main branch.
3. Set frontend.py as the application entry point.
4. Select Python 3.11.
5. Configure the required API credentials through Streamlit Secrets.
6. Deploy the application.
7. Verify vector database loading, answer generation, evaluation and retrieval behavior.

**[Streamlit Community Cloud](https://share.streamlit.io/)**

---

## Example Use Cases

### Laboratory Research

- What research projects are conducted by the laboratory?
- Who are the researchers associated with the laboratory?
- What publications are associated with its research activities?

### Entomology and Bee Biology

- How do honey bees communicate through the waggle dance?
- How does Varroa destructor affect honey bee colonies?
- What factors contribute to colony collapse disorder?
- What is the difference between solitary and social bees?

### Scientific Research

- Explain the relationship between pesticide exposure and pollinator health.
- What scientific literature discusses honey bee navigation?
- How does climate change influence pollinator populations?

### General Knowledge

- Explain the difference between supervised and unsupervised learning.
- What is Retrieval-Augmented Generation?
- How does semantic similarity search work?

### Current Information

- What are the recent developments in pollinator conservation?
- What recent research has been published about honey bee health?

---

## Limitations

The current implementation has several limitations that provide opportunities for further engineering improvements.

- Internal LLM evaluation is not equivalent to independent ground-truth validation.
- Retrieval quality depends on knowledge base coverage and embedding compatibility.
- The system does not currently implement a dedicated cross-encoder evidence reranker.
- Evidence selection is not fully optimized around token budgets.
- External APIs may introduce rate limits, availability issues and variable latency.
- SQLite-backed budget accounting is local to the deployment instance and may not persist across cloud restarts.
- The benchmark dataset is relatively small.
- The current frontend and backend are modular Python components rather than independently deployed microservices.
- The application does not currently implement comprehensive automated testing, distributed infrastructure or enterprise authentication.
- Source availability and retrieval quality may affect the completeness of generated answers.

---

## Future Enhancements

### Advanced Retrieval Engineering

- Cross-encoder evidence reranking.
- BM25 sparse retrieval.
- Dense and sparse retrieval fusion using Reciprocal Rank Fusion.
- Token-aware context compression.
- Dynamic top-k retrieval.
- Semantic response caching.

### AI Evaluation and Experimentation

- RAGAS and DeepEval integration.
- Independently verified reference answers.
- Expanded scientific evaluation datasets.
- Faithfulness and answer correctness measurement.
- Context precision and context recall.
- Retrieval recall and ranking metrics.
- Cost-per-query benchmarking.
- Adversarial and prompt-injection testing.

### Production Engineering

- FastAPI-based REST API.
- Independent frontend and backend services.
- Docker containerization.
- GitHub Actions CI/CD.
- Pytest unit and integration testing.
- Automated regression testing.
- API rate-limit handling and exponential backoff.
- Health and readiness endpoints.

### Cloud and Infrastructure

- Azure or AWS container deployment.
- Redis-based distributed caching.
- Persistent external search budget management.
- Centralized secrets management.
- Authentication and authorization.
- Distributed observability.

### Research Capabilities

- Conversation-aware retrieval.
- Automated knowledge base ingestion.
- Scientific publication update pipelines.
- Multimodal bee species identification.
- Image-based research assistance.
- Expanded scientific domain coverage.

These enhancements represent the future development roadmap and are not claimed as implemented features of V2.0.

---

## Engineering Outcomes

This project demonstrates the practical application of:

- Generative AI application development.
- Adaptive Retrieval-Augmented Generation.
- Stateful agentic workflow orchestration.
- Semantic search and vector database integration.
- Scientific information retrieval.
- Prompt engineering.
- Structured LLM output validation.
- LLM-based answer evaluation.
- Evidence-grounded response generation.
- Cost-aware AI system design.
- Token usage and performance monitoring.
- API integration.
- Modular software architecture.
- AI application deployment.
- Experimental evaluation and iterative optimization.

---

## Author

**Akshay Kumar Kona**

AI Engineer | Data Scientist | Research Assistant

Master of Science in Data Science & Analytics
Kansas State University

[GitHub Profile](https://github.com/akshaykumarkona)

---

## Acknowledgments

This project combines open-source AI frameworks, scientific information resources, semantic retrieval technologies, and external language model services.

Acknowledgments to:

- LangGraph and LangChain.
- Google Gemini.
- Hugging Face.
- ChromaDB.
- Streamlit.
- LangSmith.
- Wikipedia.
- CrossRef.
- Semantic Scholar.
- DDGS.
- SerpAPI.

---

**BeeMachine AI — Bringing adaptive, evidence-driven Generative AI to scientific research.**