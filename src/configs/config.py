"""
src/configs/config.py
─────────────
Central configuration using Pydantic BaseSettings.
All values are loaded from environment variables / .env file.
This is the ONLY place configuration is read — no os.getenv() elsewhere.
"""

from functools import lru_cache
from typing import Any, Literal
from urllib.parse import quote_plus

from pydantic import Field, computed_field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Storage settings renamed when the generic S3 backend replaced "minio".
# The old names keep working for one release and log a warning at startup.
DEPRECATED_STORAGE_NAMES: dict[str, str] = {
    "minio_endpoint": "s3_endpoint",
    "minio_access_key": "s3_access_key",
    "minio_secret_key": "s3_secret_key",
    "minio_bucket": "s3_bucket",
    "minio_secure": "s3_secure",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── App ─────────────────────────────────────────────────────
    app_name: str = "DocuSage"
    app_env: Literal["development", "staging", "production"] = "development"
    app_debug: bool = False
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    api_v1_prefix: str = "/api/v1"
    allowed_origins: list[str] = ["http://localhost:3000"]

    # ── Security ────────────────────────────────────────────────
    secret_key: str = Field(min_length=32)
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    refresh_token_expire_days: int = 7

    # ── Database ────────────────────────────────────────────────
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "docusage"
    postgres_user: str = "docusage_user"
    postgres_password: str

    @computed_field  # type: ignore[misc]
    @property
    def database_url(self) -> str:
        """Async DSN constructed from parts — prevents misconfiguration."""
        user = quote_plus(self.postgres_user)
        password = quote_plus(self.postgres_password)
        return (
            f"postgresql+asyncpg://{user}:{password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @computed_field  # type: ignore[misc]
    @property
    def database_url_sync(self) -> str:
        """Sync DSN for Alembic migrations."""
        user = quote_plus(self.postgres_user)
        password = quote_plus(self.postgres_password)
        return (
            f"postgresql+psycopg2://{user}:{password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    # ── Redis ───────────────────────────────────────────────────
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"
    # Documents in flight for longer than this are marked FAILED by the
    # stale-document sweep. Must exceed the longest legitimate wait
    # (queue time plus task_time_limit and retries).
    ingestion_stale_after_minutes: int = Field(default=60, ge=5)

    # ── Vector DB ────────────────────────────────────────────────
    vector_store: Literal["qdrant", "pinecone", "weaviate"] = "qdrant"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection_prefix: str = "docusage"

    # ── Storage ──────────────────────────────────────────────────
    # s3_compatible: any server that speaks the S3 API (SeaweedFS in the
    # compose files, MinIO, Garage, Cloudflare R2), reached at S3_ENDPOINT.
    # s3: Amazon S3 itself, with the AWS_* credentials.
    # "minio" is the old name for s3_compatible and still works.
    storage_backend: Literal["s3_compatible", "s3", "minio"] = "s3_compatible"
    s3_endpoint: str = "localhost:9000"  # host:port, no scheme
    s3_access_key: str = "minioadmin"
    s3_secret_key: str = "minioadmin"
    s3_secure: bool = False  # True for https
    s3_bucket: str = "docusage-docs"  # used by both backends
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    aws_region: str = "us-east-1"
    # Deprecated MINIO_* names, read only when the S3_* name is unset.
    # See DEPRECATED_STORAGE_NAMES.
    minio_endpoint: str | None = None
    minio_access_key: str | None = None
    minio_secret_key: str | None = None
    minio_bucket: str | None = None
    minio_secure: bool | None = None

    # ── LLM ──────────────────────────────────────────────────────
    # Default is qwen2.5:7b-instruct (~4.7 GB Q4_K_M) — runs on CPU on a
    # laptop. The previous default (llama3.3:70b, ~40 GB) is unrealistic
    # for local dev and was the silent reason every chat call failed.
    llm_provider: Literal["ollama", "vllm", "openai", "anthropic"] = "ollama"
    llm_model: str = "qwen2.5:7b-instruct"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 2048
    llm_timeout_seconds: int = 300
    ollama_base_url: str = "http://localhost:11434"
    vllm_base_url: str = "http://localhost:8001/v1"
    vllm_api_key: str = "token-vllm"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o"
    # Any OpenAI-compatible endpoint, e.g. https://api.groq.com/openai/v1.
    # Empty means api.openai.com.
    openai_base_url: str = ""
    # Retries for transient upstream errors and 429s (the SDK honours
    # Retry-After between attempts).
    llm_max_retries: int = Field(default=2, ge=0, le=10)
    # reasoning_effort for reasoning models on the openai provider (gpt-oss
    # on Groq, OpenAI o-series). Their reasoning tokens count toward rate
    # limits, so "low" stretches a free tier. Empty: not sent.
    llm_reasoning_effort: Literal["", "low", "medium", "high"] = ""
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-3-5-sonnet-20241022"

    # ── Embeddings ───────────────────────────────────────────────
    # Default is BGE-small-en-v1.5 (~133 MB, 384-dim) — fits comfortably
    # on CPU and gives strong English retrieval. BGE-M3 (1024-dim) is
    # available as an opt-in for multilingual / higher-quality use cases
    # but requires reindexing existing collections after the switch.
    embedding_provider: Literal["bge", "ollama", "openai", "cohere"] = "bge"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_device: Literal["cpu", "cuda", "mps"] = "cpu"
    # Texts per forward pass. Memory grows with it: for 512-token texts,
    # about 480 MB extra at 32 and 200 MB at 8 (8 is about 10% slower on
    # CPU). The demo compose uses 8 to fit a 2 GB server.
    embedding_batch_size: int = Field(default=32, ge=1)
    embedding_dimension: int = 384
    ollama_embed_model: str = "nomic-embed-text"
    openai_embed_model: str = "text-embedding-3-large"

    # ── RAG ──────────────────────────────────────────────────────
    # Recall-first defaults: pull a wide candidate pool with no score
    # threshold, then let the cross-encoder reranker order them. The
    # answer gate (abstention_*_threshold below) replaces the previous
    # hard threshold filter. Up to 30 chunks reach the prompt (within
    # rag_context_tokens): a question that compares documents needs rows the
    # reranker scores low, such as a petition's job title against an offer
    # letter's (they came back at ranks 6 and 8 of 21).
    rag_top_k: int = 30
    rag_score_threshold: float = 0.0
    chunk_size: int = 800
    chunk_overlap: int = 150

    # ── Retrieval pipeline ───────────────────────────────────────
    # Query rewriting strategy in the legacy pipeline: none | hyd | multi.
    # Default flipped from "hyd" to "none": HyDE adds a 2–3s LLM round-trip
    # per query and on a local 7B model the recall lift rarely outweighs
    # the latency. The Phase 3 rewrite replaces this with a focused
    # standalone-question rewriter (only fires when chat history exists),
    # gated by `enable_hyde` for the opt-in HyDE path.
    rewriter_strategy: str = "none"
    enable_hyde: bool = False
    # Reranker backend: none | cross_encoder | llm
    reranker: str = "cross_encoder"
    # Default is ms-marco-MiniLM-L-6-v2 (~22 MB) — fast on CPU (~1-2s for 20
    # candidates). Upgrade to BAAI/bge-reranker-v2-m3 (~568 MB) for better
    # multilingual quality if you have a GPU; on CPU it scores 22 s/batch
    # and makes every query feel frozen.
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # (query, passage) pairs scored per forward pass. For 512-token pairs,
    # about 400 MB extra at 32 and 160 MB at 8, at the same speed on CPU.
    # The demo compose uses 8.
    reranker_batch_size: int = Field(default=32, ge=1)
    # Candidates fetched per retrieval branch before fusion+reranking. With
    # 40, a workspace of up to 39 chunks is retrieved whole and counts as
    # small (rag_service), so every chunk of a few short documents reaches
    # the prompt. The reranker costs grow with it (O(n) on CPU).
    retrieval_candidate_k: int = 40
    # The answer gate. A question is declined without an LLM call only when
    # BOTH its top reranker score and its top dense cosine are below these;
    # everything else goes to the LLM, which can still say the documents
    # don't cover it. The cross-encoder ranks well but misses answers worded
    # unlike the question ("the candidate" against a resume), so it never
    # declines alone. Tuned on tests/eval/decline (see its README), where
    # the cosine cut-off came out at 0.5065; it is 0.48 because an entity
    # question on a real one-page resume scored 0.4979. Each decision is
    # logged as `rag_gate` with both scores, for retuning.
    abstention_reranker_threshold: float = 0.5
    abstention_cosine_threshold: float = 0.48
    # Enable hybrid (dense + sparse) retrieval. The Phase 3 rewrite uses a
    # Qdrant full-text payload index; the legacy pipeline reuses this flag
    # for its (weaker) BM25-over-vector-results fallback.
    enable_hybrid_search: bool = True
    # Legacy alias kept until the Phase 3 retrieval rewrite removes the
    # old `RetrievalPipeline` that reads it.
    enable_bm25: bool = True
    # Near-duplicate Jaccard threshold used by the legacy dedup stage.
    dedup_threshold: float = 0.85

    # ── Agentic pipeline ─────────────────────────────────────────
    # Question Analyzer (intent router): off_topic | doc_summary |
    # rag_query. Kill switch for debugging — when false, every query
    # goes straight to the RAG path (pre-router behavior).
    enable_question_router: bool = True
    # Whole-document summaries (map-reduce, several LLM calls each). When
    # off, summary requests get a normal cited answer with a warning. The
    # demo turns them off: one summary can exceed a free tier's per-minute
    # token limit on its own.
    doc_summary_enabled: bool = True
    # Heuristics (regex greeting / summary detection) always run first and
    # are instant. The "is this about the documents?" decision is then made
    # by the RETRIEVAL SCORE, not an LLM: non-heuristic queries go to RAG,
    # and if retrieval finds nothing relevant (abstention) the orchestrator
    # declines. The reranker confidence measures doc-relevance directly and
    # is far more reliable than a small LLM classifier (which both answered
    # off-topic questions and wrongly refused real ones). Leave this False;
    # the LLM router (router_model) is an opt-in fallback only.
    router_use_llm: bool = False
    # Small, fast instruct model used ONLY for intent classification.
    # qwen2.5:1.5b-instruct is ~1 GB, same family as the answer model,
    # and reliable at JSON-mode classification. Override with ROUTER_MODEL.
    router_model: str = "qwen2.5:1.5b-instruct"
    # Fail open to rag_query if the router doesn't answer within this
    # budget. Generous so a cold router-model load doesn't fail open on
    # the first message; a warm 1.5B classify is only a few seconds.
    router_timeout_seconds: float = 30.0
    router_max_tokens: int = 150
    # Prompt token budgets. 5000 context tokens hold 30 short chunks; a
    # prompt is then about 6K tokens. On a local 7B model CPU prefill is the
    # bottleneck, so set 2500 there (about 10-25 s faster than 4000).
    rag_context_tokens: int = 5000
    rag_history_tokens: int = 1000
    # DocSummaryService (map-reduce over a document's chunks).
    # Material up to this many tokens is summarized in ONE streamed pass;
    # larger docs are split into parts and map-reduced (also streamed). The
    # binding constraint per call is prefill / time-to-first-token, which
    # must fit summary_timeout_seconds; the streamed decode after that is
    # not time-bounded. So parts are kept small enough that even a slow CPU
    # produces the first token well inside the timeout (~2400 tok ≈ a few
    # minutes of prefill at ~15 tok/s, with margin for load). Also stays
    # under the model context window (Ollama default num_ctx=4096).
    summary_context_token_budget: int = 2400
    # Per-part input (prefill) budget during the map phase.
    summary_map_token_budget: int = 2400
    # Max in-flight map calls (asyncio.gather is bounded by this).
    # Default 1 = sequential, which is correct for CPU inference: parallel
    # LLM calls don't reduce wall-clock on a single CPU (the cores are
    # shared, so N concurrent calls each run ~Nx slower and tend to hit the
    # per-call timeout together). Raise this ONLY on a GPU / multi-slot
    # backend with spare compute, and set OLLAMA_NUM_PARALLEL >= this value.
    summary_map_concurrency: int = 1
    # Model used for summarization (bulk map-reduce over whole documents).
    # Empty → fall back to the lightweight router_model: summaries are
    # high-volume, low-precision work, and on a CPU/RAM-constrained box a
    # smaller model is far faster and uses much less memory than the answer
    # model. Set to llm_model (or any model) for higher-quality summaries
    # when you have the compute.
    summary_model: str = ""
    summary_section_max_tokens: int = 350
    summary_final_max_tokens: int = 700
    summary_max_total_chunks: int = 500
    # Summaries feed whole-document context to the model, so a single call
    # can run much longer than a chat turn — give it its own (larger)
    # timeout instead of the chat llm_timeout_seconds.
    summary_timeout_seconds: int = 600

    # ── OAuth ────────────────────────────────────────────────────
    google_client_id: str = ""

    # ── Rate Limiting ────────────────────────────────────────────
    # Limits use the `limits` notation ("5/hour", "10/minute"). Auth limits
    # are per client IP; the others are per signed-in user.
    rate_limit_enabled: bool = True
    # "memory://" is per process. Use a redis:// URI when more than one
    # process serves the API, so all of them share one count.
    rate_limit_storage_uri: str = "memory://"
    rate_limit_per_minute: int = 60
    rate_limit_chat_per_minute: int = 20
    rate_limit_register: str = "5/hour"
    rate_limit_auth: str = "10/minute"
    rate_limit_chat_create: str = "30/hour"
    rate_limit_upload: str = "20/hour"
    rate_limit_page_image: str = "120/minute"
    rate_limit_member_add: str = "20/hour"

    # ── Quotas (0 = unlimited; admins are exempt) ────────────────
    quota_max_documents: int = Field(default=0, ge=0)
    quota_max_upload_mb: int = Field(default=0, ge=0)
    quota_questions_per_day: int = Field(default=0, ge=0)
    # Questions per UTC day across all users together, to stay inside a
    # hosted LLM's daily token limit. 0 = off. Admins are exempt but count.
    demo_global_questions_per_day: int = Field(default=0, ge=0)

    # /health/deep lists infrastructure details. By default only clients on
    # the same host (127.0.0.1) may call it, for example
    # `docker compose exec api curl localhost:8000/health/deep`.
    health_deep_public: bool = False

    # ── Public demo ──────────────────────────────────────────────
    # DEMO_MODE gives every new account the sample documents, deletes all
    # uploads every night at DEMO_WIPE_HOUR_UTC, and makes GET /api/v1/demo
    # report the limits so the sign-up page can show them.
    demo_mode: bool = False
    demo_samples_dir: str = "demo/samples"
    demo_wipe_hour_utc: int = Field(default=3, ge=0, le=23)

    # ── Observability ────────────────────────────────────────────
    sentry_dsn: str = ""
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # ── Startup readiness ────────────────────────────────────────
    # When true (default), the API refuses to start unless every
    # required dependency (Postgres, Qdrant, Redis, MinIO, Ollama with
    # the configured model pulled) is reachable. Set to false in tests
    # or when intentionally booting in a degraded mode.
    strict_startup: bool = True
    # Per-probe timeout. 15s is generous — picked because Windows
    # Docker Desktop's WSL2 network bridge can take 5–10s for the very
    # first connection to a containerized dep (cold DNS + TCP setup).
    # Once warm, real probes complete in <100ms; this only affects
    # cold-boot. The embedder probe gets its own larger budget (max(t, 30s))
    # because the first call may load a multi-hundred-MB model.
    startup_probe_timeout_seconds: float = 15.0

    # ── Email ────────────────────────────────────────────────────
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    emails_from: str = "noreply@example.com"

    @model_validator(mode="before")
    @classmethod
    def _read_deprecated_storage_names(cls, data: Any) -> Any:
        """Fill each S3_* setting from its old MINIO_* name when only that is set."""
        if isinstance(data, dict):
            for old, new in DEPRECATED_STORAGE_NAMES.items():
                if data.get(old) is not None and data.get(new) is None:
                    data[new] = data[old]
        return data

    def deprecated_storage_settings(self) -> list[str]:
        """Old storage setting names this configuration still uses."""
        used = [
            f"{old.upper()} (use {new.upper()})"
            for old, new in DEPRECATED_STORAGE_NAMES.items()
            if old in self.model_fields_set
        ]
        if self.storage_backend == "minio":
            used.append("STORAGE_BACKEND=minio (use s3_compatible)")
        return used

    @model_validator(mode="after")
    def validate_production_settings(self) -> "Settings":
        """Enforce stricter rules in production to catch misconfigurations early."""
        if self.app_env == "production":
            if (
                self.secret_key
                == "your-super-secret-key-change-in-production-min-32-chars"
            ):
                raise ValueError("SECRET_KEY must be changed in production!")
            if self.app_debug:
                raise ValueError("APP_DEBUG must be False in production!")
        return self


@lru_cache
def get_settings() -> Settings:
    """
    Cached settings singleton.
    Use this everywhere: `from src.configs.config import get_settings; settings = get_settings()`
    The lru_cache ensures .env is read exactly once at startup.
    """
    return Settings()
