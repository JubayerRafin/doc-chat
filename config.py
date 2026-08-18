"""Central configuration for Doc-Chat (RAG over your documents).

Every tunable lives here. Later modules import from this file only.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
SAMPLE_DIR = BASE_DIR / "data" / "sample_docs"
INDEX_DIR = BASE_DIR / "data" / "index"

for _d in (UPLOAD_DIR, SAMPLE_DIR, INDEX_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Upload constraints
# ---------------------------------------------------------------------------
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}
MAX_FILE_SIZE_MB = 20

# ---------------------------------------------------------------------------
# Chunking (Milestone 2)
# ---------------------------------------------------------------------------
CHUNK_SIZE = 800          # target characters per chunk
CHUNK_OVERLAP = 150       # characters shared between adjacent chunks

# ---------------------------------------------------------------------------
# Embeddings (Milestone 3) — local model, no API key needed
# ---------------------------------------------------------------------------
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # small, fast, 384-dim
EMBED_DIM = 384

# ---------------------------------------------------------------------------
# Retrieval (Milestone 4)
# ---------------------------------------------------------------------------
TOP_K = 4                 # chunks fed to the LLM per question

# ---------------------------------------------------------------------------
# Generation (Milestone 4) — Anthropic API
# ---------------------------------------------------------------------------
LLM_MODEL = "claude-haiku-4-5-20251001"   # cheap; upgrade to sonnet if desired
MAX_TOKENS = 1000
