"""
SentinelAgent – Secure Memory Module
Encrypted FAISS vector store with TTL-based eviction.
Uses AES-256-GCM encryption for all stored data.
"""

import os
import time
import json
import logging
import hashlib
import struct
import threading
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

import numpy as np

logger = logging.getLogger("SentinelAgent.SecureMemory")

# Try importing real deps; fall back to stubs for demo
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    logger.warning("faiss not installed – using numpy cosine-sim fallback")

try:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    from cryptography.hazmat.primitives import hashes
    import base64
    CRYPTO_AVAILABLE = True
except ImportError:
    CRYPTO_AVAILABLE = False
    logger.warning("cryptography not installed – memory stored in plaintext (INSECURE)")

try:
    from sentence_transformers import SentenceTransformer
    _embedder = SentenceTransformer("all-MiniLM-L6-v2")
    EMBEDDER_AVAILABLE = True
except ImportError:
    EMBEDDER_AVAILABLE = False
    logger.warning("sentence-transformers not installed – using hash-based pseudo-embedding")

from config import FAISS_DIM, MEMORY_TTL_SECONDS, MAX_MEMORY_ENTRIES, ENCRYPTION_KEY_ENV


@dataclass
class MemoryEntry:
    id: str
    content_hash: str          # SHA-256 of original content
    encrypted_content: bytes   # AES-GCM encrypted
    embedding: List[float]
    metadata: Dict[str, Any]
    created_at: float
    ttl: float                 # seconds; 0 = no expiry
    access_count: int = 0
    last_accessed: float = field(default_factory=time.time)
    tags: List[str] = field(default_factory=list)

    def is_expired(self) -> bool:
        if self.ttl == 0:
            return False
        return (time.time() - self.created_at) > self.ttl

    def to_dict(self) -> dict:
        d = asdict(self)
        d["embedding"] = d["embedding"][:5]  # Truncate for display
        d["encrypted_content"] = "[ENCRYPTED]"
        return d


class AESCipher:
    """AES-256-GCM encryption helper."""

    def __init__(self, key: Optional[bytes] = None):
        if not CRYPTO_AVAILABLE:
            self._key = None
            return
        if key:
            # Derive 32-byte key from provided bytes
            kdf = PBKDF2HMAC(
                algorithm=hashes.SHA256(),
                length=32,
                salt=b"SentinelAgent_v1",
                iterations=100_000,
            )
            self._key = kdf.derive(key)
        else:
            self._key = AESGCM.generate_key(bit_length=256)
        self._aesgcm = AESGCM(self._key)

    def encrypt(self, plaintext: str) -> bytes:
        if not CRYPTO_AVAILABLE or self._key is None:
            return plaintext.encode()
        nonce = os.urandom(12)
        ct = self._aesgcm.encrypt(nonce, plaintext.encode(), None)
        return nonce + ct

    def decrypt(self, ciphertext: bytes) -> str:
        if not CRYPTO_AVAILABLE or self._key is None:
            return ciphertext.decode()
        nonce, ct = ciphertext[:12], ciphertext[12:]
        return self._aesgcm.decrypt(nonce, ct, None).decode()

    def key_fingerprint(self) -> str:
        if self._key is None:
            return "PLAINTEXT_MODE"
        return hashlib.sha256(self._key).hexdigest()[:16]


class SecureVectorStore:
    """
    Encrypted FAISS-backed vector memory with TTL eviction.
    Thread-safe for concurrent agent access.
    """

    def __init__(
        self,
        dim: int = FAISS_DIM,
        ttl: float = MEMORY_TTL_SECONDS,
        max_entries: int = MAX_MEMORY_ENTRIES,
    ):
        self.dim = dim
        self.default_ttl = ttl
        self.max_entries = max_entries
        self._lock = threading.RLock()
        self._entries: Dict[str, MemoryEntry] = {}
        self._id_to_idx: Dict[str, int] = {}
        self._idx_to_id: Dict[int, str] = {}
        self._next_idx = 0

        # Initialize cipher
        raw_key = os.environ.get(ENCRYPTION_KEY_ENV, "SentinelDefault_ChangeInProd!")
        self._cipher = AESCipher(raw_key.encode())
        logger.info(
            f"SecureMemory initialized | "
            f"dim={dim} | TTL={ttl}s | max={max_entries} | "
            f"encryption_key_fingerprint={self._cipher.key_fingerprint()} | "
            f"crypto={'AES-256-GCM' if CRYPTO_AVAILABLE else 'PLAINTEXT'}"
        )

        # Initialize FAISS index
        if FAISS_AVAILABLE:
            self._index = faiss.IndexFlatIP(dim)  # Inner product (cosine on normalized vecs)
            logger.info("FAISS IndexFlatIP initialized")
        else:
            self._index = None  # Use numpy fallback

        # Start background TTL eviction thread
        self._eviction_thread = threading.Thread(
            target=self._ttl_eviction_loop, daemon=True
        )
        self._eviction_thread.start()

    # ─── Embedding ────────────────────────────────────────────────────────────

    def _embed(self, text: str) -> np.ndarray:
        """Convert text to normalized embedding vector."""
        if EMBEDDER_AVAILABLE:
            vec = _embedder.encode(text, convert_to_numpy=True)
        else:
            # Deterministic pseudo-embedding from hash
            h = hashlib.sha256(text.encode()).digest()
            # Tile the hash bytes to fill dim dimensions
            rng = np.random.RandomState(int.from_bytes(h[:4], "big"))
            vec = rng.randn(self.dim).astype(np.float32)

        # L2-normalize for cosine similarity via inner product
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.astype(np.float32)

    # ─── Write ────────────────────────────────────────────────────────────────

    def store(
        self,
        content: str,
        metadata: Optional[Dict] = None,
        ttl: Optional[float] = None,
        tags: Optional[List[str]] = None,
    ) -> str:
        """Encrypt and store content. Returns memory ID."""
        with self._lock:
            # Evict expired entries first
            self._evict_expired()

            # If at capacity, evict LRU
            if len(self._entries) >= self.max_entries:
                self._evict_lru()

            entry_id = str(uuid4())
            embedding = self._embed(content)
            encrypted = self._cipher.encrypt(content)
            content_hash = hashlib.sha256(content.encode()).hexdigest()

            entry = MemoryEntry(
                id=entry_id,
                content_hash=content_hash,
                encrypted_content=encrypted,
                embedding=embedding.tolist(),
                metadata=metadata or {},
                created_at=time.time(),
                ttl=ttl if ttl is not None else self.default_ttl,
                tags=tags or [],
            )
            self._entries[entry_id] = entry

            # Add to FAISS / numpy store
            idx = self._next_idx
            self._next_idx += 1
            self._id_to_idx[entry_id] = idx
            self._idx_to_id[idx] = entry_id

            if FAISS_AVAILABLE and self._index:
                self._index.add(embedding.reshape(1, -1))

            logger.debug(f"Memory stored | id={entry_id[:8]}... | ttl={entry.ttl}s | hash={content_hash[:8]}")
            return entry_id

    # ─── Read ─────────────────────────────────────────────────────────────────

    def retrieve(self, entry_id: str) -> Optional[str]:
        """Decrypt and return stored content by ID."""
        with self._lock:
            entry = self._entries.get(entry_id)
            if not entry:
                return None
            if entry.is_expired():
                self._delete_entry(entry_id)
                logger.info(f"Memory entry expired on retrieval: {entry_id[:8]}")
                return None
            entry.access_count += 1
            entry.last_accessed = time.time()
            return self._cipher.decrypt(entry.encrypted_content)

    def search(
        self,
        query: str,
        top_k: int = 5,
        filter_tags: Optional[List[str]] = None,
    ) -> List[Dict]:
        """Semantic search over encrypted memory."""
        with self._lock:
            self._evict_expired()

            if not self._entries:
                return []

            q_embed = self._embed(query).reshape(1, -1)
            active_ids = [
                eid for eid, entry in self._entries.items()
                if not entry.is_expired()
                and (not filter_tags or any(t in entry.tags for t in filter_tags))
            ]

            if not active_ids:
                return []

            # Build matrix of active embeddings
            vecs = np.array([self._entries[eid].embedding for eid in active_ids], dtype=np.float32)

            if FAISS_AVAILABLE and self._index and self._index.ntotal > 0:
                # Use FAISS – rebuild small index for filtered search
                tmp_idx = faiss.IndexFlatIP(self.dim)
                tmp_idx.add(vecs)
                scores, indices = tmp_idx.search(q_embed, min(top_k, len(active_ids)))
                results = []
                for score, i in zip(scores[0], indices[0]):
                    if i < 0:
                        continue
                    eid = active_ids[i]
                    entry = self._entries[eid]
                    content = self._cipher.decrypt(entry.encrypted_content)
                    entry.access_count += 1
                    entry.last_accessed = time.time()
                    results.append({
                        "id": eid,
                        "content": content,
                        "score": float(score),
                        "metadata": entry.metadata,
                        "tags": entry.tags,
                        "age_seconds": time.time() - entry.created_at,
                    })
            else:
                # NumPy cosine similarity fallback
                scores = (vecs @ q_embed.T).squeeze()
                if scores.ndim == 0:
                    scores = np.array([float(scores)])
                top_indices = np.argsort(-scores)[:top_k]
                results = []
                for i in top_indices:
                    eid = active_ids[i]
                    entry = self._entries[eid]
                    content = self._cipher.decrypt(entry.encrypted_content)
                    entry.access_count += 1
                    results.append({
                        "id": eid,
                        "content": content,
                        "score": float(scores[i]),
                        "metadata": entry.metadata,
                        "tags": entry.tags,
                        "age_seconds": time.time() - entry.created_at,
                    })

            logger.debug(f"Memory search | query='{query[:30]}...' | results={len(results)}")
            return results

    # ─── Delete / Eviction ────────────────────────────────────────────────────

    def _delete_entry(self, entry_id: str):
        """Remove entry from internal store (FAISS rebuild needed for real deletion)."""
        if entry_id in self._entries:
            del self._entries[entry_id]
            idx = self._id_to_idx.pop(entry_id, None)
            if idx is not None:
                self._idx_to_id.pop(idx, None)

    def _evict_expired(self):
        """Remove all expired entries (TTL-based eviction)."""
        expired = [eid for eid, e in self._entries.items() if e.is_expired()]
        for eid in expired:
            self._delete_entry(eid)
        if expired:
            logger.info(f"TTL Eviction: removed {len(expired)} expired memory entries")

    def _evict_lru(self):
        """Evict least-recently-used entry when at capacity."""
        if not self._entries:
            return
        lru_id = min(self._entries, key=lambda eid: self._entries[eid].last_accessed)
        logger.info(f"LRU Eviction: removed entry {lru_id[:8]}")
        self._delete_entry(lru_id)

    def _ttl_eviction_loop(self):
        """Background daemon that runs TTL eviction every 60 seconds."""
        while True:
            time.sleep(60)
            with self._lock:
                self._evict_expired()

    # ─── Stats ────────────────────────────────────────────────────────────────

    def stats(self) -> Dict:
        with self._lock:
            self._evict_expired()
            total = len(self._entries)
            expired_count = sum(1 for e in self._entries.values() if e.is_expired())
            return {
                "total_entries": total,
                "active_entries": total - expired_count,
                "max_entries": self.max_entries,
                "encryption": "AES-256-GCM" if CRYPTO_AVAILABLE else "PLAINTEXT",
                "faiss": "enabled" if FAISS_AVAILABLE else "numpy_fallback",
                "embedder": "SentenceTransformer" if EMBEDDER_AVAILABLE else "hash_pseudo",
                "default_ttl_seconds": self.default_ttl,
                "key_fingerprint": self._cipher.key_fingerprint(),
            }

    def clear(self):
        with self._lock:
            self._entries.clear()
            self._id_to_idx.clear()
            self._idx_to_id.clear()
            self._next_idx = 0
            if FAISS_AVAILABLE and self._index:
                self._index.reset()
            logger.warning("Memory store cleared!")
