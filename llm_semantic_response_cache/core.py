"""Core SimHash semantic cache with parameter-bucket isolation, Jaccard verification, and TTL."""
import hashlib
import json
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple


WORD_RE = re.compile(r"[a-z0-9]+")


class SemanticCacheError(ValueError):
    """Raised when cache configuration or lookup inputs are invalid."""


@dataclass(frozen=True)
class CacheConfig:
    """Configuration for semantic matching thresholds, TTL, and capacity."""

    ttl_seconds: float = 600.0
    max_entries: int = 1024
    shingle_size: int = 2
    max_hamming_distance: int = 12
    min_jaccard: float = 0.45
    bypass_above_temperature: Optional[float] = 0.8

    def __post_init__(self) -> None:
        if self.ttl_seconds <= 0:
            raise SemanticCacheError("ttl_seconds must be positive")
        if self.max_entries <= 0:
            raise SemanticCacheError("max_entries must be positive")
        if self.shingle_size <= 0:
            raise SemanticCacheError("shingle_size must be positive")
        if not (0 <= self.max_hamming_distance <= 64):
            raise SemanticCacheError("max_hamming_distance must be in [0, 64]")
        if not (0.0 <= self.min_jaccard <= 1.0):
            raise SemanticCacheError("min_jaccard must be in [0.0, 1.0]")


@dataclass
class CacheEntry:
    """Stored response entry with semantic signature and expiration metadata."""

    entry_id: str
    param_key: str
    normalized_text: str
    simhash: int
    shingles: Set[str]
    response: Any
    created_at: float
    expires_at: float
    hits: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "param_key": self.param_key,
            "normalized_text": self.normalized_text,
            "simhash": f"{self.simhash:016x}",
            "response": self.response,
            "created_at": round(self.created_at, 4),
            "expires_at": round(self.expires_at, 4),
            "hits": self.hits,
        }


@dataclass(frozen=True)
class CacheLookupResult:
    """Outcome of a semantic cache lookup."""

    hit: bool
    match_type: str  # "exact", "semantic", "miss", "bypass"
    response: Any = None
    param_key: str = ""
    hamming_distance: Optional[int] = None
    jaccard_similarity: Optional[float] = None
    matched_entry_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hit": self.hit,
            "match_type": self.match_type,
            "response": self.response,
            "param_key": self.param_key,
            "hamming_distance": self.hamming_distance,
            "jaccard_similarity": None if self.jaccard_similarity is None else round(self.jaccard_similarity, 4),
            "matched_entry_id": self.matched_entry_id,
        }


@dataclass
class CacheStats:
    """Cumulative cache hit/miss/eviction telemetry."""

    exact_hits: int = 0
    semantic_hits: int = 0
    misses: int = 0
    bypasses: int = 0
    evictions_ttl: int = 0
    evictions_lru: int = 0

    @property
    def total_hits(self) -> int:
        return self.exact_hits + self.semantic_hits

    @property
    def total_lookups(self) -> int:
        return self.total_hits + self.misses + self.bypasses

    def to_dict(self) -> Dict[str, Any]:
        return {
            "exact_hits": self.exact_hits,
            "semantic_hits": self.semantic_hits,
            "misses": self.misses,
            "bypasses": self.bypasses,
            "evictions_ttl": self.evictions_ttl,
            "evictions_lru": self.evictions_lru,
            "hit_rate": round(self.total_hits / self.total_lookups, 4) if self.total_lookups else 0.0,
        }


def normalize_prompt(text: str) -> str:
    """Lowercase and collapse punctuation/whitespace into canonical tokens."""
    if not isinstance(text, str):
        raise SemanticCacheError("prompt must be a string")
    return " ".join(WORD_RE.findall(text.lower()))


def _token_shingles(normalized_text: str, shingle_size: int) -> List[str]:
    tokens = normalized_text.split()
    if not tokens:
        return []
    if len(tokens) <= shingle_size:
        return [" ".join(tokens)] + tokens
    shingles = [" ".join(tokens[i : i + shingle_size]) for i in range(len(tokens) - shingle_size + 1)]
    return shingles + tokens


def compute_simhash(normalized_text: str, shingle_size: int = 2) -> Tuple[int, Set[str]]:
    """Compute a deterministic 64-bit SimHash fingerprint and shingle set."""
    shingles = _token_shingles(normalized_text, shingle_size)
    if not shingles:
        return 0, set()
    weights = [0] * 64
    shingle_set = set(shingles)
    for sh in shingles:
        digest = hashlib.blake2b(sh.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "big")
        for bit in range(64):
            if (val >> bit) & 1:
                weights[bit] += 1
            else:
                weights[bit] -= 1
    fp = 0
    for bit, w in enumerate(weights):
        if w > 0:
            fp |= 1 << bit
    return fp, shingle_set


def hamming_distance(a: int, b: int) -> int:
    """Return number of differing bits between two 64-bit fingerprints."""
    x = a ^ b
    return bin(x).count("1")


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def build_parameter_key(
    model: str,
    temperature: float = 0.0,
    system_prompt: str = "",
    tools: Optional[Sequence[Dict[str, Any]]] = None,
    tools_hash: Optional[str] = None,
) -> str:
    """Compute a canonical isolation key for inference parameters."""
    if not isinstance(model, str) or not model.strip():
        raise SemanticCacheError("model must be a non-empty string")
    if tools_hash is None:
        canonical_tools = json.dumps(list(tools or []), sort_keys=True, separators=(",", ":"))
        t_hash = hashlib.sha256(canonical_tools.encode("utf-8")).hexdigest()[:16]
    else:
        t_hash = str(tools_hash)
    sys_hash = hashlib.sha256(system_prompt.strip().encode("utf-8")).hexdigest()[:16]
    payload = f"{model.strip()}|t={round(float(temperature), 4)}|sys={sys_hash}|tools={t_hash}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


class SemanticResponseCache:
    """In-memory SimHash semantic response cache with parameter-key isolation and TTL."""

    def __init__(
        self,
        config: Optional[CacheConfig] = None,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self.config = config or CacheConfig()
        self._clock = clock or time.monotonic
        self._entries: "OrderedDict[str, CacheEntry]" = OrderedDict()
        self.stats = CacheStats()
        self._seq = 0

    def _evict_expired(self, now: float) -> None:
        expired_keys = [k for k, v in self._entries.items() if now >= v.expires_at]
        for k in expired_keys:
            del self._entries[k]
            self.stats.evictions_ttl += 1

    def put(
        self,
        prompt: str,
        response: Any,
        model: str,
        temperature: float = 0.0,
        system_prompt: str = "",
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        tools_hash: Optional[str] = None,
        ttl_seconds: Optional[float] = None,
    ) -> CacheEntry:
        """Store a normalized prompt/response pair under its parameter isolation key."""
        now = float(self._clock())
        self._evict_expired(now)

        norm = normalize_prompt(prompt)
        if not norm:
            raise SemanticCacheError("Cannot cache an empty or punctuation-only prompt")
        param_key = build_parameter_key(
            model=model,
            temperature=temperature,
            system_prompt=system_prompt,
            tools=tools,
            tools_hash=tools_hash,
        )
        simhash, shingles = compute_simhash(norm, self.config.shingle_size)
        ttl = self.config.ttl_seconds if ttl_seconds is None else float(ttl_seconds)
        if ttl <= 0:
            raise SemanticCacheError("ttl_seconds must be positive")

        # Update existing exact normalized entry in same param bucket if present
        for eid, existing in list(self._entries.items()):
            if existing.param_key == param_key and existing.normalized_text == norm:
                existing.response = response
                existing.created_at = now
                existing.expires_at = now + ttl
                self._entries.move_to_end(eid)
                return existing

        while len(self._entries) >= self.config.max_entries:
            self._entries.popitem(last=False)
            self.stats.evictions_lru += 1

        self._seq += 1
        entry_id = f"ent_{self._seq:06d}"
        entry = CacheEntry(
            entry_id=entry_id,
            param_key=param_key,
            normalized_text=norm,
            simhash=simhash,
            shingles=shingles,
            response=response,
            created_at=now,
            expires_at=now + ttl,
        )
        self._entries[entry_id] = entry
        return entry

    def get(
        self,
        prompt: str,
        model: str,
        temperature: float = 0.0,
        system_prompt: str = "",
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        tools_hash: Optional[str] = None,
    ) -> CacheLookupResult:
        """Look up an exact or semantically close response within the same parameter bucket."""
        now = float(self._clock())
        self._evict_expired(now)

        param_key = build_parameter_key(
            model=model,
            temperature=temperature,
            system_prompt=system_prompt,
            tools=tools,
            tools_hash=tools_hash,
        )
        if (
            self.config.bypass_above_temperature is not None
            and float(temperature) > self.config.bypass_above_temperature
        ):
            self.stats.bypasses += 1
            return CacheLookupResult(hit=False, match_type="bypass", param_key=param_key)

        norm = normalize_prompt(prompt)
        if not norm:
            self.stats.misses += 1
            return CacheLookupResult(hit=False, match_type="miss", param_key=param_key)

        q_simhash, q_shingles = compute_simhash(norm, self.config.shingle_size)

        best_entry: Optional[CacheEntry] = None
        best_dist = 65
        best_jacc = -1.0

        for entry in self._entries.values():
            if entry.param_key != param_key:
                continue
            if entry.normalized_text == norm:
                entry.hits += 1
                self._entries.move_to_end(entry.entry_id)
                self.stats.exact_hits += 1
                return CacheLookupResult(
                    hit=True,
                    match_type="exact",
                    response=entry.response,
                    param_key=param_key,
                    hamming_distance=0,
                    jaccard_similarity=1.0,
                    matched_entry_id=entry.entry_id,
                )
            dist = hamming_distance(q_simhash, entry.simhash)
            if dist <= self.config.max_hamming_distance:
                jacc = _jaccard(q_shingles, entry.shingles)
                if jacc >= self.config.min_jaccard:
                    if dist < best_dist or (dist == best_dist and jacc > best_jacc):
                        best_dist = dist
                        best_jacc = jacc
                        best_entry = entry

        if best_entry is not None:
            best_entry.hits += 1
            self._entries.move_to_end(best_entry.entry_id)
            self.stats.semantic_hits += 1
            return CacheLookupResult(
                hit=True,
                match_type="semantic",
                response=best_entry.response,
                param_key=param_key,
                hamming_distance=best_dist,
                jaccard_similarity=best_jacc,
                matched_entry_id=best_entry.entry_id,
            )

        self.stats.misses += 1
        return CacheLookupResult(hit=False, match_type="miss", param_key=param_key)

    def size(self) -> int:
        self._evict_expired(float(self._clock()))
        return len(self._entries)
