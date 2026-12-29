"""Normalized Token-Shingle SimHash Semantic Cache with Parameter-Sensitive Keys."""
from .core import (
    CacheConfig,
    CacheEntry,
    CacheLookupResult,
    CacheStats,
    SemanticCacheError,
    SemanticResponseCache,
    build_parameter_key,
    compute_simhash,
    hamming_distance,
    normalize_prompt,
)

__version__ = "0.1.0"
__all__ = [
    "CacheConfig",
    "CacheEntry",
    "CacheLookupResult",
    "CacheStats",
    "SemanticCacheError",
    "SemanticResponseCache",
    "build_parameter_key",
    "compute_simhash",
    "hamming_distance",
    "normalize_prompt",
]
