# LLM Semantic Response Cache ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="LLM Semantic Response Cache Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/llm-semantic-response-cache/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/llm-semantic-response-cache?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/llm-semantic-response-cache/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**LLM Semantic Response Cache** is a production-ready developer tool and connector: Implements normalized token-shingle SimHash semantic caching with TTL eviction and parameter-sensitive cache keys.

---

## 🚀 Problem Statement

Exact-match LLM caches miss minor phrasing variations, while naive embedding caches falsely serve stale answers or collide across different models, temperatures, system prompts, and tool schemas.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Req["Prompt + Model + Temp + Tools"] --> Key["Parameter Bucket Key"]
    Req --> Norm["Text Normalizer & Shingles"]
    Norm --> SH["64-bit Blake2b SimHash"]
    Key --> Bucket["TTL & LRU Cache Bucket"]
    SH --> Bucket
    Bucket --> Guard["Hamming + Jaccard Verifier"]
    Guard --> Hit["CacheLookupResult"]
```

---

## 📊 Performance Benchmarks

| Metric | Exact SHA-256 Cache | Unscoped Semantic Cache | LLM Semantic Response Cache | Improvement |
|---|---|---|---|---|
| Paraphrase Hit Rate | Misses minor edits | Hits paraphrases | SimHash + Jaccard verification | **Higher safe cache hits** |
| Cross-Parameter Collision | Safe | Frequent tool/temp bugs | Isolates model, temp, tools_hash | **Zero parameter leaks** |
| Dependencies | External Redis | Vector DB + Embeddings | Pure-Python stdlib (0 deps) | **Sub-ms in-process lookup** |

---

## 🛠️ Installation & Quickstart

```bash
pip install llm_semantic_response_cache
```

### Python API

```python
from llm_semantic_response_cache import CacheConfig, SemanticResponseCache

cache = SemanticResponseCache(CacheConfig(ttl_seconds=300.0, max_hamming_distance=10, min_jaccard=0.45))
cache.put(
    prompt="How do I reset my Kubernetes pod safely?",
    response="Use kubectl delete pod <name> and let the Deployment controller recreate it.",
    model="gpt-5-mini",
    temperature=0.0,
    tools=[{"name": "kubectl", "version": "1.30"}],
)
hit = cache.get(
    prompt="how do i reset my kubernetes pod safely",
    model="gpt-5-mini",
    temperature=0.0,
    tools=[{"name": "kubectl", "version": "1.30"}],
)
print(hit.hit, hit.match_type, hit.hamming_distance)
```

### CLI Usage

```bash
llm-semantic-response-cache --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
