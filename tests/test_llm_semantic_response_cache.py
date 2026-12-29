import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from llm_semantic_response_cache import (
    CacheConfig,
    SemanticCacheError,
    SemanticResponseCache,
    build_parameter_key,
)
from llm_semantic_response_cache.cli import main


class TestLlmSemanticResponseCache(unittest.TestCase):
    def test_exact_normalized_and_semantic_paraphrase_hits(self):
        t = [0.0]
        cache = SemanticResponseCache(CacheConfig(max_hamming_distance=16, min_jaccard=0.4), clock=lambda: t[0])
        cache.put(
            prompt="How can I safely restart a Kubernetes deployment without downtime?",
            response="Run kubectl rollout restart deployment/app",
            model="gpt-5-mini",
        )
        exact = cache.get("how can i safely restart a kubernetes deployment without downtime", model="gpt-5-mini")
        self.assertTrue(exact.hit)
        self.assertEqual(exact.match_type, "exact")

        near = cache.get("how can i safely restart kubernetes deployment without any downtime", model="gpt-5-mini")
        self.assertTrue(near.hit)
        self.assertEqual(near.match_type, "semantic")

    def test_parameter_isolation_blocks_cross_model_temp_and_tool_collisions(self):
        cache = SemanticResponseCache()
        cache.put("Summarize Q4 metrics", "A1", model="flash", temperature=0.0, tools=[{"name": "sql"}])
        self.assertFalse(cache.get("Summarize Q4 metrics", model="pro", temperature=0.0, tools=[{"name": "sql"}]).hit)
        self.assertFalse(cache.get("Summarize Q4 metrics", model="flash", temperature=0.4, tools=[{"name": "sql"}]).hit)
        self.assertFalse(cache.get("Summarize Q4 metrics", model="flash", temperature=0.0, tools=[{"name": "web"}]).hit)
        self.assertNotEqual(
            build_parameter_key("flash", tools=[{"name": "a"}]),
            build_parameter_key("flash", tools=[{"name": "b"}]),
        )

    def test_ttl_expiration_and_lru_eviction(self):
        t = [10.0]
        cache = SemanticResponseCache(CacheConfig(ttl_seconds=30.0, max_entries=2), clock=lambda: t[0])
        cache.put("alpha query one", "r1", model="m")
        cache.put("beta query two", "r2", model="m")
        cache.put("gamma query three", "r3", model="m")
        self.assertEqual(cache.stats.evictions_lru, 1)
        self.assertFalse(cache.get("alpha query one", model="m").hit)
        t[0] = 45.0
        self.assertFalse(cache.get("beta query two", model="m").hit)
        self.assertEqual(cache.stats.evictions_ttl, 2)

    def test_high_temperature_bypasses_cache(self):
        cache = SemanticResponseCache(CacheConfig(bypass_above_temperature=0.5))
        cache.put("creative poem", "roses", model="m", temperature=0.7)
        res = cache.get("creative poem", model="m", temperature=0.7)
        self.assertFalse(res.hit)
        self.assertEqual(res.match_type, "bypass")

    def test_invalid_inputs_raise_error(self):
        with self.assertRaises(SemanticCacheError):
            CacheConfig(ttl_seconds=0)
        cache = SemanticResponseCache()
        with self.assertRaises(SemanticCacheError):
            cache.put("!!!", "bad", model="m")

    def test_cli_demo_and_input_ops(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--demo", "--json"])
        self.assertEqual(rc, 0)
        demo_out = json.loads(buf.getvalue())
        self.assertTrue(demo_out["lookups"][0]["hit"])
        self.assertFalse(demo_out["lookups"][1]["hit"])

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ops.json"
            p.write_text(
                json.dumps({
                    "ops": [
                        {"op": "put", "now": 1, "prompt": "check health status", "response": "ok", "model": "mini"},
                        {"op": "get", "now": 2, "prompt": "check health status", "model": "mini"},
                    ]
                }),
                encoding="utf-8",
            )
            out = io.StringIO()
            with redirect_stdout(out):
                rc2 = main(["--input", str(p), "--json"])
            self.assertEqual(rc2, 0)
            self.assertTrue(json.loads(out.getvalue())["results"][1]["hit"])


if __name__ == "__main__":
    unittest.main()
