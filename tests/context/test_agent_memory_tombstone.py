"""
Tests for AgentMemory.delete_memory tombstone semantics.

BUILD 2 (data/plans/2026-08-16/nomic-embedder-migration-plan.md - Recon RESULTS;
specs/kg/supersession-spec.md rule 4, "Deletion stays forbidden on both sides",
extended to memory items per that plan's recon note): a delete on AgentMemory no
longer erases the item by default. It is tombstoned instead - metadata gains
`valid_until` + `superseded_at` (BiTemporalFact spelling, semantica/kg/
temporal_model.py) and the item is excluded from retrieve()/search() results,
but its content and vector history remain recoverable via get()/get_memory().
SEMANTICA_HARD_DELETE=1 (or any common truthy spelling) restores upstream's
permanent-erase behavior.
"""

from datetime import datetime, timezone

import pytest

from semantica.context.agent_memory import AgentMemory


class RecordingVectorStore:
    """Minimal VectorStore double exercising the 'concrete VectorStore
    implementation' path (store_vectors/delete_vectors) so ACTIVE-index
    mutation on tombstone can be asserted directly."""

    def __init__(self):
        self.stored_ids = []
        self.deleted_ids = []
        self._next_id = 0

    def store_vectors(self, vectors, metadata):
        ids = []
        for _ in vectors:
            ids.append(f"vec_{self._next_id}")
            self._next_id += 1
        self.stored_ids.extend(ids)
        return ids

    def delete_vectors(self, vector_ids):
        self.deleted_ids.extend(vector_ids)
        return True


class SearchResult:
    def __init__(self, id_, score):
        self.id = id_
        self.score = score


class FakeSearchVectorStore:
    """Exercises retrieve()'s `elif hasattr(self.vector_store, "search")`
    branch. Deliberately returns hits for every stored id (including
    tombstoned ones) to prove the memory layer's own read path -- not just
    the vector index -- refuses to surface a tombstoned item."""

    def __init__(self, memory):
        self._memory = memory

    def search(self, query, limit):
        return [
            SearchResult(mid, 0.9) for mid in list(self._memory.memory_items.keys())
        ]


@pytest.fixture(autouse=True)
def _clear_hard_delete_env(monkeypatch):
    monkeypatch.delenv("SEMANTICA_HARD_DELETE", raising=False)


class TestDeleteMemoryTombstoneDefault:
    def test_tombstoned_item_survives_with_stamped_metadata(self):
        memory = AgentMemory()
        memory_id = memory.store("keep me", metadata={"type": "note"})

        before = datetime.now(timezone.utc)
        assert memory.delete_memory(memory_id) is True
        after = datetime.now(timezone.utc)

        assert memory_id in memory.memory_items
        stored = memory.memory_items[memory_id]
        assert stored.content == "keep me"

        for field in ("valid_until", "superseded_at"):
            raw = stored.metadata.get(field)
            assert raw is not None, f"expected metadata[{field!r}] to be stamped"
            stamped = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            assert before <= stamped <= after

    def test_get_memory_still_recovers_content_after_delete(self):
        memory = AgentMemory()
        memory_id = memory.store("recoverable", metadata={"type": "note"})
        memory.delete_memory(memory_id)

        recovered = memory.get_memory(memory_id)
        assert recovered is not None
        assert recovered["content"] == "recoverable"
        assert recovered["metadata"]["valid_until"] is not None

    def test_double_delete_is_not_reported_as_success(self):
        memory = AgentMemory()
        memory_id = memory.store("once", metadata={"type": "note"})
        assert memory.delete_memory(memory_id) is True
        assert memory.delete_memory(memory_id) is False  # already tombstoned

    def test_delete_unknown_id_returns_false(self):
        memory = AgentMemory()
        assert memory.delete_memory("nope") is False


class TestSearchRetrieveExclusion:
    """Each of retrieve()/search()'s three internal sources must refuse a
    tombstoned item on its own -- not merely by accident of another layer."""

    def test_search_short_term_excludes_tombstoned_item(self):
        memory = AgentMemory(short_term_limit=10, token_limit=10000)
        keep_id = memory.store("pine forest trail", metadata={"type": "note"})
        gone_id = memory.store("pine forest ridge", metadata={"type": "note"})
        memory.delete_memory(gone_id)

        hits = memory._search_short_term("pine forest", {})
        ids = {r["memory_id"] for r in hits}
        assert keep_id in ids
        assert gone_id not in ids

    def test_keyword_search_excludes_tombstoned_item(self):
        memory = AgentMemory()
        keep_id = memory.store("kiwi lagoon marsh", metadata={"type": "note"})
        gone_id = memory.store("kiwi lagoon delta", metadata={"type": "note"})
        memory.delete_memory(gone_id)

        hits = memory._keyword_search("kiwi lagoon", 10, {})
        ids = {r["memory_id"] for r in hits}
        assert keep_id in ids
        assert gone_id not in ids

    def test_vector_mapped_result_excludes_tombstoned_item(self):
        memory = AgentMemory()
        keep_id = memory.store(
            "zzz-unique-keep", metadata={"type": "note"}, skip_vector=True
        )
        gone_id = memory.store(
            "zzz-unique-gone", metadata={"type": "note"}, skip_vector=True
        )
        memory.vector_store = FakeSearchVectorStore(memory)
        memory.delete_memory(gone_id)
        memory.short_term_memory = []  # isolate the vector-mapped path

        results = memory.retrieve("zzz-unique", max_results=10, min_score=0.0)
        ids = {r["memory_id"] for r in results}
        assert keep_id in ids
        assert gone_id not in ids

    def test_retrieve_end_to_end_excludes_tombstoned_item(self):
        memory = AgentMemory()
        keep_id = memory.store("apple banana orchard", metadata={"type": "note"})
        gone_id = memory.store("apple banana grove", metadata={"type": "note"})
        memory.delete_memory(gone_id)

        results = memory.retrieve("apple banana", max_results=10, min_score=0.0)
        ids = {r["memory_id"] for r in results}
        assert keep_id in ids
        assert gone_id not in ids

    def test_search_alias_excludes_tombstoned_item(self):
        memory = AgentMemory()
        keep_id = memory.store("orange cascade valley", metadata={"type": "note"})
        gone_id = memory.store("orange cascade summit", metadata={"type": "note"})
        memory.delete_memory(gone_id)

        results = memory.search("orange cascade", max_results=10)
        ids = {r["memory_id"] for r in results}
        assert keep_id in ids
        assert gone_id not in ids


class TestVectorHistoryExclusionNotErasure:
    def test_delete_removes_from_active_vector_index_but_keeps_content(self):
        vs = RecordingVectorStore()
        memory = AgentMemory(vector_store=vs)
        memory_id = memory.store("vectorized content", metadata={"type": "note"})
        assert memory_id in memory._vector_ids

        memory.delete_memory(memory_id)

        assert memory_id not in memory._vector_ids
        assert vs.deleted_ids  # delete_vectors was invoked - active-index exclusion
        assert memory.memory_items[memory_id].content == "vectorized content"


class TestHardDeleteFlag:
    def test_hard_delete_env_flag_restores_upstream_erase(self, monkeypatch):
        monkeypatch.setenv("SEMANTICA_HARD_DELETE", "1")
        memory = AgentMemory()
        memory_id = memory.store("erase me", metadata={"type": "note"})

        assert memory.delete_memory(memory_id) is True
        assert memory_id not in memory.memory_items
        assert memory.get_memory(memory_id) is None
        assert memory.exists(memory_id) is False

    @pytest.mark.parametrize("value", ["1", "true", "True", "YES", "on"])
    def test_hard_delete_flag_accepts_common_truthy_spellings(
        self, monkeypatch, value
    ):
        monkeypatch.setenv("SEMANTICA_HARD_DELETE", value)
        memory = AgentMemory()
        memory_id = memory.store("erase me too", metadata={"type": "note"})
        memory.delete_memory(memory_id)
        assert memory_id not in memory.memory_items

    def test_hard_delete_flag_off_by_default(self):
        memory = AgentMemory()
        memory_id = memory.store("stay tombstoned", metadata={"type": "note"})
        memory.delete_memory(memory_id)
        assert memory_id in memory.memory_items  # tombstoned, not erased


class TestReplaceInPlaceUnaffectedByTombstoning:
    """_replace_memory_item (store() over an existing id, and update()) must
    keep working atomically and must never recurse or leak stray tombstone
    metadata onto the replacement content."""

    def test_store_with_existing_memory_id_replaces_without_recursion(self):
        memory = AgentMemory()
        first_id = memory.store(
            "first version", metadata={"type": "note"}, memory_id="fixed-id"
        )
        second_id = memory.store(
            "second version", metadata={"type": "note"}, memory_id="fixed-id"
        )
        assert first_id == second_id == "fixed-id"

        current = memory.get_memory("fixed-id")
        assert current["content"] == "second version"
        assert "valid_until" not in current["metadata"]
        assert len(memory.memory_items) == 1

    def test_update_replaces_content_without_tombstoning(self):
        memory = AgentMemory()
        memory_id = memory.store("before update", metadata={"type": "note"})

        assert memory.update(memory_id, content="after update") is True
        current = memory.get_memory(memory_id)
        assert current["content"] == "after update"
        assert "valid_until" not in current["metadata"]


class TestAliasAndBatchPathsTombstoneByDefault:
    def test_forget_tombstones(self):
        memory = AgentMemory()
        memory_id = memory.store("forget me", metadata={"type": "note"})
        assert memory.forget(memory_id) is True
        assert memory_id in memory.memory_items
        assert memory.memory_items[memory_id].metadata.get("valid_until") is not None

    def test_delete_alias_tombstones(self):
        memory = AgentMemory()
        memory_id = memory.store("delete me", metadata={"type": "note"})
        assert memory.delete(memory_id) is True
        assert memory_id in memory.memory_items

    def test_batch_delete_tombstones_each(self):
        memory = AgentMemory()
        ids = [memory.store(f"batch {i}", metadata={"type": "note"}) for i in range(3)]
        deleted = memory.batch_delete(ids)
        assert deleted == 3
        for mid in ids:
            assert mid in memory.memory_items
            assert memory.memory_items[mid].metadata.get("valid_until") is not None

    def test_clear_memory_tombstones_matching_items_only(self):
        memory = AgentMemory()
        a = memory.store("clear a", metadata={"type": "scratch"})
        b = memory.store("clear b", metadata={"type": "scratch"})
        keep = memory.store("keep c", metadata={"type": "permanent"})

        cleared = memory.clear_memory(type="scratch")

        assert cleared == 2
        for mid in (a, b):
            assert memory.memory_items[mid].metadata.get("valid_until") is not None
        assert memory.memory_items[keep].metadata.get("valid_until") is None
