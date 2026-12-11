import unittest

from pytorch_elastic_rendezvous_recovery_validator.bounded import (
    BoundedMap,
    BoundedQueue,
    CapacityExceeded,
    MemoryLimits,
    estimate_bytes,
)
from pytorch_elastic_rendezvous_recovery_validator.scenario import run_pressure


class BoundedMapTests(unittest.TestCase):
    def test_entry_cap_fails_closed(self) -> None:
        store = BoundedMap("membership_table", max_entries=3)
        store.put("a", 1)
        store["b"] = 2
        store.put("c", 3)
        with self.assertRaises(CapacityExceeded) as ctx:
            store.put("d", 4)
        self.assertEqual(ctx.exception.store, "membership_table")
        self.assertEqual(ctx.exception.kind, "entries")
        self.assertEqual(len(store), 3)
        self.assertEqual(store.insert_rejections, 1)

    def test_byte_cap_fails_closed(self) -> None:
        store = BoundedMap(
            "pending_gradients", max_entries=100, max_bytes=50,
            entry_size=lambda key, value: 10,
        )
        for index in range(5):
            store.put(index, object())
        self.assertEqual(store.memory_bytes(), 50)
        with self.assertRaises(CapacityExceeded) as ctx:
            store.put(5, object())
        self.assertEqual(ctx.exception.kind, "bytes")
        self.assertEqual(len(store), 5)

    def test_update_reaccounts_bytes(self) -> None:
        store = BoundedMap("x", max_entries=10, max_bytes=1_000,
                           entry_size=lambda key, value: value)
        store.put("k", 10)
        self.assertEqual(store.memory_bytes(), 10)
        store.put("k", 30)
        self.assertEqual(store.memory_bytes(), 30)
        self.assertEqual(len(store), 1)

    def test_lru_eviction_respects_entry_cap(self) -> None:
        store = BoundedMap("sessions", max_entries=2, evict_on_full=True)
        store.put("a", 1)
        store.put("b", 2)
        store.put("c", 3)
        self.assertEqual(list(store.keys()), ["b", "c"])
        self.assertEqual(store.evictions, 1)
        self.assertNotIn("a", store)
        self.assertEqual(store.peak_entries, 2)

    def test_pinned_keys_are_not_evicted(self) -> None:
        store = BoundedMap("s", max_entries=1, evict_on_full=True, pinned={"active"})
        store.put("active", 1)
        with self.assertRaises(CapacityExceeded):
            store.put("other", 2)

    def test_queue_cap(self) -> None:
        queue = BoundedQueue("waiting_workers", max_items=2, item_size=lambda item: 1)
        queue.enqueue("a")
        queue.enqueue("b")
        with self.assertRaises(CapacityExceeded):
            queue.enqueue("c")
        self.assertEqual(queue.dequeue(), "a")
        self.assertEqual(len(queue), 1)

    def test_estimate_bytes_handles_strings_and_dataclasses(self) -> None:
        self.assertGreater(estimate_bytes("hello"), 0)
        self.assertGreater(estimate_bytes({"a": [1, 2, 3]}), 0)


class MemoryLimitsContractTests(unittest.TestCase):
    def test_named_stores_are_the_five_required(self) -> None:
        names = set(MemoryLimits().named_stores())
        self.assertEqual(
            names,
            {
                "membership_table",
                "rendezvous_sessions",
                "checkpoint_refs",
                "pending_gradients",
                "waiting_workers",
            },
        )

    def test_limits_reject_non_positive(self) -> None:
        with self.assertRaises(ValueError):
            MemoryLimits(membership_entries=0).validate()

    def test_pressure_proves_every_cap_is_real(self) -> None:
        report = run_pressure()
        self.assertEqual(report["status"], "PASS")
        self.assertTrue(report["all_caps_enforced"])
        checks = {check["store"]: check for check in report["checks"]}
        self.assertEqual(
            set(checks),
            {
                "membership_table",
                "rendezvous_sessions",
                "checkpoint_refs",
                "pending_gradients",
                "waiting_workers",
            },
        )
        for name, check in checks.items():
            self.assertTrue(check["enforced"], msg=name)
            self.assertIsNotNone(check["rejection"], msg=name)
            usage = check["usage"]
            self.assertLessEqual(usage["entries"], usage["max_entries"])
            if usage["max_bytes"] is not None:
                self.assertLessEqual(usage["estimated_bytes"], usage["max_bytes"])


if __name__ == "__main__":
    unittest.main()
