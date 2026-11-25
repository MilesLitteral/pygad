import unittest
from dag import DAG


class DAGTests(unittest.TestCase):
    def test_shared_dependency_executes_once(self):
        graph = DAG()
        graph.add("source", lambda: 3)
        graph.add("twice", lambda x: x * 2, ("source",))
        graph.add("plus", lambda x: x + 1, ("source",))
        graph.add("sum", lambda x, y: x + y, ("twice", "plus"))
        self.assertEqual(graph.evaluate("sum"), 10)
        self.assertEqual(graph.evaluate("sum"), 10)
        self.assertEqual(graph.stats()["source"]["executions"], 1)
        self.assertEqual(graph.stats()["sum"]["executions"], 1)

    def test_dynamic_inputs_do_not_poison_static_cache(self):
        graph = DAG()
        graph.add("static", lambda: 5)
        graph.add("dynamic", lambda: 0, cache=False)
        graph.add("result", lambda a, b: a + b, ("static", "dynamic"))
        self.assertEqual(graph.evaluate("result", inputs={"dynamic": 10}), 15)
        self.assertEqual(graph.evaluate("result", inputs={"dynamic": 20}), 25)
        self.assertEqual(graph.stats()["static"]["executions"], 1)
        self.assertEqual(graph.stats()["result"]["executions"], 2)

    def test_missing_dependency_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown dependency"):
            DAG().add("bad", lambda x: x, ("missing",))

    def test_duplicate_node_rejected(self):
        graph = DAG().add("a", lambda: 0)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            graph.add("a", lambda: 1)

    def test_uncached_ancestor_invalidates_descendants(self):
        count = [0]
        def changing():
            count[0] += 1
            return count[0]
        graph = DAG().add("changing", changing, cache=False)
        graph.add("child", lambda x: x + 2, ("changing",))
        self.assertEqual(graph.evaluate("child"), 3)
        self.assertEqual(graph.evaluate("child"), 4)

    def test_cache_reset(self):
        graph = DAG().add("a", lambda: 3)
        graph.evaluate("a")
        graph.clear_cache()
        graph.evaluate("a")
        self.assertEqual(graph.stats()["a"]["executions"], 2)


if __name__ == "__main__":
    unittest.main()
