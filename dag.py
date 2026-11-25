"""Small dependency-aware, memoizing directed acyclic graph executor.

Caching is per Graph instance. Nodes must be pure for caching to be correct.
Call clear_cache() if a node's callable relies on mutable external state.
"""
from dataclasses import dataclass
from typing import Callable, Tuple


@dataclass(frozen=True)
class Node:
    name: str
    func: Callable
    deps: Tuple[str, ...] = ()
    cache: bool = True


class DAG:
    def __init__(self):
        self.nodes = {}
        self._cache = {}
        self.calls = {}
        self.hits = {}

    def add(self, name, func, deps=(), cache=True):
        if name in self.nodes:
            raise ValueError(f"Duplicate node: {name}")
        self.nodes[name] = Node(name, func, tuple(deps), cache)
        try:
            self._validate()
        except ValueError:
            del self.nodes[name]
            raise
        return self

    def _validate(self):
        visiting, visited = set(), set()

        def visit(name):
            if name not in self.nodes:
                raise ValueError(f"Unknown dependency: {name}")
            if name in visiting:
                raise ValueError(f"Cycle detected at node: {name}")
            if name in visited:
                return
            visiting.add(name)
            for dep in self.nodes[name].deps:
                visit(dep)
            visiting.remove(name)
            visited.add(name)

        for key in self.nodes:
            visit(key)

    def evaluate(self, name, *, inputs=None):
        """Evaluate a requested node. inputs override named leaves per call.

        Input overrides are not cached, and all nodes depending on an input
        override are recomputed. Nodes independent of overrides stay cached.
        """
        inputs = {} if inputs is None else dict(inputs)
        unknown = inputs.keys() - self.nodes.keys()
        if unknown:
            raise KeyError(f"Unknown input node(s): {sorted(unknown)}")
        if name not in self.nodes:
            raise KeyError(name)
        local = {}
        affected = {}

        def resolve(key):
            if key in local:
                return local[key]
            if key in inputs:
                local[key] = inputs[key]
                affected[key] = True
                return local[key]
            node = self.nodes[key]
            args = [resolve(dep) for dep in node.deps]
            dynamic = not node.cache or any(affected[dep] for dep in node.deps)
            affected[key] = dynamic
            if node.cache and not dynamic and key in self._cache:
                self.hits[key] = self.hits.get(key, 0) + 1
                value = self._cache[key]
            else:
                value = node.func(*args)
                self.calls[key] = self.calls.get(key, 0) + 1
                if node.cache and not dynamic:
                    self._cache[key] = value
            local[key] = value
            return value

        return resolve(name)

    def clear_cache(self):
        self._cache.clear()

    def stats(self):
        return {name: {"executions": self.calls.get(name, 0),
                       "cache_hits": self.hits.get(name, 0)}
                for name in self.nodes}
