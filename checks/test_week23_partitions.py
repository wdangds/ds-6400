"""Check the chapter's grouping rules without running its simulations."""

import ast
from pathlib import Path
import re
import unittest

import numpy as np


def chapter_functions():
    source = (Path(__file__).resolve().parents[1] / "weeks" / "23.qmd").read_text()
    cells = re.findall(r"```\{python\}\n(.*?)\n```", source, re.S)
    tree = ast.parse("\n\n".join(cells))
    functions = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"get_partition", "estimated_partitions2"}
    ]
    scope = {
        "np": np, "TOL": 1e-5, "Q": 4, "P": 30, "BLOCK": 5,
        "GROUPS": {
            "X1": np.arange(2),
            "X2": np.arange(2, 11),
            "X3": np.arange(11, 30),
        },
    }
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(__file__), "exec"), scope)
    return scope


class PartitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scope = chapter_functions()

    def partition(self, effects, tol=1e-5):
        return self.scope["get_partition"](effects, tol)

    def test_scalar_chain_does_not_merge_distant_endpoints(self):
        np.testing.assert_array_equal(self.partition([0, 0.75e-5, 1.5e-5]), [0, 0, 1])

    def test_scalar_groups_follow_sorted_bounded_ranges(self):
        effects = [3e-5, 0, 0.4e-5, 1.6e-5, -0.4e-5]
        np.testing.assert_array_equal(self.partition(effects), [2, 0, 0, 1, 0])

    def test_all_block_coordinates_constrain_fusion(self):
        blocks = [[0, 0], [0, 0.75e-5], [0, 1.5e-5]]
        np.testing.assert_array_equal(self.partition(blocks), [0, 0, 1])

    def test_intervening_block_does_not_split_a_compatible_group(self):
        blocks = [[0, 0], [1e-8, 100], [2e-8, 0]]
        np.testing.assert_array_equal(self.partition(blocks), [0, 1, 0])

    def test_group_ranges_and_permutation_invariance(self):
        rng = np.random.default_rng(23)
        for _ in range(50):
            blocks = rng.normal(size=(20, 5)) * 1e-5
            labels = self.partition(blocks)
            for group in np.unique(labels):
                self.assertTrue(np.all(np.ptp(blocks[labels == group], axis=0) <= 1e-5))
            permutation = rng.permutation(len(blocks))
            permuted_labels = self.partition(blocks[permutation])
            np.testing.assert_array_equal(permuted_labels, labels[permutation])

    def test_simulation_two_uses_the_shared_rule(self):
        beta = np.zeros(154)
        beta[:4] = 10  # The unpenalized reference curve does not define category groups.
        beta[4] = 0.75e-5
        beta[9] = 1.5e-5
        partitions = self.scope["estimated_partitions2"](beta)
        np.testing.assert_array_equal(partitions["X1"], [0, 0, 1])
        for name in ("X2", "X3"):
            self.assertEqual(len(np.unique(partitions[name])), 1)


if __name__ == "__main__":
    unittest.main()
