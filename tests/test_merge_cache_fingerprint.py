"""The merge page's on-disk fingerprint must actually reach the cache key.

`pages/private_peak_dataset_merge.py` guards its cached source inspectors with
`_fingerprint()` (shard path + mtime + size) so a rebuilt dataset is re-read.
Streamlit drops underscore-prefixed arguments from the cache key, so declaring
that parameter as `_fp` keys the cache on the path alone: a dataset rebuilt
under the same name inside one session keeps serving the previous shard list,
row count and schema — which silently merged 6 of 7 shards and reported a stale
`snr: null` dtype conflict.
"""

import ast
import unittest
from pathlib import Path

import streamlit as st

PAGE = Path(__file__).resolve().parents[1] / "pages/private_peak_dataset_merge.py"


def _cached_functions(path):
    """Every `@st.cache_data`-decorated function in a module, as AST nodes."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        for dec in node.decorator_list:
            target = dec.func if isinstance(dec, ast.Call) else dec
            if (
                isinstance(target, ast.Attribute)
                and target.attr in {"cache_data", "cache_resource"}
                and isinstance(target.value, ast.Name)
                and target.value.id == "st"
            ):
                yield node


class MergeCacheFingerprintTest(unittest.TestCase):
    def test_streamlit_still_ignores_underscore_arguments(self):
        """The premise of this whole test file — pinned, in case it changes."""
        seen = []

        @st.cache_data(show_spinner=False)
        def probe(key, _ignored):
            seen.append(_ignored)
            return _ignored

        self.assertEqual(probe("k", 1), 1)
        self.assertEqual(probe("k", 2), 1, "underscore arg entered the key")
        self.assertEqual(seen, [1])

    def test_no_cached_merge_function_hides_a_parameter(self):
        offenders = []
        for fn in _cached_functions(PAGE):
            args = fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs
            offenders += [
                f"{fn.name}({a.arg})" for a in args if a.arg.startswith("_")
            ]
        self.assertEqual(
            offenders,
            [],
            "underscore-prefixed parameters are excluded from the Streamlit "
            "cache key; rename them so the fingerprint counts",
        )

    def test_fingerprint_is_passed_to_every_cached_inspector(self):
        """Each cached inspector still receives `_fingerprint(...)`."""
        tree = ast.parse(PAGE.read_text(encoding="utf-8"))
        cached = {fn.name for fn in _cached_functions(PAGE)}
        called_with_fp = set()
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            ):
                continue
            if node.func.id not in cached:
                continue
            for arg in node.args:
                if (
                    isinstance(arg, ast.Call)
                    and isinstance(arg.func, ast.Name)
                    and arg.func.id == "_fingerprint"
                ):
                    called_with_fp.add(node.func.id)
        self.assertEqual(cached, called_with_fp)


if __name__ == "__main__":
    unittest.main()
