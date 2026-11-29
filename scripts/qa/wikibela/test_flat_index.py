"""Compare the opt-in storage mode to the pinned CPU FAISS reader and search."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import faiss
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "crates/anno-cli/src/cli/commands"))
from mhel import mapped_flat_index


class FlatIndex(unittest.TestCase):
    def test_scores_ids_ties_and_padding_match_eager_faiss(self):
        rng = np.random.default_rng(42)
        data = rng.normal(size=(2049, 300)).astype("float32")
        data[::256] = data[0]
        queries = data[:25].copy()
        queries[1] = 0
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "flat.index")
            source = faiss.IndexFlatIP(300)
            source.add(data)
            faiss.write_index(source, path)
            stock = faiss.read_index(path)
            mapped = mapped_flat_index(path)
            for batch, k in [(1, 1), (2, 5), (25, 50), (1, 2050)]:
                with self.subTest(batch=batch, k=k):
                    expected = stock.search(queries[:batch], k)
                    actual = mapped.search(queries[:batch], k)
                    np.testing.assert_array_equal(actual[1], expected[1])
                    np.testing.assert_array_equal(actual[0], expected[0])

    def test_rejects_other_index_types(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "l2.index")
            faiss.write_index(faiss.IndexFlatL2(300), path)
            with self.assertRaisesRegex(ValueError, "IndexFlatIP"):
                mapped_flat_index(path)

    @unittest.skipUnless(sys.platform.startswith("linux"), "requires Linux virtual memory maps")
    def test_detects_heap_backed_flat_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "flat.index")
            index = faiss.IndexFlatIP(300)
            index.add(np.ones((8, 300), dtype="float32"))
            faiss.write_index(index, path)
            # FAISS accepts IO_FLAG_MMAP but loads this particular index type eagerly.
            with patch.object(faiss, "IO_FLAG_MMAP_IFC", faiss.IO_FLAG_MMAP):
                with self.assertRaisesRegex(RuntimeError, "not mapped read-only"):
                    mapped_flat_index(path)


if __name__ == "__main__":
    unittest.main()
