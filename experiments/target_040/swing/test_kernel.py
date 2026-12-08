"""Check exact co-buyer intersections and the heavy-pair sampling expansion."""
import tempfile
from pathlib import Path
import unittest

import numpy as np

from .measure import kernel


class SwingKernelTest(unittest.TestCase):
    def test_unequal_user_overlap_and_repeated_anchors(self):
        def run(postings, candidates, anchors):
            with tempfile.TemporaryDirectory() as folder:
                lib = kernel(Path(folder))
                ptr = np.array([0, *np.cumsum([len(x) for x in postings])], dtype="u4")
                # Include non-zero time bits. User identity occupies only the lower 22.
                posts = np.array([u | (3 << 22) for row in postings for u in row], dtype="u4")
                buyer_ptr = np.zeros((1 << 22) + 1, "u4")
                items = np.zeros(len(posts), "u4")
                lib.reverse_index(ptr, posts, len(postings)-1, buyer_ptr, items)
                self.assertEqual(buyer_ptr[-1], len(posts))
                hist = np.zeros((1, 64), "i4")
                hist[0, :len(anchors)] = anchors
                rows = np.array(candidates, "i4")
                out = np.zeros((len(rows), 8), "f4")
                count = np.zeros(2, "u8")
                lib.lookup_swing(ptr, posts, len(postings)-1, buyer_ptr, items, 1,
                                 np.array([0, len(rows)], "i4"), rows, hist, out, count)
                return out, count

        # For the pair (item 1, item 2), users 1/2 have three common items.
        # User pairs 1/3 and 2/3 share only items 1 and 2.
        out, count = run([[], [1,2,3], [1,2,3], [1,2]], [2,1,99], [1,1])
        weight = 1/4 + 2/3
        expected = [*np.log1p([3,3,3,3,1,weight,weight]), weight/3]
        np.testing.assert_allclose(out[0], expected, atol=1e-7)
        np.testing.assert_array_equal(out[1:], 0)
        np.testing.assert_array_equal(count, [1, 0])

        # Every pair of 40 buyers has the same overlap. Expanding a sampled
        # sum to the full pair count must therefore match the exact answer.
        crowd = list(range(1, 41))
        out, count = run([[], crowd, crowd], [2], [1])
        pairs = 40 * 39 // 2
        np.testing.assert_allclose(out[0, 5:], [np.log1p(pairs/3), np.log1p(pairs/3), 1/3])
        np.testing.assert_array_equal(count, [1, 1])


if __name__ == "__main__":
    unittest.main()
