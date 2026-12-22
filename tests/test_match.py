import unittest
from match import rank, catalog, contributions, validate


class TestTags(unittest.TestCase):
    def test_catalog(self):
        rows = list(catalog())
        self.assertEqual(len(rows), 517)
        self.assertEqual(len({r[:2] for r in rows}), 517)
        self.assertEqual(rank(rows[0][2], rows)[0][0], 0)
        self.assertEqual(rank(rows[0][2], rows), rank(rows[0][2], reversed(rows)))

    def test_terms(self):
        d = contributions([0]*9, [2, 4, 0, 4, 0, 1, 0, 0, 0])
        self.assertEqual(sum(d.values()), 10.15)
        for bad in ([0]*8, [0, .5]+[0]*7, [6]+[0]*8):
            with self.assertRaises(ValueError):
                validate(bad)
