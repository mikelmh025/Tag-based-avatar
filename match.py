"""Retrieve avatar hairstyles by the weighted distance in NeSy 2025, Appendix A."""
import argparse
import csv
from pathlib import Path

# Number of options, weight, ordered attribute
SCHEMA = {
    "top_length": (6, 2.25, True), "top_direction": (8, 2., False),
    "top_curly": (4, 1., True), "side_length": (5, 2.25, True),
    "side_curly": (4, 1., True), "braid_tf": (2, 5., False),
    "braid_count": (4, 2., False), "braid_position": (3, 1., False),
    "braid_type": (5, 1., False),
}


def validate(tags):
    if len(tags) != len(SCHEMA):
        raise ValueError("Expected nine tags in catalog order")
    for value, (name, (n, _, ordered)) in zip(tags, SCHEMA.items()):
        if not 0 <= value <= n-1 or (not ordered and int(value) != value):
            raise ValueError(f"{name} is outside its domain")
    return tags


def contributions(query, candidate):
    return {key: w * (abs(a-b)/(n-1) if ordered else float(a != b))
            for (key, (n, w, ordered)), a, b in zip(SCHEMA.items(), validate(query), validate(candidate))}


def catalog(path=Path(__file__).with_name("catalog.csv")):
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            yield row["collection"], int(row["item"]), validate([int(row[k]) for k in SCHEMA])


def rank(query, rows, k=5):
    if k < 1:
        raise ValueError("k must be positive")
    results = []
    for group, item, tags in rows:
        terms = contributions(query, tags)
        results.append((sum(terms.values()), group, item, terms))
    return sorted(results, key=lambda r: r[:3])[:k]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs=9, type=float, help=", ".join(SCHEMA))
    parser.add_argument("--collection", choices=sorted({g for g, _, _ in catalog()}))
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args()
    rows = (r for r in catalog() if not args.collection or r[0] == args.collection)
    for distance, group, item, terms in rank(args.tags, rows, args.k):
        why = ", ".join(f"{key} +{v:.3f}" for key, v in terms.items() if v)
        print(f"{distance:.3f}  {group}/{item}  {why or 'exact tag match'}")
