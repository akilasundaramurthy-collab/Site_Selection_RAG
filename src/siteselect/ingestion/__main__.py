"""Default to a read-only local inventory."""
import argparse
from collections import Counter

from .build import build, save
from .corpus import load_release


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Save both local snapshots")
    args = parser.parse_args()
    sources = load_release()
    print(len(sources), "released documents,", sum(len(s.sections) for s in sources), "sections")
    for strategy in ("section", "fixed"):
        corpus = build(sources, strategy)
        lengths = corpus.manifest["lengths"]
        coverage = Counter(s["coverage"] for d in corpus.documents for s in d.metadata["spans"])
        print(strategy, len(lengths), "chunks,", min(lengths), "to", max(lengths),
              "characters,", corpus.bm25.corpus_size, "BM25 rows")
        print("Section intersections", dict(coverage))
        print("Fingerprint", corpus.manifest["fingerprint"])
        if args.write:
            print(save(corpus))


if __name__ == "__main__":
    main()
