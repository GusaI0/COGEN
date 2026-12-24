import argparse
import json
import math
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create the MMLU-Pro topology-search train file and benchmark val subset. "
            "By default this reproduces datasets/splits/b4_i10/mmlu_pro_*.jsonl."
        )
    )
    parser.add_argument(
        "--train-source",
        type=Path,
        default=REPO_ROOT / "datasets/MMLU-Pro/data/validation.jsonl",
        help="Source JSONL copied verbatim to mmlu_pro_train.jsonl.",
    )
    parser.add_argument(
        "--val-source",
        type=Path,
        default=REPO_ROOT / "datasets/MMLU-Pro/data/test.jsonl",
        help="Source JSONL sampled to create mmlu_pro_val.jsonl.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "datasets/splits/b4_i10",
        help="Directory for split files.",
    )
    parser.add_argument("--seed", type=int, default=888)
    parser.add_argument("--val-size", type=int, default=160)
    parser.add_argument(
        "--category-field",
        default="category",
        help="JSON field used for stratification.",
    )
    parser.add_argument(
        "--update-readme",
        action="store_true",
        help="Update output-dir/README.md MMLU-Pro notes for the generated split.",
    )
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        record_idx = 0
        for physical_line_idx, line in enumerate(handle):
            if not line.strip():
                continue
            record = json.loads(line)
            records.append(
                {
                    "source_record_idx": record_idx,
                    "source_physical_line_idx": physical_line_idx,
                    "record": record,
                    "line": line if line.endswith("\n") else line + "\n",
                }
            )
            record_idx += 1
    if not records:
        raise ValueError(f"No JSONL records found in {path}")
    return records


def category_counts(records: list[dict[str, Any]], category_field: str) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for item in records:
        category = item["record"].get(category_field)
        if not category:
            raise ValueError(
                f"Record {item['source_record_idx']} is missing {category_field!r}"
            )
        counter[str(category)] += 1
    return dict(sorted(counter.items()))


def allocate_proportional(
    counts: dict[str, int],
    target_total: int,
) -> dict[str, int]:
    if target_total <= 0:
        raise ValueError("--val-size must be positive")
    if target_total < len(counts):
        raise ValueError(
            f"--val-size={target_total} is smaller than the number of categories "
            f"({len(counts)}); cannot sample every category."
        )

    total = sum(counts.values())
    exact = {category: count * target_total / total for category, count in counts.items()}
    allocation = {category: math.floor(value) for category, value in exact.items()}
    for category in counts:
        allocation[category] = max(allocation[category], 1)

    remaining = target_total - sum(allocation.values())
    if remaining < 0:
        removable = sorted(
            counts,
            key=lambda category: (
                exact[category] - math.floor(exact[category]),
                counts[category],
                category,
            ),
        )
        index = 0
        while remaining < 0:
            category = removable[index % len(removable)]
            if allocation[category] > 1:
                allocation[category] -= 1
                remaining += 1
            index += 1
    elif remaining > 0:
        add_order = sorted(
            counts,
            key=lambda category: (
                exact[category] - math.floor(exact[category]),
                counts[category],
                category,
            ),
            reverse=True,
        )
        index = 0
        while remaining > 0:
            category = add_order[index % len(add_order)]
            if allocation[category] < counts[category]:
                allocation[category] += 1
                remaining -= 1
            index += 1

    if sum(allocation.values()) != target_total:
        raise RuntimeError(
            f"Allocation sums to {sum(allocation.values())}, expected {target_total}"
        )
    return dict(sorted(allocation.items()))


def stratified_sample(
    records: list[dict[str, Any]],
    allocation: dict[str, int],
    category_field: str,
    seed: int,
) -> list[dict[str, Any]]:
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in records:
        by_category[str(item["record"][category_field])].append(item)

    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for category in sorted(allocation):
        sample_count = allocation[category]
        available = by_category[category]
        if sample_count > len(available):
            raise ValueError(
                f"Cannot sample {sample_count} records from category {category!r}; "
                f"only {len(available)} available."
            )
        selected.extend(rng.sample(available, sample_count))
    rng.shuffle(selected)
    return selected


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for item in records:
            handle.write(item["line"])


def write_val_indices(
    path: Path,
    selected: list[dict[str, Any]],
    val_source: Path,
    category_field: str,
) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for val_idx, item in enumerate(selected):
            record = item["record"]
            payload = {
                "val_idx": val_idx,
                "source_file": display_path(val_source),
                "source_record_idx": item["source_record_idx"],
                "source_physical_line_idx": item["source_physical_line_idx"],
                "question_id": record.get("question_id"),
                "category": record.get(category_field),
                "src": record.get("src"),
            }
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def update_readme(
    readme_path: Path,
    train_count: int,
    val_count: int,
    train_source: Path,
    val_source: Path,
    allocation: dict[str, int],
    seed: int,
) -> None:
    if not readme_path.exists():
        return

    text = readme_path.read_text(encoding="utf-8")
    text = text.replace(
        "| MMLU-Pro | `mmlu_pro_train.jsonl` | `mmlu_pro_val.jsonl` | 70 | 160 |",
        (
            "| MMLU-Pro | `mmlu_pro_train.jsonl` | `mmlu_pro_val.jsonl` | "
            f"{train_count} | {val_count} |"
        ),
    )

    category_text = ", ".join(
        f"{category} {count}" for category, count in allocation.items()
    )
    train_note = (
        f"- MMLU-Pro train uses `{display_path(train_source)}` as the source. "
        f"`mmlu_pro_train.jsonl` is an exact copy of that source file and "
        f"contains {train_count} records."
    )
    val_note = (
        f"- MMLU-Pro val uses `{display_path(val_source)}` as the source. It is a "
        f"{val_count}-item proportional stratified random sample by `category`, "
        f"using seed `{seed}` and Hamilton/largest-remainder allocation. "
        f"Category counts are: {category_text}."
    )

    lines = text.splitlines()
    output: list[str] = []
    skip_next = False
    saw_train_note = False
    saw_val_note = False
    for line in lines:
        if line.startswith("- MMLU-Pro train uses "):
            output.append(train_note)
            saw_train_note = True
            skip_next = False
            continue
        if line.startswith("- MMLU-Pro val uses "):
            output.append(val_note)
            saw_val_note = True
            skip_next = False
            continue
        if line.startswith("- Because `mmlu_pro_train.jsonl` is the complete source test split"):
            skip_next = False
            continue
        if skip_next:
            skip_next = False
            continue
        output.append(line)

    if not saw_train_note:
        output.append(train_note)
    if not saw_val_note:
        output.append(val_note)

    readme_path.write_text("\n".join(output) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    train_source = resolve_path(args.train_source)
    val_source = resolve_path(args.val_source)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_path = output_dir / "mmlu_pro_train.jsonl"
    val_path = output_dir / "mmlu_pro_val.jsonl"
    indices_path = output_dir / "mmlu_pro_val_indices.jsonl"
    metadata_path = output_dir / "mmlu_pro_split_metadata.json"

    train_records = load_jsonl_records(train_source)
    val_records = load_jsonl_records(val_source)
    val_source_counts = category_counts(val_records, args.category_field)
    allocation = allocate_proportional(val_source_counts, args.val_size)
    selected_val = stratified_sample(
        val_records,
        allocation,
        args.category_field,
        args.seed,
    )

    shutil.copyfile(train_source, train_path)
    write_jsonl(val_path, selected_val)
    write_val_indices(indices_path, selected_val, val_source, args.category_field)

    train_counts = category_counts(train_records, args.category_field)
    val_counts = category_counts(selected_val, args.category_field)
    metadata = {
        "allocation": allocation,
        "category_field": args.category_field,
        "index_note": (
            "source_record_idx is the zero-based JSONL record index. "
            "source_physical_line_idx is the zero-based LF-delimited line index "
            "from normal file iteration."
        ),
        "sampling": (
            "proportional stratified random sampling by MMLU-Pro category; "
            "Hamilton largest-remainder allocation; random.Random(seed).sample "
            "within category; final selected records shuffled with the same RNG"
        ),
        "seed": args.seed,
        "target_val_total": args.val_size,
        "train_category_counts": train_counts,
        "train_count": len(train_records),
        "train_file": display_path(train_path),
        "train_policy": (
            f"mmlu_pro_train.jsonl is an exact copy of {display_path(train_source)} and is "
            "intended for topology search/training."
        ),
        "train_source_file": display_path(train_source),
        "val_category_counts": val_counts,
        "val_count": len(selected_val),
        "val_file": display_path(val_path),
        "val_indices_file": display_path(indices_path),
        "val_source_category_counts": val_source_counts,
        "val_source_count": len(val_records),
        "val_source_file": display_path(val_source),
    }
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")

    if args.update_readme:
        update_readme(
            output_dir / "README.md",
            train_count=len(train_records),
            val_count=len(selected_val),
            train_source=train_source,
            val_source=val_source,
            allocation=allocation,
            seed=args.seed,
        )

    print(f"train: {train_path} ({len(train_records)})")
    print(f"val: {val_path} ({len(selected_val)})")
    print(f"indices: {indices_path}")
    print(f"metadata: {metadata_path}")
    print("val allocation:")
    for category, count in allocation.items():
        print(f"  {category}: {count}")


if __name__ == "__main__":
    main()
