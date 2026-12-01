from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd


def select_source_windows(
    data: pd.DataFrame,
    *,
    limits_by_split: dict[str, int | None] | None = None,
    offsets_by_split: dict[str, int] | None = None,
    limit_per_group: int | None = None,
) -> pd.DataFrame:
    """Select deterministic per-language/split windows from normalized sources."""
    limits = dict(limits_by_split or {})
    offsets = {str(key): int(value) for key, value in (offsets_by_split or {}).items()}
    if limits or any(offsets.values()):
        pieces: list[pd.DataFrame] = []
        for (language, split), frame in data.groupby(
            ["language", "split"], sort=False, group_keys=False
        ):
            split_name = str(split)
            offset = int(offsets.get(split_name, 0))
            limit = limits.get(split_name)
            if offset < 0:
                raise ValueError(f"Negative source offset for {language}/{split_name}: {offset}")
            if limit is not None and int(limit) < 0:
                raise ValueError(f"Negative source limit for {language}/{split_name}: {limit}")
            order_columns = ["split_selection_rank", "global_id"] if "split_selection_rank" in frame.columns else ["global_id"]
            ordered = frame.sort_values(order_columns, kind="mergesort")
            selected = ordered.iloc[offset:] if limit is None else ordered.iloc[offset : offset + int(limit)]
            if limit is not None and len(selected) != int(limit):
                raise ValueError(
                    f"Insufficient rows for {language}/{split_name}: requested offset={offset}, "
                    f"limit={limit}, available={len(frame)}"
                )
            pieces.append(selected)
        return pd.concat(pieces, ignore_index=True) if pieces else data.iloc[0:0].copy()
    if limit_per_group is not None:
        if int(limit_per_group) < 0:
            raise ValueError("limit_per_group must be non-negative")
        return (
            data.groupby(["language", "split"], group_keys=False, sort=False)
            .head(int(limit_per_group))
            .reset_index(drop=True)
        )
    return data.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Combine normalized language/split parquet files without breaking source metadata."
    )
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit-per-group", type=int, default=None)
    parser.add_argument("--limit-calibration-per-language", type=int, default=None)
    parser.add_argument("--limit-test-per-language", type=int, default=None)
    parser.add_argument("--offset-calibration-per-language", type=int, default=0)
    parser.add_argument("--offset-test-per-language", type=int, default=0)
    args = parser.parse_args()

    frames = [pd.read_parquet(path) for path in args.inputs]
    data = pd.concat(frames, ignore_index=True)
    required = {"global_id", "content", "language", "split"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing source columns: {sorted(missing)}")
    if data.duplicated(["language", "global_id"]).any():
        duplicates = data.loc[
            data.duplicated(["language", "global_id"], keep=False),
            ["language", "global_id"],
        ]
        raise ValueError(f"Duplicate source IDs detected:\n{duplicates.head()}")

    data = select_source_windows(
        data,
        limits_by_split={
            "calibration": args.limit_calibration_per_language,
            "test": args.limit_test_per_language,
        },
        offsets_by_split={
            "calibration": args.offset_calibration_per_language,
            "test": args.offset_test_per_language,
        },
        limit_per_group=args.limit_per_group,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    data.to_parquet(temporary, index=False)
    temporary.replace(output)
    print(
        f"saved={output} rows={len(data)} "
        f"groups={data.groupby(['language','split']).ngroups}"
    )


if __name__ == "__main__":
    main()
