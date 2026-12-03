"""Run and print the stage-two SQL audit for cbir_faces."""

import sys

import mysql.connector

from src.config import load_config, project_path
from src.database import GROUP_DIMENSIONS, FeatureDB


def main() -> int:
    """Check completeness, raw vectors and geometry, and report allocated size."""
    config = load_config()
    try:
        with FeatureDB() as db:
            sets = db.run_sql_file(project_path(config["paths"]["verify_index_file"]))
    except (mysql.connector.Error, OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    counters = {}
    for columns, rows in sets:
        print(" | ".join(columns))
        for row in rows:
            print(" | ".join(map(str, row)))
        if len(rows) == 1 and len(columns) == 1:
            counters[columns[0]] = rows[0][0]
    counts = next(rows[0][0] for columns, rows in sets if columns[0] == "image_count")
    groups = next(rows for columns, rows in sets if "vector_count" in columns)
    expected = config["dataset"]["image_count"]
    expected_groups = {
        (group, expected, dim, dim, expected * dim * 4)
        for group, dim in GROUP_DIMENSIONS.items()
    }
    valid = counts == expected and set(groups) == expected_groups and all(
        counters[key] == 0 for key in ("invalid_image_groups", "nonfinite_float32", "invalid_geometry_rows")
    )
    return int(not valid)


if __name__ == "__main__":
    raise SystemExit(main())
