"""Read the published operator contracts without loading MetalSci."""

import csv
from pathlib import Path

SCHEMA = Path(__file__).resolve().parents[2] / "schema/operators.csv"
# Native aggregate order, independent of CSV column order.
FIELDS = (
    "name",
    "opcode",
    "arity",
    "kind",
    "accumulation",
    "backend",
    "flags",
    "entry",
    "shape",
    "storage",
    "compute",
    "alias",
    "numerics",
)


def contracts(path=SCHEMA):
    names, keys = set(), set()
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if sorted(reader.fieldnames or []) != sorted(
            (*FIELDS, "extra_resident", "host")
        ):
            raise ValueError(f"invalid operator columns: {reader.fieldnames}")
        for row in reader:
            if (
                None in row
                or None in row.values()
                or not all(row[field] for field in FIELDS)
            ):
                raise ValueError(row)
            for field in ("opcode", "arity", "flags"):
                row[field] = int(row[field])
            row["resident"] = (
                row["backend"],
                *row.pop("extra_resident").split(),
            )
            row["host"] = tuple(row["host"].split())
            for routes in (row["resident"], row["host"]):
                if "auto" in routes or len(routes) != len(set(routes)):
                    raise ValueError(row)
            if (row["storage"], row["compute"], row["alias"]) != (
                "float32",
                "float32",
                "disjoint",
            ):
                raise ValueError(row)
            key = (row["entry"], row["opcode"], row["flags"])
            if (
                key in keys
                or row["name"] in names
                or row["arity"] not in (1, 2)
            ):
                raise ValueError(row)
            names.add(row["name"])
            keys.add(key)
            yield row
        if not names:
            raise ValueError("empty operator schema")
