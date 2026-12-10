"""One deterministic constructed-data template in the optional Mimesis runtime.

This module imports no Studio server/model dependencies. Its private oracle is
returned to the validator and never included among model-visible feature values.
"""

from collections import Counter
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import random
import sys

TEMPLATE = "product-identity-v1"
MIMESIS_VERSION = "22.2.0"
SPLITS = ("train", "valid", "test")
FIELDS = ("title", "brand", "model", "color", "capacity", "price")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def stream(seed, name):
    return random.Random(int(digest([seed, name]), 16))


def runtime():
    installed = version("mimesis")
    if installed != MIMESIS_VERSION or sys.version_info[:2] != (3, 12):
        raise ValueError("Generation requires Python 3.12 and the exact Mimesis lock.")
    return {"library": "mimesis", "version": installed, "license": "MIT",
            "python": platform.python_version(), "locale": "en",
            "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "provider_methods": ["Text.word"], "reference_time": None}


def _split_entities(indices, seed, name):
    indices = list(indices)
    stream(seed, "partition:" + name).shuffle(indices)
    boundaries = (round(len(indices) * .6), round(len(indices) * .8))
    return {item: "train" if i < boundaries[0] else "valid" if i < boundaries[1] else "test"
            for i, item in enumerate(indices)}


def generate(spec, *, max_entities=200):
    """Build compact oracle data; the server separately validates public bounds."""
    from mimesis import Text
    from mimesis.locales import Locale

    identity = runtime()
    n, seed = spec["entity_count"], spec["seed"]
    if (spec.get("template_id") != TEMPLATE or type(n) is not int or not 20 <= n <= max_entities
            or type(seed) is not int or not 0 <= seed <= 2147483647
            or spec.get("label_policy") not in ("preserves", "invalidates")):
        raise ValueError("Unsupported generation specification.")
    for field, maximum in (("missing_brand_rate", 1), ("format_variation", 1), ("typo_rate", .5)):
        value = spec[field]
        if type(value) not in (int, float) or not 0 <= value <= maximum:
            raise ValueError("Generation controls are outside the reviewed bounds.")
    family_id = digest({"template": TEMPLATE, "runtime": identity, "seed": seed, "entity_count": n})
    provider = Text(Locale.EN, seed=int(digest([seed, "brand-provider"]), 16))
    brands = [provider.word().title() for _ in range(8)]
    r = stream(seed, "entities")
    attrs = []
    for i in range(n):
        if i % 3 == 0:
            category = r.choice(["Wireless Mouse", "Portable Speaker", "Desk Lamp", "Travel Charger"])
            base = {"category": category, "brand": r.choice(brands),
                    "model": r.choice(["Nova", "Core", "Pulse", "Edge"]) + " " + str(r.choice([100, 200, 300])),
                    "color": r.choice(["black", "white", "blue", "silver"]),
                    "capacity": r.choice([8, 16, 32]), "price": r.choice([1995, 2495, 2995, 3495])}
        item = dict(base)
        if i % 3 and (i // 3) % 11:
            item["capacity"] = [8, 16, 32][i % 3]
        attrs.append(item)
    unmatched = max(2, n // 10)
    common = list(range(n - 2 * unmatched))
    left_only = list(range(n - 2 * unmatched, n - unmatched))
    right_only = list(range(n - unmatched, n))
    partitions = {}
    for name, indices in (("common", common), ("left-only", left_only), ("right-only", right_only)):
        partitions.update(_split_entities(indices, seed, name))
    record_entities, entities, rows = {}, {}, {"A": [], "B": []}
    for side, indices in (("A", common + left_only), ("B", common + right_only)):
        for i in indices:
            # Separate keyed streams make source IDs unrelated to each other,
            # entity indices, values, and row order. Controls do not change IDs.
            rid = digest([seed, "record-id", side, i])[:24]
            entity = digest([family_id, "private-entity", i])
            record_entities[f"{side}_{rid}"] = entity
            entities[entity] = partitions[i]
            item = attrs[i]
            values = {"title": f"{item['brand']} {item['model']} {item['category']}",
                      "brand": item["brand"], "model": item["model"], "color": item["color"],
                      "capacity": f"{item['capacity']} units", "price": f"USD {item['price'] / 100:.2f}"}
            if side == "B":
                if stream(seed, f"missing:{i}").random() < spec["missing_brand_rate"]:
                    values["brand"] = ""
                    values["title"] = f"{item['model']} {item['category']}"
                if stream(seed, f"format:{i}").random() < spec["format_variation"]:
                    values["title"] = values["title"].replace("Wireless", "Cordless").upper()
                    values["model"] = values["model"].replace(" ", "-").lower()
                    values["capacity"] = f"pack of {item['capacity']}"
                    values["price"] = f"${item['price'] / 100:.2f}"
                if stream(seed, f"typo:{i}").random() < spec["typo_rate"]:
                    text = values["title"]
                    position = stream(seed, f"typo-position:{i}").randrange(1, len(text) - 1)
                    values["title"] = text[:position] + text[position + 1] + text[position] + text[position + 2:]
            rows[side].append({"id": rid, "partition": partitions[i], "values": values})
        stream(seed, "row-order:" + side).shuffle(rows[side])
    base_case_ids = {split: [f"A_{row['id']}" for row in rows["A"] if row["partition"] == split] for split in SPLITS}
    right_entities = {record_entities[f"B_{row['id']}"] for row in rows["B"]}
    unmatched_ids = {split: [rid for rid in ids if record_entities[rid] not in right_entities]
                     for split, ids in base_case_ids.items()}
    if spec["label_policy"] == "invalidates":
        # A deliberately unsupported correspondence transformation. Preserved
        # base IDs do not authorize carrying the base identity labels forward.
        for split in SPLITS:
            selected = [row for row in rows["B"] if row["partition"] == split]
            values = [row["values"] for row in selected]
            for index, row in enumerate(selected):
                row["values"] = values[(index + 1) % len(values)]
    visible = [row["values"] for side in rows.values() for row in side]
    duplicates = Counter(digest(value) for value in visible)
    return {"spec": spec, "runtime": identity, "family_id": family_id, "rows": rows,
            "oracle": {"id": "latent-entity-equality-v1", "record_entities": record_entities,
                       "entity_partitions": entities, "labels_valid": spec["label_policy"] == "preserves"},
            "base_case_ids": base_case_ids, "unmatched_case_ids": unmatched_ids,
            "difficulty": {"duplicate_visible_records": sum(count - 1 for count in duplicates.values() if count > 1),
                           "shared_brand_count": len(set(brands)), "near_match_group_size": 3,
                           "ambiguity_policy": "Distinct entities may have indistinguishable visible attributes; identity is latent, not inferred from a unique field."}}


def relational_witness(seed):
    """A small independent S1 FK/invariance witness, not a product task adapter."""
    from mimesis import SchemaBuilder
    from mimesis.locales import Locale
    sb = SchemaBuilder(Locale.EN, seed=seed)
    parent = sb.schema("products", {"id": sb.f("increment", accumulator="product"), "name": sb.f("word")})
    sb.schema("offers", {"id": sb.f("increment", accumulator="offer"), "product_id": sb.ref(parent).id})
    data = sb.create(products=12, offers=36)
    ids = {row["id"] for row in data["products"]}
    associations = sorted((row["id"], row["product_id"]) for row in data["offers"])
    permuted = list(reversed(data["offers"]))
    changed = [dict(row) for row in data["offers"]]
    changed[0]["product_id"] = changed[0]["product_id"] % len(ids) + 1
    return {"data_hash": digest(data), "foreign_keys_valid": all(row["product_id"] in ids for row in data["offers"]),
            "row_permutation_preserves_associations": associations == sorted((r["id"], r["product_id"]) for r in permuted),
            "reassignment_changes_associations": associations != sorted((r["id"], r["product_id"]) for r in changed)}


if __name__ == "__main__":
    try:
        if sys.argv[1:] == ["--probe"]:
            result = runtime()
        else:
            content = sys.stdin.buffer.read(16385)
            if len(content) > 16384:
                raise ValueError("Generation input exceeds its bound.")
            spec = json.loads(content)
            result = generate(spec, max_entities=1000 if sys.argv[1:] == ["--spike"] else 200)
        output = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        if len(output.encode()) > 4_000_000:
            raise ValueError("Generation output exceeds its bound.")
        print(output)
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)
