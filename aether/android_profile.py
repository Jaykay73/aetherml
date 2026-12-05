"""Manifest integrity parsing and content fingerprinting shared across Aether."""

import hashlib
import json
import math


BUNDLE_LIMIT = 128 * 1024 * 1024
MANIFEST_LIMIT = 1024 * 1024


def parse_manifest(data):
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON keys are not allowed in a bundle.")
            result[key] = value
        return result

    def reject_constant(_):
        raise ValueError("Bundle numbers must be finite.")

    manifest = json.loads(data, object_pairs_hook=unique_object, parse_constant=reject_constant)

    def check(value, depth):
        if isinstance(value, (list, dict)):
            if depth > 20:
                raise ValueError("The bundle manifest is nested too deeply.")
            for item in (value.values() if isinstance(value, dict) else value):
                check(item, depth + 1)
        elif isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Bundle numbers must be finite.")

    check(manifest, 1)
    return manifest


def content_fingerprint(manifest):
    canonical = dict(manifest)
    canonical.pop("compatibility", None)
    canonical["files"] = sorted(manifest["files"], key=lambda entry: entry["path"])
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()
