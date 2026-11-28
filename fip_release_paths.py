"""Resolve archived FIP resources independently of checkout and data locations."""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path, PurePosixPath, PureWindowsPath

def code_root():
    """Root of this archived code snapshot; independent of the working directory."""
    return Path(__file__).resolve().parent

def release_root():
    """Legacy assembled workspace used by the historical analysis entrypoints."""
    return Path(os.environ.get("FIP_RELEASE_ROOT", code_root())).resolve()

def data_root():
    """Data may be extracted separately from the archived code."""
    return Path(os.environ.get("FIP_DATA_ROOT", release_root())).resolve()

def _relative(value):
    text = str(value).replace("\\", "/")
    path = PurePosixPath(text)
    if path.is_absolute() or PureWindowsPath(text).drive or ".." in path.parts:
        raise ValueError(f"Expected an archive-relative path: {value}")
    return path.as_posix()

def _inside(root, relative):
    path = (root / _relative(relative)).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Resource escapes configured root: {relative}")
    return path

def code_path(relative):
    key = _relative(relative)
    archive = _source_layout()
    if key in archive.get("files", {}):
        key = archive["files"][key]
    else:
        directories = archive.get("directories", {})
        matches = [old for old in directories if key == old or key.startswith(old + "/")]
        if matches:
            old = max(matches, key=len)
            key = directories[old] + key[len(old):]
    return _inside(code_root(), key)

def _source_layout():
    path = code_root() / "examples/fip/reproducibility/archive_paths.json"
    return _json(path) if path.is_file() else {}

@lru_cache(maxsize=16)
def _read_json(path, mtime_ns, size):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def _json(path):
    stat = path.stat()
    return _read_json(str(path), stat.st_mtime_ns, stat.st_size)

def data_path(relative):
    """Map an archive member to its extracted location, optionally through JSON.

    FIP_DATA_LAYOUT names a JSON object with archive-relative keys and values.
    Keys may identify files or directory prefixes; the longest component-prefix
    match wins. Values are relative to FIP_DATA_ROOT. All paths stay in that root.
    """
    key = _relative(relative)
    layout_file = os.environ.get("FIP_DATA_LAYOUT")
    if layout_file:
        raw = _json(Path(layout_file).resolve())
        if not isinstance(raw, dict):
            raise ValueError("FIP_DATA_LAYOUT must contain a JSON object")
        normalized = {}
        for source, target in raw.items():
            if not isinstance(target, str):
                raise ValueError("Layout paths must be strings")
            source, target = _relative(source), _relative(target)
            if source == "." or source in normalized:
                raise ValueError("Duplicate or empty layout source")
            normalized[source] = target
        matches = [source for source in normalized if key == source or key.startswith(source + "/")]
        if matches:
            source = max(matches, key=lambda s: len(PurePosixPath(s).parts))
            key = normalized[source] + key[len(source):]
    return _inside(data_root(), key)

def _data_manifest():
    explicit = os.environ.get("FIP_DATA_MANIFEST")
    if explicit:
        return _json(Path(explicit).resolve())
    for path in (data_root() / "FILE_MANIFEST.json", code_root() / "FILE_MANIFEST.json"):
        if path.is_file():
            return _json(path)
    return []

def _code_manifest():
    path = code_path("FIP_CODE_MANIFEST.json")
    return _json(path).get("files", {}) if path.is_file() else {}

def rebase_path(value):
    """Resolve a path stored in a released preprocessing or provenance record."""
    text = str(value).replace("\\", "/")
    path = Path(value)
    data_members = {row["path"] for row in _data_manifest() if row["archive"] != "FIP_code.zip"}
    data_members.add("examples/cpfem_fip_data/outputs/full_data_v5.pt")
    code_members = set(_code_manifest()) | set(_source_layout().get("files", {}))
    if path.is_absolute():
        resolved = path.resolve()
        for root in (data_root(), code_root()):
            if resolved.is_relative_to(root):
                relative = resolved.relative_to(root).as_posix()
                if relative in data_members:
                    return data_path(relative)
                if relative in code_members:
                    return code_path(relative)
                return resolved
    markers = {key.split("/")[0] for key in data_members | code_members}
    markers.update(key.split("/")[0] for key in _source_layout().get("directories", {}))
    parts = text.split("/")
    candidates = ["/".join(parts[i:]) for i in reversed(range(len(parts))) if parts[i] in markers]
    key = next((k for k in candidates if k in data_members or k in code_members), None)
    if key is None and candidates:
        key = candidates[0]
    if key is None:
        if path.is_absolute():
            return path.resolve()
        if PureWindowsPath(text).drive:
            raise ValueError(f"Unrecognized resource location: {value}")
        key = _relative(text)
    if key in data_members:
        return data_path(key)
    if key in code_members or code_path(key).is_file():
        return code_path(key)
    return data_path(key)

def stored_fingerprint(mapping, path):
    """Read a path-keyed digest after relocating the code or data."""
    path = rebase_path(path)
    matches = [value for key, value in mapping.items() if rebase_path(key) == path]
    if len(matches) != 1:
        raise KeyError(f"Expected one fingerprint for {path}; found {len(matches)}")
    return matches[0]

def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def _alias_matches(entry, actual, expected, source_field):
    aliases = entry.get("source_sha256_aliases", [])
    return entry.get("sha256") == actual and (
        entry.get(source_field) == expected or expected in aliases
    )

def matches_published_hash(path, expected):
    """Check bytes directly or a manifest binding original and published bytes.

    An alias is accepted only when the same entry also matches the actual file's
    digest. It does not disable integrity checking after relocation.
    """
    path = rebase_path(path)
    actual = _digest(path)
    if actual == expected:
        return True
    for relative, entry in _code_manifest().items():
        if _alias_matches(entry, actual, expected, "original_source_sha256") and code_path(relative) == path:
            return True
    for entry in _data_manifest():
        resolver = code_path if entry["archive"] == "FIP_code.zip" else data_path
        if _alias_matches(entry, actual, expected, "original_sha256") and resolver(entry["path"]) == path:
            return True
    return False
