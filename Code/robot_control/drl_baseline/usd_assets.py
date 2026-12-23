"""Fingerprint all file dependencies in the hospital USD dependency graph."""

import hashlib
import os
from pathlib import Path
from urllib.parse import urlsplit

from .evaluation_manifest import seal


def fingerprint(scene):
    """Run inside Kit so USD uses the same asset resolver as the simulator."""
    from pxr import Ar, Sdf, UsdUtils

    scene = Path(scene).resolve()
    # A scene layer can reference other layers and non-USD assets. Include both lists and refuse a
    # partial inventory.
    layers, assets, missing = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(scene)))
    if missing:
        raise RuntimeError(f"Unresolved USD dependencies: {sorted(map(str, missing))}")
    resolver = Ar.GetResolver()
    # Deduplicate files shared by many prims. Include the entry stage even when the resolver omits
    # it from the dependency list.
    paths = {layer.realPath for layer in layers} | {str(asset) for asset in assets} | {str(scene)}
    rows = []
    for path in sorted(paths):
        resolved = resolver.Resolve(path)
        if not resolved:
            raise RuntimeError(f"USD dependency cannot be resolved: {path}")
        if urlsplit(path).scheme:
            # Hash through the installed resolver, including dependencies on the NVIDIA asset service.
            asset = resolver.OpenAsset(resolved)
            if asset is None:
                raise RuntimeError(f"USD dependency cannot be opened: {path}")
            data = asset.GetBuffer()
            row = {"uri": path, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        else:
            local = Path(str(resolved))
            # Use paths relative to the scene to keep the digest stable across checkouts.
            with local.open("rb") as stream:
                sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
            row = {"uri": os.path.relpath(local, scene.parent), "bytes": local.stat().st_size,
                   "sha256": sha256}
        rows.append(row)
    # Sort by the stored URI so differences in resolver traversal order do not change the result.
    return seal({"schema": "drl_baseline.usd_assets/1", "assets": sorted(rows, key=lambda row: row["uri"])})
