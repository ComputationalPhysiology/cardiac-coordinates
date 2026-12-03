"""Compare `cardiac_coordinates.uvc.compute` with UVC fields published from the original KCL/CARP
pipeline: the Rodero et al. 2021 cohort of four-chamber meshes, and a check of the KCL patient mesh.

    python3 compare_published.py [--cases 05 12 18] [--cache DIR] [--kcl FILE] [--out FILE]

Not part of the test suite; run by hand (serial). Downloads at run time, nothing is redistributed.

**Rodero et al. 2021** (Zenodo record 4590294, "Virtual cohort of adult healthy four-chamber heart
meshes from CT images", version 1.0.0, doi:10.5281/zenodo.4590294; licence CC BY 4.0, as stated on
the record, 2026-12-02; cite Rodero C, Strocchi M, Marciniak M, et al., "Linking statistical shape
models and simulated function in the healthy adult human heart", PLoS Comput Biol 17(4):e1008851,
2021). Twenty meshes, one ``<case>.tar.gz`` each (54 to 103 MB, 1.6 GB in all), holding an ASCII
VTK file with element tags ``ID`` (1 LV myocardium, 2 RV myocardium, 3-6 atria, aorta and pulmonary
artery walls, 7 mitral, 8 tricuspid, 9 aortic, 10 pulmonary valve plane, 11-24 inlets) and point
data ``RHO``, ``PHI``, ``Z``, ``V`` on the ventricles (-10 elsewhere). Each archive is checked
against the record's size and MD5 before it is unpacked.

Our inputs are derived from their element tags only: the ventricles are the cells with ID 1 or 2.
A boundary facet of the ventricles is
- ``BASE`` if it touches a mitral (7) or tricuspid (8) valve-plane cell: their Z is 1 there and
  0.62 to 0.93 on the aortic and pulmonary valve planes, so their base is the MV and TV
  (the record says so);
- left unmarked (free in every solve) if it touches an aortic (9) or pulmonary (10) valve-plane
  cell: their ρ runs from 0 to 1 there;
- ``EPI`` if it touches any other tissue (an atrium, the aorta or the pulmonary artery, 3-6, and
  on some meshes an inlet border, 11-24; their ρ is 1 there) or is on the outer one of the
  remaining connected surfaces;
- ``LV_ENDO`` / ``RV_ENDO``: the other two connected surfaces, told apart by the tag of their
  cells (the LV endocardium is on ID 1 cells).
`compute` then runs with these markers and no valve markers, so without valve bridges (their Z is
at most 1: they have none). The apex is ours (Cobiveco's) in one run and theirs in a second run:
their Z is 0 on a transmural cluster of LV vertices, and the mean of its epicardial vertices is
given as ``apex``. Conventions mapped: their V (-1 LV, +1 RV per vertex) is our ν; their φ sign is
chosen per run as the one with the smaller median difference (reported); φ differences are wrapped
to [-π, π]. Statistics are |ours - theirs| per vertex (median, p95, p99) per ventricle (by their
V), on the vertices where ν and V agree.

**The KCL patient mesh** (``data/large/patients/4-mesh-uvc.vtk`` of the paper repository, P079,
point data COORDS_PHI/RHO/Z, element tags ID 1, 3, 4) is checked only: it has one endocardial and
one epicardial surface (67 cm^3), so it is an LV-only mesh, and its tags are tissue classes inside
the LV wall, not ventricles. BiV UVC does not apply; the script reports the surfaces it finds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import time
import urllib.request
from pathlib import Path

from mpi4py import MPI

import dolfinx
import numpy as np
from scipy.spatial import cKDTree

from cardiac_coordinates import uvc
from cardiac_coordinates.parallel import dof_coordinates

RECORD = "https://zenodo.org/api/records/4590294"
TAGS = {"LV_ENDO": 1, "RV_ENDO": 2, "EPI": 3, "BASE": 4, "AV_PV_FREE": 9}
#: tetrahedron faces by local vertex
_LOCAL = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])


def _stats(d: np.ndarray) -> dict[str, float | int]:
    d = np.abs(d[np.isfinite(d)])
    if d.size == 0:
        return {"n": 0}
    q = np.percentile(d, [50, 95, 99])
    return {"n": int(d.size), "median": float(q[0]), "p95": float(q[1]), "p99": float(q[2]),
            "max": float(d.max()), "above_0.1": int(np.count_nonzero(d > 0.1))}  # fmt: skip


def _wrap(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2 * np.pi) - np.pi


# --- Rodero 2021 -------------------------------------------------------------------------------


def fetch(case: str, cache: Path) -> Path:
    """The case's VTK file, downloaded and unpacked into ``cache`` once (size and MD5 checked)."""
    folder = cache / case
    vtk = folder / f"{case}.vtk"
    if vtk.is_file():
        return vtk
    with urllib.request.urlopen(RECORD, timeout=60) as r:
        files = {f["key"]: f for f in json.load(r)["files"]}
    entry = files[f"{case}.tar.gz"]
    archive = cache / f"{case}.tar.gz"
    if not archive.is_file() or archive.stat().st_size != entry["size"]:
        print(f"downloading {case}.tar.gz ({entry['size'] / 1e6:.0f} MB)", flush=True)
        urllib.request.urlretrieve(entry["links"]["self"], archive)
    md5 = hashlib.md5(archive.read_bytes()).hexdigest()
    if f"md5:{md5}" != entry["checksum"]:
        raise ValueError(f"{archive}: MD5 {md5} is not the record's {entry['checksum']}")
    folder.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as t:
        t.extractall(folder, filter="data")
    if not vtk.is_file():
        raise ValueError(f"{archive} holds no {vtk.name}")
    return vtk


def ventricle_inputs(vtk: Path) -> dict:
    """The ventricles of a Rodero mesh and our markers derived from its element tags (see the
    module docstring), with their fields on the ventricles' vertices."""
    import pyvista as pv
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    m = pv.read(vtk)
    ID = np.asarray(m.cell_data["ID"])
    T = np.asarray(m.cells_dict[10], dtype=np.int64)
    vent = np.isin(ID, [1, 2])
    faces = np.sort(T[:, _LOCAL].reshape(-1, 3), axis=1)
    cell = np.repeat(np.arange(len(T)), 4)
    key, inv, cnt = np.unique(faces, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    order = np.argsort(inv, kind="stable")
    first = np.searchsorted(inv[order], np.arange(len(key)))
    c0 = cell[order][first]
    c1 = np.where(cnt == 2, cell[order][np.minimum(first + 1, len(cell) - 1)], -1)
    v0, v1 = vent[c0], (c1 >= 0) & vent[np.maximum(c1, 0)]
    on = v0 ^ v1  # facets of the ventricles' boundary
    own = np.where(v0, c0, c1)[on]  # the ventricle cell of each
    other = np.where(v0, c1, c0)[on]  # the other cell, -1 on the mesh boundary
    other_tag = np.where(other >= 0, ID[np.maximum(other, 0)], 0)
    F = key[on]
    label = np.zeros(len(F), dtype=np.int32)
    label[np.isin(other_tag, [7, 8])] = TAGS["BASE"]
    label[np.isin(other_tag, [9, 10])] = TAGS["AV_PV_FREE"]
    contact = (other_tag != 0) & ~np.isin(other_tag, [7, 8, 9, 10])
    label[contact] = TAGS["EPI"]
    free = other_tag == 0
    # connected surfaces of the free facets (sharing an edge)
    idx = np.flatnonzero(free)
    edges = np.sort(F[idx][:, [[0, 1], [1, 2], [0, 2]]].reshape(-1, 2), axis=1)
    ekey, einv = np.unique(edges, axis=0, return_inverse=True)
    einv = einv.ravel()
    fac = np.repeat(np.arange(idx.size), 3)
    A = sp.coo_matrix((np.ones(fac.size), (fac, einv)), shape=(idx.size, len(ekey))).tocsr()
    n, comp = connected_components(A @ A.T, directed=False)
    x = np.asarray(m.points, dtype=float)
    area = 0.5 * np.linalg.norm(np.cross(x[F[:, 1]] - x[F[:, 0]], x[F[:, 2]] - x[F[:, 0]]), axis=1)
    sizes = np.bincount(comp, weights=area[idx], minlength=n)
    big = np.argsort(sizes)[::-1]
    if n < 3 or sizes[big[2]] < 0.01 * sizes.sum():
        raise ValueError(f"expected three free surfaces (LV, RV endocardium, epicardium), got {n}")
    surf = {}
    for c in big[:3]:
        lv_share = np.mean(ID[own[idx[comp == c]]] == 1)
        surf[int(c)] = lv_share
    epi_c = int(big[0])  # the outer surface is the largest
    rest = [c for c in big[1:3]]
    lv_c = int(max(rest, key=lambda c: surf[int(c)]))
    rv_c = int(min(rest, key=lambda c: surf[int(c)]))
    label[idx[comp == epi_c]] = TAGS["EPI"]
    label[idx[comp == lv_c]] = TAGS["LV_ENDO"]
    label[idx[comp == rv_c]] = TAGS["RV_ENDO"]
    islands = np.isin(comp, big[3:])
    label[idx[islands]] = TAGS["EPI"]  # small free islands (none seen)
    # the ventricles' vertices, renumbered
    cells = T[vent]
    verts = np.unique(cells)
    new = np.full(len(x), -1, dtype=np.int64)
    new[verts] = np.arange(verts.size)
    fields = {k: np.asarray(m.point_data[f"{k}.dat"], dtype=float)[verts]
              for k in ("RHO", "PHI", "Z", "V")}  # fmt: skip
    return {
        "x": x[verts],
        "cells": new[cells],
        "facets": new[F],
        "labels": label,
        "fields": fields,
        "counts": {k: int(np.sum(label == v)) for k, v in TAGS.items()},
        "contact_tags": {int(t): int(n) for t, n in zip(*np.unique(other_tag, return_counts=True))},
        "lv_share": {"lv_endo": surf[lv_c], "rv_endo": surf[rv_c], "epi": surf[epi_c]},
        "islands": int(np.count_nonzero(islands)),
    }


def build_mesh(inp: dict, comm: MPI.Comm = MPI.COMM_SELF):
    """A dolfinx mesh and facet tags from `ventricle_inputs` (serial)."""
    import basix.ufl
    import ufl  # noqa: F401

    element = basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,))
    mesh = dolfinx.mesh.create_mesh(comm, inp["cells"], element, inp["x"])
    mesh.topology.create_connectivity(2, 3)
    entities, values = dolfinx.io.distribute_entity_data(
        mesh, 2, inp["facets"].astype(np.int64), inp["labels"].astype(np.int32)
    )
    adj = dolfinx.graph.adjacencylist(entities)
    ffun = dolfinx.mesh.meshtags_from_entities(mesh, 2, adj, values.astype(np.int32))
    markers = {k: (v, 2) for k, v in TAGS.items() if k != "AV_PV_FREE"}
    return mesh, ffun, markers


def compare(c, inp: dict) -> dict:
    """|ours - theirs| per field and ventricle (theirs: their V), with the φ sign chosen."""
    V = c.z.function_space
    d, idx = cKDTree(inp["x"]).query(dof_coordinates(V))
    if d.max() > 1e-9:
        raise ValueError("vertices do not match")
    theirs = {k: np.empty(idx.size) for k in inp["fields"]}
    for k, v in inp["fields"].items():
        theirs[k][:] = v[idx]
    ours = {k: getattr(c, k).x.array for k in ("z", "rho", "phi", "nu")}
    side = {"lv": theirs["V"] < 0, "rv": theirs["V"] > 0}
    out: dict = {"vertices": int(idx.size), "nu_disagree": int(np.sum(ours["nu"] != theirs["V"]))}
    out["nu_disagree_lv"] = int(np.sum(side["lv"] & (ours["nu"] > 0)))
    out["nu_disagree_rv"] = int(np.sum(side["rv"] & (ours["nu"] < 0)))
    both = ours["nu"] == theirs["V"]
    best = {}
    for s in (1.0, -1.0):
        best[s] = float(np.median(np.abs(_wrap(ours["phi"] - s * theirs["PHI"]))[both]))
    sign = 1.0 if best[1.0] <= best[-1.0] else -1.0
    out["phi_sign"] = sign
    out["phi_median_other_sign"] = best[-sign]
    for v, on in side.items():
        on = on & both
        out[v] = {
            "z": _stats(ours["z"][on] - theirs["Z"][on]),
            "rho": _stats(ours["rho"][on] - theirs["RHO"][on]),
            "phi": _stats(_wrap(ours["phi"][on] - sign * theirs["PHI"][on])),
            "signed_median": {
                "z": float(np.median(ours["z"][on] - theirs["Z"][on])),
                "rho": float(np.median(ours["rho"][on] - theirs["RHO"][on])),
                "phi": float(np.median(_wrap(ours["phi"][on] - sign * theirs["PHI"][on]))),
            },
            "z_corr": float(np.corrcoef(ours["z"][on], theirs["Z"][on])[0, 1]),
            "phi_range_ours": [float(ours["phi"][on].min()), float(ours["phi"][on].max())],
            "phi_range_theirs": [float(theirs["PHI"][on].min()), float(theirs["PHI"][on].max())],
        }
    return out


def run_case(case: str, cache: Path) -> dict:
    vtk = fetch(case, cache)
    t = time.perf_counter()
    inp = ventricle_inputs(vtk)
    mesh, ffun, markers = build_mesh(inp)
    h = float(
        np.mean(np.linalg.norm(inp["x"][inp["cells"][:, 0]] - inp["x"][inp["cells"][:, 1]], axis=1))
    )
    result = {"case": case, "h": h, "counts": inp["counts"], "lv_share": inp["lv_share"]}
    # their apex: Z = 0 on a transmural cluster of LV vertices (24 on case 18); its epicardial ones
    zero = inp["fields"]["Z"] <= inp["fields"]["Z"].min() + 1e-6
    epi = zero & (inp["fields"]["RHO"] >= 0.99)
    apex_theirs = inp["x"][epi if np.any(epi) else zero].mean(axis=0)
    result["their_apex_vertices"] = int(np.count_nonzero(zero))
    for name, apex in (("our_apex", None), ("their_apex", apex_theirs)):
        c = uvc.compute(mesh, ffun, markers, apex=apex)
        result[name] = compare(c, inp)
        keys = ("junction_split", "junction_fallback", "septum_method", "septum_fallback")
        result[name]["info"] = {k: c.info[k] for k in keys if k in c.info}
        result[name]["apex"] = [float(v) for v in c.apex]
    result["seconds"] = time.perf_counter() - t
    return result


# --- KCL patient mesh --------------------------------------------------------------------------


def check_kcl(path: Path) -> dict:
    """The surfaces of the KCL mesh by its ρ (0 endocardium, 1 epicardium) and Z (1 base)."""
    import pyvista as pv
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    m = pv.read(path)
    names = {k.rsplit("_", 1)[-1].split(".")[0]: k for k in m.point_data}  # PHI, RHO, Z
    rho = np.asarray(m.point_data[names["RHO"]], dtype=float)
    z = np.asarray(m.point_data[names["Z"]], dtype=float)
    surf = m.extract_surface(algorithm="dataset_surface", pass_pointid=True)
    F = surf.point_data["vtkOriginalPointIds"][surf.faces.reshape(-1, 4)[:, 1:]]
    out = {"points": int(m.n_points), "cells": int(m.n_cells), "volume_cm3": m.volume / 1e12,
           "tags": [int(t) for t in np.unique(m.cell_data["ID"])]}  # fmt: skip
    for name, mask in (
        ("endocardium", np.all(rho[F] <= 1e-4, 1)),
        ("epicardium", np.all(rho[F] >= 1 - 1e-4, 1)),
    ):
        mask &= ~np.all(z[F] >= 1 - 1e-4, 1)
        G = F[mask]
        edges = np.sort(G[:, [[0, 1], [1, 2], [0, 2]]].reshape(-1, 2), axis=1)
        _, einv = np.unique(edges, axis=0, return_inverse=True)
        fac = np.repeat(np.arange(len(G)), 3)
        A = sp.coo_matrix((np.ones(fac.size), (fac, einv.ravel()))).tocsr()
        out[f"{name}_surfaces"] = int(connected_components(A @ A.T, directed=False)[0])
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--cases", nargs="+", default=["05", "12", "18"])
    p.add_argument("--cache", type=Path, default=Path("rodero_cache"))
    p.add_argument("--kcl", type=Path, help="the KCL patient mesh (4-mesh-uvc.vtk)")
    p.add_argument("--out", type=Path, default=Path("published_comparison.json"))
    args = p.parse_args()
    if MPI.COMM_WORLD.size > 1:
        raise SystemExit("run serially")
    args.cache.mkdir(parents=True, exist_ok=True)
    results: dict = {"rodero": {}}
    if args.kcl is not None:
        results["kcl"] = check_kcl(args.kcl)
        print("KCL:", results["kcl"], flush=True)
    for case in args.cases:
        try:
            r = run_case(case, args.cache)
        except Exception as e:  # report and go on with the next case
            r = {"case": case, "error": f"{type(e).__name__}: {e}"}
        results["rodero"][case] = r
        print(json.dumps(r, indent=1), flush=True)
        args.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
