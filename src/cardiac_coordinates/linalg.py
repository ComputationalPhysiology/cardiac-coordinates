"""Linear-algebra backend: PETSc when petsc4py is available, else a direct solve.

DOLFINx on Windows (and any build without PETSc) has no petsc4py. There the linear systems are
assembled into `dolfinx.la.MatrixCSR` and solved directly:

- in parallel with SuperLU_DIST when DOLFINx was built with it (distributed, like MUMPS under
  PETSc);
- otherwise with scipy's SuperLU, the system gathered on rank 0 (correct under MPI, but serial).

Serial runs use scipy even when SuperLU_DIST is available. It is the same algorithm, and
DOLFINx 0.11.0 does not free the SuperLU_DIST factors (about 100 MB per solve on a 30k-vertex
mesh; fixed upstream in FEniCS/dolfinx#4258).

The backend is chosen once, at import: ``petsc`` if ``dolfinx.has_petsc4py``, else
``superlu_dist`` if available, else ``scipy``. The environment variable
``CARDIAC_COORDINATES_SOLVER`` (``petsc``, ``superlu_dist`` or ``scipy``) overrides the choice
(e.g. to test the fallback where PETSc is installed); ``superlu_dist`` set there is used for
serial solves too.

Without PETSc, PETSc options are ignored (with a warning) and every solve is direct. The PETSc
defaults are CG + GAMG to a relative tolerance of 1e-10, or MUMPS LU, so the results agree with
the PETSc backend to that tolerance.
"""

from __future__ import annotations

import importlib
import logging
import os
import warnings
from collections.abc import Sequence
from typing import Any

from mpi4py import MPI

import dolfinx
import numpy as np
import scipy.sparse
import scipy.sparse.linalg

__all__ = [
    "BACKEND",
    "BACKENDS",
    "HAS_PETSC",
    "SolveError",
    "direct_solve",
    "gather_csr",
    "gather_owned",
    "ignore_petsc_options",
    "scatter_owned",
    "splu",
]

logger = logging.getLogger("cardiac_coordinates")

BACKENDS = ("petsc", "superlu_dist", "scipy")
_ENV = "CARDIAC_COORDINATES_SOLVER"


class SolveError(RuntimeError):
    """A linear solve failed. Raised on every rank (with PETSc the KSP convergence reason is the
    same on all of them)."""


def _has_petsc4py() -> bool:
    if not dolfinx.has_petsc4py:
        return False
    try:
        importlib.import_module("petsc4py")
        importlib.import_module("dolfinx.fem.petsc")
    except ImportError:
        return False
    return True


def _has_superlu_dist() -> bool:
    if not getattr(dolfinx, "has_superlu_dist", False):
        return False
    try:  # the Python module is DOLFINx 0.11 and later
        importlib.import_module("dolfinx.la.superlu_dist")
    except (ImportError, RuntimeError):
        return False
    return True


def _select_backend() -> tuple[str, bool]:
    """(backend, requested through the environment variable)."""
    available = {"petsc": _has_petsc4py(), "superlu_dist": _has_superlu_dist(), "scipy": True}
    requested = os.environ.get(_ENV, "").strip().lower()
    if requested:
        if requested not in BACKENDS:
            raise ValueError(f"{_ENV}={requested!r}: expected one of {', '.join(BACKENDS)}")
        if not available[requested]:
            raise RuntimeError(f"{_ENV}={requested!r}, but it is not available in this DOLFINx")
        return requested, True
    return next(name for name in BACKENDS if available[name]), False


#: the linear-algebra backend in use: ``petsc``, ``superlu_dist`` or ``scipy``
BACKEND, _REQUESTED = _select_backend()
#: True when the PETSc backend is in use
HAS_PETSC: bool = BACKEND == "petsc"

_warned = False


def ignore_petsc_options(petsc_options: dict | None) -> None:
    """Warn (once per process) that ``petsc_options`` given by the caller are ignored because
    PETSc is not in use. No-op for None or with the PETSc backend."""
    global _warned
    if HAS_PETSC or petsc_options is None or _warned:
        return
    _warned = True
    warnings.warn(
        f"PETSc options are ignored: petsc4py is not available, every solve is direct ({BACKEND}).",
        stacklevel=3,
    )


def splu(A: scipy.sparse.spmatrix) -> Any:
    """scipy's SuperLU factorisation of a structurally symmetric ``A`` (symmetric mode with a
    minimum-degree ordering of A'+A: about 1.6 times faster than the default on P1 Laplacians).
    Raises RuntimeError when ``A`` is singular."""
    return scipy.sparse.linalg.splu(
        scipy.sparse.csc_matrix(A), permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True}
    )


def gather_csr(A: dolfinx.la.MatrixCSR, root: int = 0) -> scipy.sparse.csr_matrix | None:
    """The global matrix of an assembled (scatter-reversed) ``A`` as a scipy CSR matrix on
    ``root`` (rows and columns in global dof numbering), None elsewhere. Collective."""
    rmap, cmap = A.index_map(0), A.index_map(1)
    local = A.to_scipy(ghosted=False).tocoo()
    cols = cmap.local_to_global(local.col.astype(np.int32))
    rows = local.row.astype(np.int64) + rmap.local_range[0]
    parts = rmap.comm.gather((rows, cols, local.data), root=root)
    if parts is None:
        return None
    r, c, v = (np.concatenate(x) for x in zip(*parts))
    return scipy.sparse.csr_matrix((v, (r, c)), shape=(rmap.size_global, cmap.size_global))


def gather_owned(comm: MPI.Comm, owned: np.ndarray, root: int = 0) -> np.ndarray | None:
    """The owned values of all ranks, in rank order (the global dof order), on ``root``."""
    parts = comm.gather(np.asarray(owned), root=root)
    return None if parts is None else np.concatenate(parts)


def scatter_owned(comm: MPI.Comm, values: np.ndarray | None, n_owned: int, root: int = 0):
    """Inverse of `gather_owned`: each rank's slice of the global ``values`` given on ``root``."""
    sizes = comm.gather(n_owned, root=root)
    chunks = None
    if comm.rank == root:
        assert values is not None and sizes is not None
        chunks = np.split(np.asarray(values), np.cumsum(sizes)[:-1])
    return comm.scatter(chunks, root=root)


def _scipy_solve(
    comm: MPI.Comm, A: dolfinx.la.MatrixCSR, b: np.ndarray, n_owned: int, name: str
) -> np.ndarray:
    """``A x = b`` gathered on rank 0 (scipy SuperLU); the owned part of ``x`` on every rank."""
    Ag = gather_csr(A)
    bg = gather_owned(comm, b[:n_owned])
    x = None
    error = None
    if comm.rank == 0:
        try:
            x = splu(Ag).solve(bg)
            if not np.all(np.isfinite(x)):
                error = "non-finite solution"
        except RuntimeError as err:  # e.g. "Factor is exactly singular"
            error = str(err)
    error = comm.bcast(error, root=0)
    if error is not None:
        raise SolveError(f"solve {name} failed (scipy SuperLU: {error})")
    return scatter_owned(comm, x, n_owned)


def _direct_backend(comm: MPI.Comm) -> str:
    """The direct solver for a system on ``comm`` (see the module docstring)."""
    if BACKEND == "superlu_dist" and (_REQUESTED or comm.size > 1):
        return "superlu_dist"
    if BACKEND == "petsc" and comm.size > 1 and _has_superlu_dist():
        return "superlu_dist"
    return "scipy"


def direct_solve(
    a: Any,
    L: Any,
    V: dolfinx.fem.FunctionSpace,
    bcs: Sequence[dolfinx.fem.DirichletBC],
    name: str = "solve",
    backend: str | None = None,
) -> dolfinx.fem.Function:
    """Assemble ``a == L`` with ``bcs`` into a `dolfinx.la.MatrixCSR` and solve it directly.
    The non-PETSc counterpart of ``dolfinx.fem.petsc.LinearProblem``. Raises `SolveError` on
    every rank on failure. Collective.

    ``backend`` is ``superlu_dist`` or ``scipy``. The default is SuperLU_DIST in parallel and
    scipy in serial (see the module docstring)."""
    comm = V.mesh.comm
    if backend is None:
        backend = _direct_backend(comm)
    if backend not in ("superlu_dist", "scipy"):
        raise ValueError(f"direct_solve: backend {backend!r}, expected superlu_dist or scipy")
    a_form, L_form = dolfinx.fem.form(a), dolfinx.fem.form(L)
    A = dolfinx.fem.assemble_matrix(a_form, bcs=list(bcs), diag=1.0)
    A.scatter_reverse()
    b = dolfinx.fem.assemble_vector(L_form)
    dolfinx.fem.apply_lifting(b.array, [a_form], [list(bcs)])
    b.scatter_reverse(dolfinx.la.InsertMode.add)
    for bc in bcs:
        bc.set(b.array)

    u = dolfinx.fem.Function(V)
    n_owned = V.dofmap.index_map.size_local * V.dofmap.index_map_bs
    if backend == "superlu_dist":
        from dolfinx.la.superlu_dist import superlu_dist_matrix, superlu_dist_solver

        solver = superlu_dist_solver(superlu_dist_matrix(A))
        info = solver.solve(b, u.x)
        # the return value of p*gssvx is the same on every rank; reduced to be sure
        if comm.allreduce(int(info != 0), op=MPI.MAX):
            raise SolveError(f"solve {name} failed (SuperLU_DIST info {info})")
        if not comm.allreduce(bool(np.all(np.isfinite(u.x.array[:n_owned]))), op=MPI.LAND):
            raise SolveError(f"solve {name} failed (SuperLU_DIST: non-finite solution)")
    else:
        u.x.array[:n_owned] = _scipy_solve(comm, A, b.array, n_owned, name)
    u.x.scatter_forward()
    return u
