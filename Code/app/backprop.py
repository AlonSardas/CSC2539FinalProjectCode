import numpy as np
import torch

from neuralstitches.app.network_surface import predicted_positions
from neuralstitches.app.tracking import Deformation
from neuralstitches.network import DisplacementMLP


class PatternUpdate:
    """Sends every displacement field u backwards through the network, to a change dp of the stitch pattern.

    The network is a function f: pattern s -> surface; at the mesh parameters (x_i, y_i) it gives one displacement per vertex.
    For a small change, to first order,  du = J dp  with  J = d f / d s  (3n x number of stitches). The pattern change that
    produces the user's displacement u is therefore  dp = J^-1 u. J is not square and the network hardly reacts to some
    directions of the pattern (tiny singular values), so the inverse is the regularized least-squares one,
        dp = (J^T J + lambda I)^-1 J^T u,
    which is the pattern change whose first-order surface change is closest to u, with lambda keeping dp small along the
    directions the network does not respond to (for the trained network those are the in-plane displacements: it responds
    about 40 times less to the pattern in x and y than in z). The result is exact up to the linear assumption; `fit` says how
    much of the displacement the pattern can produce at all.

    J depends on the pattern (the network is non-linear in it), so every update linearizes at the current suggested pattern:
    J and P = (J^T J + lambda I)^-1 J^T are recomputed there (a few milliseconds: `DisplacementMLP.pattern_jacobian`), then
    dp = P u. This is a Gauss-Newton-like walk along the user's edits, so the suggested pattern depends on the path of the
    edits, not only on the total displacement. `total` is the sum of the steps and `suggested` the start pattern plus the
    total; a reset of the shape brings it back to the start pattern. Use it as a listener of a DeformationTracker.
    """

    def __init__(self, model: DisplacementMLP, parameters: np.ndarray, pattern: np.ndarray, regularization: float = 0.1):
        self.model, self.regularization = model, regularization
        self.parameters = np.asarray(parameters, dtype=float)
        self.start = np.array(pattern, dtype=float)
        self.shape = self.start.shape
        self.xy = torch.as_tensor(parameters, dtype=torch.float64)
        self.start_surface = predicted_positions(model, self.parameters, self.start)  # what the network gives for the start pattern
        self._back_to_start()
        self.listeners: list = []  # functions f(pattern_update), called after every field

    def _back_to_start(self) -> None:
        self.displacement = np.zeros((len(self.parameters), 3))  # the sum of the fields u since the start
        self.linear = np.zeros(self.displacement.size)  # the sum of the steps' first-order surface changes, J_k dp_k
        self.prediction = self.start_surface.copy()  # what the network gives for the suggested pattern
        self.last = np.zeros(self.shape)  # the change for the last field
        self.total = np.zeros(self.shape)  # the sum over all the fields since the start
        self._linearize()

    def _linearize(self) -> None:
        """J and P at the current suggested pattern. All in torch: numpy's BLAS right after torch's threads is ~20 times slower here."""
        s = torch.as_tensor(self.suggested, dtype=torch.float64).flatten()
        J = self.model.pattern_jacobian(self.xy, s).reshape(-1, s.numel())  # (3n, stitches)
        P = torch.linalg.solve(J.T @ J + self.regularization * torch.eye(s.numel(), dtype=J.dtype), J.T)  # (stitches, 3n)
        self.jacobian, self.pseudo_inverse = J.numpy(), P.numpy()

    @property
    def suggested(self) -> np.ndarray:
        """The pattern that gives the surface the user made, to first order: the start pattern plus the total change, (Ny, Nx)."""
        return self.start + self.total

    @property
    def fit(self) -> float | None:
        """How much of the user's displacement the suggested pattern produces, to first order: 1 - |sum_k J_k dp_k - u| / |u| (None before any change)."""
        size = np.linalg.norm(self.displacement)
        if size < 1e-9:
            return None
        return max(0.0, 1.0 - float(np.linalg.norm(self.linear - self.displacement.reshape(-1))) / size)

    @property
    def actual_fit(self) -> float | None:
        """The same as `fit`, with the real network instead of the linearization: 1 - |(prediction - start surface) - u| / |u|."""
        size = np.linalg.norm(self.displacement)
        if size < 1e-9:
            return None
        return max(0.0, 1.0 - float(np.linalg.norm((self.prediction - self.start_surface) - self.displacement)) / size)

    def solve(self, u: np.ndarray) -> np.ndarray:
        """dp = (J^T J + lambda I)^-1 J^T u for a displacement field u (n, 3), J at the current suggested pattern: the (Ny, Nx) change of the pattern."""
        return (self.pseudo_inverse @ np.asarray(u, dtype=float).reshape(-1)).reshape(self.shape)

    def backward(self, u: np.ndarray) -> np.ndarray:
        """J^T u at the current suggested pattern, the gradient of <u, f(s)> with respect to s (one backward pass): the direction, not the size, of dp."""
        s = torch.as_tensor(self.suggested, dtype=torch.float64).flatten().requires_grad_(True)
        gradient, = torch.autograd.grad(self.model(self.xy, s), s, grad_outputs=torch.as_tensor(u, dtype=torch.float64))
        return gradient.numpy().reshape(self.shape)

    def __call__(self, deformation: Deformation) -> None:
        if deformation.event == "reset":  # the shape is back at rest, so the pattern goes back to the start pattern
            previous = self.total
            self._back_to_start()
            self.last = -previous
        else:
            self.last = self.solve(deformation.u)  # J and P are at the current suggested pattern
            self.linear = self.linear + self.jacobian @ self.last.reshape(-1)
            self.total = self.total + self.last
            self.displacement = self.displacement + deformation.u
            self.prediction = predicted_positions(self.model, self.parameters, self.suggested)
            self._linearize()  # J and P at the new suggested pattern, ready for the next field
        for listener in self.listeners:
            listener(self)


def describe_update(update: PatternUpdate) -> str:
    """A one-line summary of the last backward step: where the pattern is asked to change most."""
    dp = update.last
    row, column = np.unravel_index(np.argmax(np.abs(dp)), dp.shape)
    fit = update.fit  # None when the surface is back at the start: nothing to reproduce
    explained = "the surface is back at the start" if fit is None else f"the pattern reproduces {100 * fit:.0f}% of the deformation"
    return (
        f"[dp] backward: pattern change over {dp.size} stitches: largest at stitch (row {row}, column {column}) = {dp[row, column]:+.4f}, "
        f"|dp| = {np.linalg.norm(dp):.4f}; suggested pattern now: min {update.suggested.min():+.3f}, max {update.suggested.max():+.3f}; "
        f"{explained}"
    )
