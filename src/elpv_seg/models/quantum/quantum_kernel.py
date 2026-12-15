"""Quantum Kernel anomaly detector via exact n-qubit statevector feature mapping."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA

from elpv_seg.models.backbone import get_shared_extractor
from elpv_seg.models.base import BaseAnomalyModel
from elpv_seg.models.registry import register_model

logger = logging.getLogger(__name__)


def _apply_single_qubit_gate(
    state: torch.Tensor,
    gate: torch.Tensor,
    qubit: int,
    n_qubits: int,
) -> torch.Tensor:
    """Apply a 2x2 unitary gate (2,2) or batched (B,2,2) to ``qubit``."""
    axis = qubit + 1
    perm = list(range(n_qubits + 1))
    perm[axis], perm[-1] = perm[-1], perm[axis]
    s_perm = state.permute(perm)
    if gate.ndim == 2:
        out = torch.einsum("...i,ji->...j", s_perm, gate)
    else:
        # Reshape batch-preserving axes to (B, M, 2) for fast batched matmul
        b = state.shape[0]
        flat = s_perm.reshape(b, -1, 2)
        out_flat = torch.bmm(flat, gate.transpose(1, 2))
        out = out_flat.reshape(s_perm.shape)
    return out.permute(perm)


def _apply_cnot(
    state: torch.Tensor,
    control: int,
    target: int,
    n_qubits: int,
) -> torch.Tensor:
    """Apply exact unitary CNOT(control -> target) on state tensor (B, 2, ..., 2)."""
    c_ax = control + 1
    t_ax = target + 1
    perm = [i for i in range(n_qubits + 1) if i not in (c_ax, t_ax)] + [c_ax, t_ax]
    inv_perm = np.argsort(perm).tolist()

    s_perm = state.permute(perm)
    c0 = s_perm[..., 0, :]
    c1_flipped = torch.stack([s_perm[..., 1, 1], s_perm[..., 1, 0]], dim=-1)
    out = torch.stack([c0, c1_flipped], dim=-2)
    return out.permute(inv_perm)


def quantum_feature_map(
    angles: torch.Tensor,
    n_qubits: int = 6,
    n_layers: int = 3,
) -> torch.Tensor:
    """Map classical vectors (B, D) to complex quantum states |psi(x)> (B, 2^n).

    Supports multi-feature data re-uploading: when D == n_qubits * n_layers,
    each layer encodes a distinct slice of ``n_qubits`` features.
    """
    b = angles.shape[0]
    device = angles.device
    ctype = torch.complex64

    state = torch.zeros((b, 2**n_qubits), dtype=ctype, device=device)
    state[:, 0] = 1.0
    state = state.view(b, *([2] * n_qubits))

    inv_sqrt2 = float(1.0 / np.sqrt(2.0))
    hadamard = torch.tensor(
        [[inv_sqrt2, inv_sqrt2], [inv_sqrt2, -inv_sqrt2]], dtype=ctype, device=device
    )

    feat_dim = angles.shape[1]
    for layer in range(n_layers):
        # Superposition layer
        for q in range(n_qubits):
            state = _apply_single_qubit_gate(state, hadamard, q, n_qubits)

        # Multi-feature angle embedding: slice distinct PCA features per layer when available
        offset = (layer * n_qubits) % feat_dim
        for q in range(n_qubits):
            col_idx = (offset + q) % feat_dim
            th = angles[:, col_idx]
            half = 0.5 * th
            c = torch.cos(half).to(ctype)
            s = torch.sin(half).to(ctype)
            ry = torch.stack(
                [torch.stack([c, -s], dim=-1), torch.stack([s, c], dim=-1)], dim=-2
            )
            state = _apply_single_qubit_gate(state, ry, q, n_qubits)

            phase = 0.5 * half
            em = torch.exp(-1j * phase).to(ctype)
            ep = torch.exp(1j * phase).to(ctype)
            z0 = torch.zeros_like(em)
            rz = torch.stack(
                [torch.stack([em, z0], dim=-1), torch.stack([z0, ep], dim=-1)], dim=-2
            )
            state = _apply_single_qubit_gate(state, rz, q, n_qubits)

        # Circular CNOT entanglement across adjacent qubits
        if n_qubits >= 2:
            for q in range(n_qubits):
                state = _apply_cnot(state, q, (q + 1) % n_qubits, n_qubits)

    return state.reshape(b, 2**n_qubits)


def _quantum_fidelity_coreset(
    states: torch.Tensor,
    target_size: int,
    seed: int = 42,
) -> torch.Tensor:
    """Select diverse normal quantum prototypes maximizing Hilbert-space coverage."""
    n = states.shape[0]
    if n <= target_size:
        return states.clone()

    rng = np.random.default_rng(seed)
    selected = [int(rng.integers(0, n))]
    min_dist = torch.full((n,), float("inf"), dtype=torch.float32, device=states.device)

    for _ in range(1, target_size):
        ref = states[selected[-1]].conj()
        overlap = torch.matmul(states, ref)
        fidelity = (overlap.real**2 + overlap.imag**2).clamp(0.0, 1.0)
        dist = 1.0 - fidelity
        min_dist = torch.minimum(min_dist, dist)
        selected.append(int(torch.argmax(min_dist).item()))

    return states[selected].clone()


@register_model("quantum_kernel")
class QuantumKernelDetector(BaseAnomalyModel):
    """Quantum Fidelity Kernel detector inspired by arXiv:2501.10077v2.

    Compresses CNN patch features via PCA to ``n_qubits`` dimensions, maps them
    through an entangling quantum circuit (H + RY + RZ + circular CNOT with data
    re-uploading) into complex Hilbert space C^{2^n}, and scores anomalies via
    unsupervised Quantum Kernel kNN Fidelity: 1 - mean_topk(|<psi(x)|psi(z_j)>|^2).
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._domains_state: dict[str, dict[str, np.ndarray]] = {}

    def _extract_sampled_patches(
        self, images: np.ndarray, max_patches: int
    ) -> tuple[np.ndarray, int, int]:
        backbone = str(self.params.get("backbone", "resnet18"))
        layers = tuple(self.params.get("layers", ["layer1", "layer2"]))
        batch_size = int(self.params.get("batch_size", 16))
        ext = get_shared_extractor(backbone, layers, self.device)
        rng = np.random.default_rng(self.seed)

        n_total = len(images)
        chunks: list[np.ndarray] = []
        fh, fw = 0, 0
        with torch.no_grad():
            for start in range(0, n_total, batch_size):
                batch = torch.from_numpy(images[start : start + batch_size]).to(self.device)
                feats = F.normalize(ext(batch), p=2, dim=1)
                fh, fw = feats.shape[-2:]
                flat = feats.permute(0, 2, 3, 1).reshape(-1, feats.shape[1]).cpu().numpy()
                quota = max(1, int(np.ceil(max_patches * (len(batch) / n_total))))
                if len(flat) > quota:
                    idx = rng.choice(len(flat), size=quota, replace=False)
                    flat = flat[idx]
                chunks.append(flat.astype(np.float32))
        return np.concatenate(chunks, axis=0), fh, fw

    def _extract_all_patches(self, images: np.ndarray) -> tuple[np.ndarray, int, int]:
        backbone = str(self.params.get("backbone", "resnet18"))
        layers = tuple(self.params.get("layers", ["layer1", "layer2"]))
        batch_size = int(self.params.get("batch_size", 16))
        ext = get_shared_extractor(backbone, layers, self.device)

        chunks: list[np.ndarray] = []
        fh, fw = 0, 0
        with torch.no_grad():
            for start in range(0, len(images), batch_size):
                batch = torch.from_numpy(images[start : start + batch_size]).to(self.device)
                feats = F.normalize(ext(batch), p=2, dim=1)
                fh, fw = feats.shape[-2:]
                chunks.append(feats.permute(0, 2, 3, 1).cpu().numpy())
        return np.concatenate(chunks, axis=0).astype(np.float32), fh, fw

    def _encode_states(
        self,
        patches_flat: np.ndarray,
        mean: np.ndarray,
        components: np.ndarray,
        scale: np.ndarray,
    ) -> torch.Tensor:
        n_qubits = int(self.params.get("n_qubits", 6))
        n_layers = int(self.params.get("n_layers", 2))
        enc_bw = float(self.params.get("encoding_scale", np.pi))
        chunk = int(self.params.get("quantum_batch_size", 4096))

        mean_t = torch.from_numpy(mean).to(self.device)
        comp_t = torch.from_numpy(components).to(self.device)
        scale_t = torch.from_numpy(scale).to(self.device)

        states: list[torch.Tensor] = []
        with torch.no_grad():
            for start in range(0, len(patches_flat), chunk):
                x = torch.from_numpy(patches_flat[start : start + chunk]).to(self.device)
                proj = (x - mean_t) @ comp_t.T
                angles = enc_bw * torch.tanh(proj / scale_t)
                states.append(quantum_feature_map(angles, n_qubits=n_qubits, n_layers=n_layers))
        return torch.cat(states, dim=0)

    def _fit_domain(
        self,
        domain: str,
        train_images: np.ndarray,
        val_images: np.ndarray | None = None,
    ) -> dict[str, Any]:
        n_qubits = int(self.params.get("n_qubits", 6))
        n_layers = int(self.params.get("n_layers", 3))
        n_enc_feats = n_qubits * n_layers
        max_fit = int(self.params.get("max_patches_fit", 15000))
        flat, fh, fw = self._extract_sampled_patches(train_images, max_patches=max_fit)

        n_comp = min(n_enc_feats, flat.shape[0] - 1, flat.shape[1])
        pca = PCA(n_components=n_comp, random_state=self.seed)
        proj = pca.fit_transform(flat).astype(np.float32)

        # Use a single global scale so top-variance PCs drive larger qubit rotations
        # without amplifying low-variance noise dimensions.
        mean = pca.mean_.astype(np.float32)
        components = pca.components_.astype(np.float32)
        global_scale = max(float(proj.std()), 1e-4)
        std = np.full(n_enc_feats, global_scale, dtype=np.float32)
        if n_comp < n_enc_feats:
            pad_rows = n_enc_feats - n_comp
            components = np.vstack(
                [components, np.zeros((pad_rows, components.shape[1]), dtype=np.float32)]
            )

        # Pool subset for quantum coreset selection
        pool_cap = min(len(flat), int(self.params.get("coreset_pool", 6000)))
        rng = np.random.default_rng(self.seed)
        pool_idx = (
            rng.choice(len(flat), size=pool_cap, replace=False)
            if len(flat) > pool_cap
            else np.arange(len(flat))
        )
        pool_states = self._encode_states(flat[pool_idx], mean, components, std)

        n_proto = int(
            self.params.get(f"n_prototypes_{domain}", self.params.get("n_prototypes", 256))
        )
        n_proto = min(n_proto, len(pool_states))
        protos = _quantum_fidelity_coreset(pool_states, target_size=n_proto, seed=self.seed)

        self._domains_state[domain] = {
            "mean": mean,
            "components": components,
            "scale": std,
            "proto_real": protos.real.cpu().numpy().astype(np.float32),
            "proto_imag": protos.imag.cpu().numpy().astype(np.float32),
        }
        logger.info(
            "[quantum_kernel:%s] Built %d quantum prototypes in C^{%d} (%d qubits, grid=%dx%d)",
            domain,
            n_proto,
            2**n_qubits,
            n_qubits,
            fh,
            fw,
        )
        return {"n_qubits": n_qubits, "hilbert_dim": 2**n_qubits, "n_prototypes": n_proto}

    def _predict_domain(self, domain: str, images: np.ndarray) -> np.ndarray:
        patches, fh, fw = self._extract_all_patches(images)
        flat = patches.reshape(-1, patches.shape[-1])
        st = self._domains_state[domain]

        protos = torch.complex(
            torch.from_numpy(st["proto_real"]), torch.from_numpy(st["proto_imag"])
        ).to(self.device)
        protos_conj_t = protos.conj().T  # (2^n, M)

        knn_k = int(self.params.get("knn_k", 3))
        chunk = int(self.params.get("quantum_batch_size", 4096))
        scores: list[torch.Tensor] = []

        with torch.no_grad():
            for start in range(0, len(flat), chunk):
                q_states = self._encode_states(
                    flat[start : start + chunk], st["mean"], st["components"], st["scale"]
                )
                # Quantum fidelity kernel: K_Q(x, z_j) = |<psi(x) | psi(z_j)>|^2
                overlap = torch.matmul(q_states, protos_conj_t)
                fidelity = (overlap.real**2 + overlap.imag**2).clamp(0.0, 1.0)
                k = min(knn_k, fidelity.shape[1])
                top_f = fidelity.topk(k, dim=1, largest=True).values.mean(dim=1)
                scores.append((1.0 - top_f).cpu())

        maps_low = torch.cat(scores).numpy().reshape(len(images), fh, fw)
        smooth_sigma = float(self.params.get("smooth_sigma", 0.8))
        _, h, w = images.shape
        out = np.empty((len(images), h, w), dtype=np.float32)
        for idx, low_map in enumerate(maps_low):
            up = cv2.resize(low_map, (w, h), interpolation=cv2.INTER_LINEAR)
            if smooth_sigma > 0:
                up = cv2.GaussianBlur(up, (0, 0), smooth_sigma)
            out[idx] = up
        return out

    def _save_domain(self, domain: str, domain_dir: Path) -> None:
        np.savez_compressed(domain_dir / "quantum_kernel.npz", **self._domains_state[domain])

    def _load_domain(self, domain: str, domain_dir: Path) -> None:
        with np.load(domain_dir / "quantum_kernel.npz") as z:
            self._domains_state[domain] = {k: z[k].astype(np.float32) for k in z.files}
