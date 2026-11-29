"""Fatigue prediction kernels migrated from paper/fip-r2-release (342b80e9)."""

import hashlib
import numpy as np
import torch


def state_hash(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def inverse_graph(output, bucket, normalized, mean, sd, components):
    output = output.double()
    if normalized:
        return (
            output[:, :4] * torch.as_tensor(sd, device=output.device)[bucket]
            + torch.as_tensor(mean, device=output.device)[bucket]
        )
    answer = []
    for c, p in enumerate(components):
        z = (output[:, c] * p["outer_sd"] + p["outer_mean"]).clamp(
            p["clip_low"], p["clip_high"]
        )
        u = z * p["inner_sd"] + p["inner_mean"]
        positive = u >= 0
        v = torch.empty_like(u)
        lam = p["lam"]
        v[positive] = (
            torch.expm1(u[positive])
            if abs(lam) < 1e-12
            else torch.expm1(torch.log1p(lam * u[positive]) / lam)
        )
        q = 2 - lam
        v[~positive] = (
            -torch.expm1(-u[~positive])
            if abs(q) < 1e-12
            else -torch.expm1(torch.log1p(-q * u[~positive]) / q)
        )
        answer.append(
            torch.where(torch.isfinite(v), v, torch.full_like(v, p["fallback"]))
        )
    return torch.stack(answer, 1)


def build_graphs(graphs, raw, buckets, mean, sd, normalized):
    answer = []
    for i, original in enumerate(graphs):
        g = original.clone()
        node_end = int(g.y_loc[0, 1])
        g.pn_target = g.y[:node_end].reshape(-1, 20).clone()
        g.pg_target = g.y[node_end:].reshape(1, 18).clone()
        if normalized:
            g.pg_target[0, :4] = torch.from_numpy(
                ((raw[i] - mean[buckets[i]]) / sd[buckets[i]]).astype(np.float32)
            )
            g.y[node_end : node_end + 4] = g.pg_target[0, :4]
        assert torch.equal(g.pn_target.flatten(), original.y[:node_end])
        assert torch.equal(g.pg_target[0, 4:], original.y[node_end + 4 :])
        g.maximum_raw = torch.tensor(raw[i : i + 1], dtype=torch.float64)
        g.study_position = torch.tensor([i], dtype=torch.long)
        answer.append(g)
    return answer


def selection_score(truth, pred, buckets, variance):
    values = np.stack(
        [
            ((pred[buckets == b] - truth[buckets == b]) ** 2).mean(0) / variance[b]
            for b in range(5)
        ]
    )
    return (float(values.mean()), values)
