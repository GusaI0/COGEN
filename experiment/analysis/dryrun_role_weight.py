"""
Build a role-reliability role-weight profile from trace_signals/node_signals.jsonl and
report the gradient impact of the resulting per-node loss weighting.
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiment.args import Args
from experiment.model import COGEN
from experiment import process_dataset as gdata
from experiment.train_COGEN import (
    _sft_loss_from_graph_logprobs,
    _build_sft_prior_task_stats,
)

# 7 event-level features (axes of the capability vector), in fixed order.
FEATURE_NAMES = [
    "f1_is_correct",          # D1 competence
    "f2_W2R",                 # D2 self-correction (wrong->right this round)
    "f3_R2W",                 # D3 (negative) regression (right->wrong)
    "f4_has_correct_src",     # D5 receptivity context
    "f5_has_wrong_src",       # D4 (negative) exposure to wrong upstream
    "f6_has_marker",          # D6 answer commitment
    "f7_log_pub_chars",       # D7 context richness (log chars)
]
# Hand-set interpretable weights on the *standardised* features.
THETA_FIXED = np.array([0.35, 0.25, -0.20, 0.05, -0.10, 0.10, 0.0], dtype=np.float64)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--signals_dir", required=True,
                   help="trace_signals dir containing node_signals.jsonl / edge_signals.jsonl")
    p.add_argument("--model_dir", required=False, default=None,
                   help="Trained model dir (has weighted_ef_best_model.pth + configuration.txt).")
    p.add_argument("--checkpoint_name", default="weighted_ef_best_model.pth")
    p.add_argument("--use_trained", action="store_true",
                   help="Measure on the trained checkpoint instead of a fresh random-init model.")
    p.add_argument("--skip_gradient", action="store_true",
                   help="Only build/dump the role-weight profile from trace signals; skip the model load and gradient-impact diagnostics (which need a trained checkpoint).")
    p.add_argument("--domain", default=None,
                   help="With --skip_gradient: read the canonical role list from this domain's ROLE_DESCRIPTION.")
    p.add_argument("--role_embeddings_pkl", default=None,
                   help="With --skip_gradient: read the role list from a precomputed_role_embeddings.pkl (keys are role names).")
    p.add_argument("--betas", default="0,0.2,0.4,0.6")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--max_batches", type=int, default=0, help="0 = all batches")
    p.add_argument("--dump_profile", default=None,
                   help="If set, write the role-weight profile JSON consumed by finetune/train.")
    p.add_argument("--role_weight_coop_lambda", type=float, default=0.5,
                   help="Blend weight: z_blend = (1-lambda)*competence + lambda*hard-rescue.")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Step 1-2: capability profile + usefulness scalars from signals
# --------------------------------------------------------------------------- #
def _event_features(row):
    trans = row.get("node_transition_from_prev") or ""
    correct = row.get("agent_is_correct")
    f1 = 1.0 if correct is True else 0.0
    f2 = 1.0 if trans == "W->R" else 0.0
    f3 = 1.0 if trans == "R->W" else 0.0
    f4 = 1.0 if row.get("has_correct_external_temporal_source") else 0.0
    f5 = 1.0 if row.get("has_wrong_external_temporal_source") else 0.0
    f6 = 1.0 if row.get("public_output_has_marker") else 0.0
    f7 = math.log(float(row.get("public_output_chars") or 0.0) + 1.0)
    return [f1, f2, f3, f4, f5, f6, f7]


def _fit_logistic(X, y, steps=800, lr=0.05):
    """Tiny torch logistic regression on standardised X -> coefficients (numpy)."""
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=lr)
    lossfn = torch.nn.BCEWithLogitsLoss()
    for _ in range(steps):
        opt.zero_grad()
        logits = Xt @ w + b
        loss = lossfn(logits, yt)
        loss.backward()
        opt.step()
    return w.detach().numpy().astype(np.float64)


def build_role_usefulness(signals_dir, roles):
    """Return dict with capability table, theta_data/fixed, u and z_u per variant."""
    node_path = os.path.join(signals_dir, "node_signals.jsonl")
    feats_by_role = {r: [] for r in roles}
    all_feats, all_labels = [], []
    n_rows = 0
    with open(node_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            role = row.get("role")
            if role not in feats_by_role:
                continue
            f = _event_features(row)
            feats_by_role[role].append(f)
            all_feats.append(f)
            all_labels.append(1.0 if row.get("final_is_correct") else 0.0)
            n_rows += 1

    X = np.array(all_feats, dtype=np.float64)          # [N, 7]
    y = np.array(all_labels, dtype=np.float64)         # [N]
    mu, sigma = X.mean(0), X.std(0)
    sigma_safe = np.where(sigma < 1e-8, 1.0, sigma)
    Xz = (X - mu) / sigma_safe                         # event-level standardisation

    theta_data = _fit_logistic(Xz, y)
    theta_fixed = THETA_FIXED.copy()

    # role mean of event-standardised features -> M_hat(r) [R, 7]
    M_raw = np.array([np.mean(feats_by_role[r], axis=0) for r in roles])     # [R,7] raw rates (display)
    M_hat = (M_raw - mu) / sigma_safe                                        # [R,7] standardised

    def usefulness(theta):
        u = M_hat @ theta                              # [R]
        z = (u - u.mean()) / (u.std() + 1e-8)
        return u, z

    u_data, z_data = usefulness(theta_data)
    u_fixed, z_fixed = usefulness(theta_fixed)

    return {
        "n_rows": n_rows,
        "feature_mean": mu, "feature_std": sigma,
        "M_raw": M_raw,
        "theta_data": theta_data, "theta_fixed": theta_fixed,
        "u_data": u_data, "z_data": z_data,
        "u_fixed": u_fixed, "z_fixed": z_fixed,
    }


def _is_false(v):
    return v in (False, "False", "0", 0)


def build_cooperation(signals_dir, roles):
    """Cooperation signals from edge_signals.jsonl.
    """
    idx = {r: i for i, r in enumerate(roles)}
    R = len(roles)
    helpful = np.zeros((R, R)); harmful = np.zeros((R, R)); total = np.zeros((R, R))
    h_hard = np.zeros(R); hm_hard = np.zeros(R); tot_hard = np.zeros(R)
    path = os.path.join(signals_dir, "edge_signals.jsonl")
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("weak_gate_label") == "self_memory":
                continue
            a, b = row.get("src_role"), row.get("dst_role")
            if a not in idx or b not in idx:
                continue
            i, j = idx[a], idx[b]
            lab = row.get("weak_gate_label")
            total[i, j] += 1
            if lab == "helpful":
                helpful[i, j] += 1
            elif lab == "harmful":
                harmful[i, j] += 1
            if _is_false(row.get("dst_prev_is_correct")):   # hard subset: dst needed rescuing
                tot_hard[i] += 1
                if lab == "helpful":
                    h_hard[i] += 1
                elif lab == "harmful":
                    hm_hard[i] += 1
    with np.errstate(divide="ignore", invalid="ignore"):
        S = np.where(total > 0, (helpful - harmful) / total, 0.0)
        outvalue_hard = np.where(tot_hard > 0, (h_hard - hm_hard) / np.clip(tot_hard, 1, None), 0.0)
    return S, total, outvalue_hard


def build_competence(signals_dir, roles):
    """Per-role competence ('competence' dimension) """
    import csv as _csv
    acc = {}
    path = os.path.join(signals_dir, "role_reliability.csv")
    with open(path, encoding="utf-8") as fh:
        for row in _csv.DictReader(fh):
            if str(row.get("round_idx")) == "3":
                acc[row["role"]] = float(row["accuracy"])
    return np.array([acc.get(r, 0.0) for r in roles])


# --------------------------------------------------------------------------- #
# Step 4: model + data + gradient measurement
# --------------------------------------------------------------------------- #
def load_model_and_data(args):
    model_file = os.path.join(args.model_dir, args.checkpoint_name)
    ckpt = torch.load(model_file, map_location="cpu", weights_only=False)
    saved = ckpt["args"]
    a = Args()
    a.update_args_from_dict(saved)
    a.device = args.device
    a.is_finetune = True

    dataset, _ = gdata.load_graph_dataset(a, pretrain=False)
    role_to_id = dataset.role_to_id
    id_to_role = dataset.id_to_role
    a.role_mapping = role_to_id
    a.id_to_role = id_to_role
    a.START_TOKEN_ID = len(role_to_id)
    a.END_TOKEN_ID = len(role_to_id) + 1

    data_statistics = gdata.get_data_statistics(dataset)
    data_statistics["num_node_labels"] = len(role_to_id) + 2
    data_statistics["num_edge_labels"] = 1

    graphs = list(dataset)
    ds = gdata.GraphListDataset(graphs, a)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=int(getattr(a, "batch_size", 8)), shuffle=False,
        drop_last=False, num_workers=0, collate_fn=lambda _: _,
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.use_trained:
        model = COGEN(a, data_statistics).to(args.device)
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model = COGEN(a, data_statistics).to(args.device)  # fresh random init (stage3_init=random)
    return model, a, loader, role_to_id, id_to_role


def role_weight_vec(z_u_by_role, id_to_role, len_node_vec, beta, device, upweight_only=False):
    """Build a [len_node_vec] tensor: role ids -> 1+beta*z_u, START/END -> 1.0.
    upweight_only=True clamps z to max(0,z) so no role is suppressed."""
    vec = torch.ones(len_node_vec, dtype=torch.float32, device=device)
    for tok_id in range(len_node_vec):
        role = id_to_role.get(str(tok_id), id_to_role.get(tok_id))
        if role in z_u_by_role:
            z = float(z_u_by_role[role])
            if upweight_only:
                z = max(0.0, z)
            vec[tok_id] = 1.0 + beta * z
    return vec


def grad_vector(model):
    return torch.cat([
        p.grad.detach().reshape(-1) for p in model.parameters() if p.grad is not None
    ])


def _mean1_norm(w, mask):
    """Per-graph mean-1 renormalisation of weights w over valid positions in mask."""
    w = w * mask + (1.0 - mask)                       # neutral on padding
    denom = (w * mask).sum(1) / mask.sum(1).clamp_min(1.0)
    return w / denom.unsqueeze(1).clamp_min(1e-8)


def measure(model, a, loader, stats, node_w_lookup, edge_w_lookup, max_batches):
    """Accumulate epoch gradient for given node/edge weight lookups.

    node_w_lookup / edge_w_lookup: [len_node_vec] tensors mapping token-id -> weight.
    Pass all-ones lookups for the baseline. Returns
    (grad, mean_loss, loss_node_ratio, loss_edge_ratio, node_tilt, edge_tilt).
    """
    model.zero_grad(set_to_none=True)
    total_loss = 0.0
    n_batches = 0
    ln_w_sum = 0.0; ln0_sum = 0.0
    le_w_sum = 0.0; le0_sum = 0.0
    nwmin = math.inf; nwmax = -math.inf
    ewmin = math.inf; ewmax = -math.inf
    for bi, graphs in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        te = torch.stack([
            torch.as_tensor(g.graph["task_embedding"], device=a.device).float()
            for g in graphs
        ])
        terms, _ = model(graphs, te, return_loss_terms=True)
        nll = terms["node_token_nll"]                 # [B,P] sorted
        mask = terms["node_mask"].float()
        tgt = terms["node_target"]                    # [B,P] token ids
        sort_indices = terms["sort_indices"]
        alpha = terms["alpha"]

        # ---- node-role weighting ----
        rw = _mean1_norm(node_w_lookup[tgt], mask)
        loss_node_w = (nll * mask * rw).sum(1)
        ln_w_sum += float(loss_node_w.sum().item())
        ln0_sum += float((nll * mask).sum(1).sum().item())

        # ---- edge dst-role weighting ----
        elp = terms["edge_logp_per_node"]             # [B, N] sorted
        edst = terms["edge_dst_role_per_node"].clamp_min(0)   # [B, N], -1 pad -> 0 (masked out)
        emask = terms["edge_node_mask"].float()       # [B, N]
        ew = _mean1_norm(edge_w_lookup[edst], emask)
        loss_edge_w = -(elp * emask * ew).sum(1)      # weighted -edge_logp
        loss_edge_0 = -(elp * emask).sum(1)
        le_w_sum += float(loss_edge_w.sum().item())
        le0_sum += float(loss_edge_0.sum().item())

        lp_sorted = -(alpha * loss_node_w + (1.0 - alpha) * loss_edge_w)
        lp = torch.empty_like(lp_sorted)
        lp[sort_indices] = lp_sorted

        loss = _sft_loss_from_graph_logprobs(graphs, lp, a, stats)
        loss.backward()
        total_loss += float(loss.item())
        n_batches += 1

        vn = rw[mask.bool()]; ve = ew[emask.bool()]
        nwmin = min(nwmin, float(vn.min())); nwmax = max(nwmax, float(vn.max()))
        ewmin = min(ewmin, float(ve.min())); ewmax = max(ewmax, float(ve.max()))

    g = grad_vector(model)
    mean_loss = total_loss / max(n_batches, 1)
    return (g, mean_loss,
            ln_w_sum / max(ln0_sum, 1e-8), le_w_sum / max(le0_sum, 1e-8),
            nwmax / max(nwmin, 1e-8), ewmax / max(ewmin, 1e-8))


def _resolve_roles(args):
    """Canonical sorted role list without loading a model.

    Mirrors the adapters' `sorted(ROLE_DESCRIPTION.keys())`, which is also the
    order behind role_to_id and the keys of precomputed_role_embeddings.pkl.
    """
    if args.domain:
        from experiment.role_aware_adapters import get_role_aware_adapter
        roles = list(get_role_aware_adapter(args.domain).role_description.keys())
        return sorted(roles)
    if args.role_embeddings_pkl:
        import pickle
        with open(args.role_embeddings_pkl, "rb") as fh:
            emb = pickle.load(fh)
        return sorted(emb.keys())
    raise SystemExit("--skip_gradient requires --domain or --role_embeddings_pkl to read the role list.")


def main():
    args = parse_args()
    betas = [float(x) for x in args.betas.split(",") if x.strip() != ""]

    if args.skip_gradient:
        model = a = loader = id_to_role = stats = None
        roles = _resolve_roles(args)
        len_node_vec = len(roles) + 2
        src = f"domain={args.domain}" if args.domain else args.role_embeddings_pkl
        print(f"\n# skip_gradient: roles read from {src} (no model load)")
        print(f"# roles={roles}  len_node_vec={len_node_vec}")
    else:
        if not args.model_dir:
            raise SystemExit("--model_dir is required unless --skip_gradient is set.")
        model, a, loader, role_to_id, id_to_role = load_model_and_data(args)
        roles = [id_to_role[str(i)] if str(i) in id_to_role else id_to_role[i]
                 for i in range(len(role_to_id))]
        len_node_vec = len(role_to_id) + 2
        stats = _build_sft_prior_task_stats(loader, a)

        print(f"\n# model={'trained' if args.use_trained else 'fresh-random(seed=%d)'%args.seed} "
              f"device={a.device} batches={len(loader)} graphs={len(loader.dataset)}")
        print(f"# roles={roles}  len_node_vec={len_node_vec}")

    prof = build_role_usefulness(args.signals_dir, roles)
    print(f"\n=== Capability profile (role-mean raw event features, N={prof['n_rows']} node-events) ===")
    print("role".ljust(20) + "".join(n.split('_',1)[0].rjust(9) for n in FEATURE_NAMES))
    for i, r in enumerate(roles):
        print(r.ljust(20) + "".join(f"{prof['M_raw'][i,j]:9.3f}" for j in range(len(FEATURE_NAMES))))

    print("\n=== theta (weights on standardised features) ===")
    print("feature".ljust(20) + "theta_data".rjust(12) + "theta_fixed".rjust(12))
    for j, n in enumerate(FEATURE_NAMES):
        print(n.ljust(20) + f"{prof['theta_data'][j]:12.3f}" + f"{prof['theta_fixed'][j]:12.3f}")

    variants = {
        "data": dict(zip(roles, prof["z_data"])),
        "fixed": dict(zip(roles, prof["z_fixed"])),
    }
    print("\n=== role usefulness z_u(r) and ranking ===")
    for vname, zmap in variants.items():
        order = sorted(roles, key=lambda r: zmap[r], reverse=True)
        zmax = max(abs(v) for v in zmap.values())
        print(f"[{vname}] beta_max(positivity)=1/max|z|={1.0/max(zmax,1e-8):.3f}")
        print("   " + "  ".join(f"{r}:{zmap[r]:+.2f}" for r in order))

    # cooperation matrix -> incoming synergy per dst role -> z_edge
    S, total, outvalue_hard = build_cooperation(args.signals_dir, roles)
    incoming = S.mean(axis=0)                          # mean over src for each dst
    z_edge = (incoming - incoming.mean()) / (incoming.std() + 1e-8)
    z_edge_map = dict(zip(roles, z_edge))
    def _z(v): return (v - v.mean()) / (v.std() + 1e-8)
    z_coop_hard = _z(outvalue_hard)                    # hard-subset (dst was wrong) -> sharper
    z_coop_hard_map = dict(zip(roles, z_coop_hard))
    # competence ('competence') = own round-3 accuracy
    comp = build_competence(args.signals_dir, roles)
    z_comp = _z(comp)
    z_comp_map = dict(zip(roles, z_comp))
    # blend: (1-lambda)*competence + lambda*hard-rescue, then re-standardize
    lam = float(args.role_weight_coop_lambda)
    blend = (1.0 - lam) * z_comp + lam * z_coop_hard
    z_blend = _z(blend)
    z_blend_map = dict(zip(roles, z_blend))

    print("\n=== cooperation S(src->dst) = (helpful-harmful)/total ===")
    print("src\\dst".ljust(20) + "".join(r[:8].rjust(9) for r in roles))
    for i, r in enumerate(roles):
        print(r.ljust(20) + "".join(f"{S[i,j]:9.2f}" for j in range(len(roles))))
    print(f"\n=== role dimensions (competence='competence', coop_hard='hard-case rescue', blend lambda={lam}) ===")
    print(f"{'role':22s}{'z_comp':>9}{'z_coop_hard':>13}{'z_blend':>9}{'  w@b0.4':>9}")
    for r in sorted(roles, key=lambda r: z_blend_map[r], reverse=True):
        print(f"{r:22s}{z_comp_map[r]:9.2f}{z_coop_hard_map[r]:13.2f}"
              f"{z_blend_map[r]:9.2f}{1.0+0.4*max(0.0,z_blend_map[r]):9.2f}")
    zmax_e = max(abs(v) for v in z_edge_map.values())

    if args.dump_profile:
        profile = {
            "roles": roles,
            "z_node_data": {r: float(variants["data"][r]) for r in roles},
            "z_node_fixed": {r: float(variants["fixed"][r]) for r in roles},
            "z_edge_synergy": {r: float(z_edge_map[r]) for r in roles},
            "z_coop_hard": {r: float(z_coop_hard_map[r]) for r in roles},   # hard subset (dst was wrong)
            "z_comp": {r: float(z_comp_map[r]) for r in roles},            # competence ('competence')
            "raw_outvalue_hard": {r: float(outvalue_hard[i]) for i, r in enumerate(roles)},
            "round3_accuracy": {r: float(comp[i]) for i, r in enumerate(roles)},
            "blend_lambda_preview": lam,
            "z_blend_preview": {r: float(z_blend_map[r]) for r in roles},
            "beta_max_node_data": float(1.0 / max(max(abs(v) for v in variants["data"].values()), 1e-8)),
            "beta_max_node_fixed": float(1.0 / max(max(abs(v) for v in variants["fixed"].values()), 1e-8)),
            "beta_max_edge": float(1.0 / max(zmax_e, 1e-8)),
            "source_signals_dir": os.path.abspath(args.signals_dir),
            "node_event_count": int(prof["n_rows"]),
            "feature_names": FEATURE_NAMES,
            "theta_data": [float(x) for x in prof["theta_data"]],
            "theta_fixed": [float(x) for x in prof["theta_fixed"]],
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.dump_profile)), exist_ok=True)
        with open(args.dump_profile, "w", encoding="utf-8") as fh:
            json.dump(profile, fh, ensure_ascii=False, indent=2)
        print(f"\n[dump_profile] wrote {args.dump_profile}")

    if args.skip_gradient:
        print("\n[skip_gradient] model load + gradient-impact diagnostics skipped.")
        return

    ones = torch.ones(len_node_vec, device=a.device)
    znode = variants["data"]   # primary node variant for combined tests

    def run(label, beta_n, znode_map, g0_holder, upweight_only=False):
        nlk = (role_weight_vec(znode_map, id_to_role, len_node_vec, beta_n, a.device, upweight_only)
               if beta_n else ones)
        g, ml, lnr, ler, nt, et = measure(model, a, loader, stats, nlk, ones, args.max_batches)
        if g0_holder[0] is None:
            g0_holder[0] = g
            cos, gnr = 1.0, 1.0
        else:
            g0 = g0_holder[0]
            gnr = float(g.norm() / g0.norm().clamp_min(1e-12))
            cos = float(torch.dot(g, g0) / (g.norm().clamp_min(1e-12) * g0.norm().clamp_min(1e-12)))
        print(f"{label:26s} bn={beta_n:<4.2f} loss={ml:8.4f} "
              f"ln_r={lnr:6.3f} |g|_r={gnr:7.4f} cos={cos:.4f} ntilt={nt:6.2f}")
        return g

    print("\n=== gradient impact: blend variant (up-weight-only, the production design) ===")
    h = [None]
    run("baseline", 0.0, z_blend_map, h)
    for b in betas:
        if b: run(f"blend(lam={lam}) up-only", b, z_blend_map, h, upweight_only=True)
    print("-- (reference) old data-variant signed weighting --")
    for b in betas:
        if b: run("data signed", b, variants["data"], h, upweight_only=False)


if __name__ == "__main__":
    main()
