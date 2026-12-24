
import torch
import os
import json
import math


def _compute_graph_size_normalizer(graphs, device):
    normalizers = []
    for g in graphs:
        num_nodes = float(g.number_of_nodes()) if hasattr(g, 'number_of_nodes') else 0.0
        num_edges = float(g.number_of_edges()) if hasattr(g, 'number_of_edges') else 0.0
        normalizers.append(max(num_nodes + num_edges, 1.0))
    return torch.tensor(normalizers, device=device).float()


def _get_graph_sft_weight(graph, args):
    if getattr(args, 'disable_sft_weight', False):
        return 1.0
    if hasattr(graph, 'sft_weight'):
        try:
            return float(getattr(graph, 'sft_weight'))
        except (TypeError, ValueError):
            return 1.0
    if hasattr(graph, 'graph') and hasattr(graph.graph, 'get'):
        try:
            return float(graph.graph.get('sft_weight', 1.0))
        except (TypeError, ValueError):
            return 1.0
    return 1.0


def _get_transformed_sft_weight(graph, args):
    weight = max(float(_get_graph_sft_weight(graph, args)), 1e-8)
    power = float(getattr(args, 'sft_prior_weight_power', 1.0))
    if abs(power - 1.0) > 1e-8:
        weight = weight ** power

    clip_min = getattr(args, 'sft_prior_weight_clip_min', None)
    clip_max = getattr(args, 'sft_prior_weight_clip_max', None)
    if clip_min is not None:
        weight = max(weight, float(clip_min))
    if clip_max is not None:
        weight = min(weight, float(clip_max))
    return max(weight, 1e-8)


def _build_role_weight_context(args, model):
    """Build per-token node/edge weight lookups from a role-weight profile.

    Returns None (=> original unweighted path) unless a profile is provided AND at
    least one beta is non-zero. Default behaviour is therefore unchanged.
    """
    profile_path = getattr(args, 'role_weight_profile', None)
    beta_node = float(getattr(args, 'role_weight_beta_node', 0.0) or 0.0)
    beta_edge = float(getattr(args, 'role_weight_beta_edge', 0.0) or 0.0)
    # Edge-utility loss reweighting lives inside the model (per-edge src*dst) but needs
    # the per-node terms path, so the context must be non-None when it is enabled even
    # without a role-weight profile.
    edge_util_on = abs(float(getattr(args, 'edge_util_loss_weight', 0.0) or 0.0)) > 1e-12
    edge_budget_on = abs(float(getattr(args, 'edge_budget_lambda', 0.0) or 0.0)) > 1e-12
    if (not edge_util_on and not edge_budget_on
            and (not profile_path or (abs(beta_node) < 1e-12 and abs(beta_edge) < 1e-12))):
        return None

    if profile_path:
        with open(profile_path, 'r', encoding='utf-8') as fh:
            profile = json.load(fh)
    else:
        profile = {}
    variant = getattr(args, 'role_weight_node_variant', 'data')
    # Node-weight scalar by variant:
    #   'data'/'fixed' -> single-node usefulness (z_node_*)
    #   'coop_hard'    -> hard-subset outgoing correction (z_coop_hard, dst was wrong)
    #   'blend'        -> (1-lambda)*competence + lambda*hard-rescue, re-standardised
    lam = float(getattr(args, 'role_weight_coop_lambda', 0.5) or 0.0)
    if variant == 'blend':
        z_comp = profile.get('z_comp', {})
        z_hard = profile.get('z_coop_hard', {})
        keys = set(z_comp) | set(z_hard)
        raw = {r: (1.0 - lam) * float(z_comp.get(r, 0.0)) + lam * float(z_hard.get(r, 0.0)) for r in keys}
        if raw:
            vals = list(raw.values())
            mu = sum(vals) / len(vals)
            sd = (sum((v - mu) ** 2 for v in vals) / len(vals)) ** 0.5 or 1.0
            z_node = {r: (v - mu) / sd for r, v in raw.items()}
        else:
            z_node = {}
    elif variant == 'coop_hard':
        z_node = profile.get('z_coop_hard', {})
    else:
        z_node = profile.get(f'z_node_{variant}', {})
    z_edge = profile.get('z_edge_synergy', {})
    upweight_only = bool(getattr(args, 'role_weight_upweight_only', False))
    norm_mode = getattr(args, 'role_weight_norm', 'per_graph')

    role_mapping = getattr(args, 'role_mapping', None) or getattr(model, 'role_to_id', None)
    if not role_mapping:
        raise ValueError("role_weight_profile set but args.role_mapping is unavailable.")
    len_node_vec = len(role_mapping) + 2  # roles + START + END

    device = args.device

    def lookup(zmap, beta):
        vec = torch.ones(len_node_vec, dtype=torch.float32, device=device)
        if abs(beta) < 1e-12:
            return vec
        for role, tok_id in role_mapping.items():
            if role in zmap:
                z = float(zmap[role])
                if upweight_only:
                    z = max(0.0, z)   # only boost; never suppress -> preserves role diversity
                vec[int(tok_id)] = 1.0 + beta * z
        return vec

    return {
        'node_lookup': lookup(z_node, beta_node),
        'edge_lookup': lookup(z_edge, beta_edge),
        'beta_node': beta_node,
        'beta_edge': beta_edge,
        'upweight_only': upweight_only,
        'norm_mode': norm_mode,
        'variant': variant,
    }


def _mean1_norm(w, mask):
    """Per-graph mean-1 renormalisation over valid positions (preserves loss magnitude)."""
    w = w * mask + (1.0 - mask)
    denom = (w * mask).sum(1) / mask.sum(1).clamp_min(1.0)
    return w / denom.unsqueeze(1).clamp_min(1e-8)


def _forward_logprobs(model, graphs, task_embedding, args, rw_ctx):
    """Return (log_probs, role_accuracy). Identical to model(...) unless rw_ctx is set,
    in which case node-role and edge-dst-role reweighting is applied to the NLL."""
    if rw_ctx is None:
        return model(graphs, task_embedding)

    terms, _ = model(graphs, task_embedding, return_loss_terms=True)
    nll = terms['node_token_nll']
    nmask = terms['node_mask'].float()
    ntgt = terms['node_target']
    sort_indices = terms['sort_indices']
    alpha = terms['alpha']

    # norm_mode='per_graph' renormalizes the weight to mean 1 within each graph;
    # 'none' applies the raw multiplier.
    norm_mode = rw_ctx.get('norm_mode', 'per_graph')
    def _apply_norm(w, mask):
        return _mean1_norm(w, mask) if norm_mode == 'per_graph' else (w * mask + (1.0 - mask))

    rw = _apply_norm(rw_ctx['node_lookup'][ntgt], nmask)
    loss_node = (nll * nmask * rw).sum(1)

    elp = terms['edge_logp_per_node']
    edst = terms['edge_dst_role_per_node'].clamp_min(0)
    emask = terms['edge_node_mask'].float()
    ew = _apply_norm(rw_ctx['edge_lookup'][edst], emask)
    loss_edge = -(elp * emask * ew).sum(1)

    lp_sorted = -(alpha * loss_node + (1.0 - alpha) * loss_edge)

    # Budgeted edge-utility penalty: adds lambda * sum_slot p_has*(1 - mu*u) to the loss.
    edge_budget_lambda = float(getattr(args, 'edge_budget_lambda', 0.0) or 0.0)
    if abs(edge_budget_lambda) > 1e-12 and 'edge_budget_per_node' in terms:
        budget = (terms['edge_budget_per_node'] * emask).sum(1)
        lp_sorted = lp_sorted - edge_budget_lambda * budget
    log_probs = torch.empty_like(lp_sorted)
    log_probs[sort_indices] = lp_sorted
    return log_probs, terms['role_accuracy']


def _get_graph_task_key(graph, fallback_idx):
    for attr in ('dataset_idx', 'question_id', 'task_id', 'task_key'):
        if hasattr(graph, attr):
            value = getattr(graph, attr)
            if value is not None:
                return f"{attr}:{value}"

    graph_meta = getattr(graph, 'graph', None)
    if hasattr(graph_meta, 'get'):
        for key in ('dataset_idx', 'question_id', 'task_id', 'question', 'y'):
            value = graph_meta.get(key)
            if value is not None:
                return f"{key}:{value}"

    return f"fallback:{fallback_idx}"


def _prior_weight_tensor(graphs, args, device):
    weights = [_get_transformed_sft_weight(graph, args) for graph in graphs]
    weight_tensor = torch.tensor(weights, device=device).float().clamp_min(1e-8)
    return weight_tensor.clamp_min(1e-8)


def _build_sft_prior_task_stats(dataloader, args):
    dataset = getattr(dataloader, 'dataset', None)
    graph_list = getattr(dataset, 'graph_list', None)
    if not graph_list:
        return None

    task_weight_sums = {}
    for idx, graph in enumerate(graph_list):
        task_key = _get_graph_task_key(graph, idx)
        task_weight_sums[task_key] = (
            task_weight_sums.get(task_key, 0.0)
            + _get_transformed_sft_weight(graph, args)
        )
    num_tasks = len(task_weight_sums)
    if num_tasks <= 0:
        return None
    return {
        'task_weight_sums': task_weight_sums,
        'num_graphs': len(graph_list),
        'num_tasks': num_tasks,
        'scale': float(len(graph_list)) / float(num_tasks),
    }


def _sft_loss_from_graph_logprobs(graphs, log_probs, args, prior_task_stats=None):
    weight_tensor = _prior_weight_tensor(graphs, args, log_probs.device)
    if getattr(args, 'sft_prior_alignment', False):
        if prior_task_stats:
            task_weight_sums = prior_task_stats.get('task_weight_sums', {})
            scale = float(prior_task_stats.get('scale', 1.0))
            aligned_weights = []
            for idx, graph in enumerate(graphs):
                task_key = _get_graph_task_key(graph, idx)
                denom = max(float(task_weight_sums.get(task_key, 1.0)), 1e-8)
                aligned_weights.append(
                    scale * _get_transformed_sft_weight(graph, args) / denom
                )
            aligned_tensor = torch.tensor(
                aligned_weights,
                device=log_probs.device,
            ).float()
            return -torch.mean(log_probs * aligned_tensor)

        task_to_indices = {}
        for idx, graph in enumerate(graphs):
            task_key = _get_graph_task_key(graph, idx)
            task_to_indices.setdefault(task_key, []).append(idx)

        task_losses = []
        for indices in task_to_indices.values():
            index_tensor = torch.tensor(indices, device=log_probs.device).long()
            local_log_probs = log_probs.index_select(0, index_tensor)
            local_weights = weight_tensor.index_select(0, index_tensor)
            local_weights = local_weights / local_weights.sum().clamp_min(1e-8)
            task_losses.append(-(local_log_probs * local_weights).sum())

        return torch.stack(task_losses).mean()

    weight_tensor = weight_tensor / weight_tensor.mean().clamp_min(1e-8)
    return -torch.mean(log_probs * weight_tensor)


def train(args, model, dataloader_train, dataloader_validate=None):
    print('Training model...')

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    gradient_log = []

    if dataloader_validate is None:
        dataloader_validate = dataloader_train

    train_prior_task_stats = _build_sft_prior_task_stats(dataloader_train, args)
    validate_prior_task_stats = _build_sft_prior_task_stats(dataloader_validate, args)

    # Edge-utility loss reweighting: load the per-role strength map onto the model
    # so _compute_edge_terms_per_graph can weight each GT edge by (1-strength[dst])*strength[src].
    edge_util_w = float(getattr(args, 'edge_util_loss_weight', 0.0) or 0.0)
    edge_budget_l = float(getattr(args, 'edge_budget_lambda', 0.0) or 0.0)
    if abs(edge_util_w) > 1e-12 or abs(edge_budget_l) > 1e-12:
        strength_path = getattr(args, 'edge_util_strength_path', None)
        if not strength_path:
            raise ValueError(
                "--edge_util_loss_weight / --edge_budget_lambda is set but "
                "--edge_util_strength_path is missing.")
        with open(strength_path, 'r', encoding='utf-8') as fh:
            model._role_strength = json.load(fh)
        # Utility pivot: fixed 0.5 anchor (the paper's edge-utility pivot u0).
        model._role_util_pivot = 0.5
        if abs(edge_util_w) > 1e-12:
            print(
                f"Edge-utility loss reweighting enabled: beta={edge_util_w}, "
                f"pivot=fixed={model._role_util_pivot:.4f}, "
                f"strength_path={strength_path}, roles={len(model._role_strength)}"
            )
        if abs(edge_budget_l) > 1e-12:
            print(
                f"Budgeted edge-utility penalty enabled: lambda={edge_budget_l}, "
                f"mu={getattr(args, 'edge_budget_util_weight', 1.0)}, "
                f"strength_path={strength_path}, roles={len(model._role_strength)}"
            )
    else:
        model._role_strength = getattr(model, '_role_strength', None)

    role_weight_ctx = _build_role_weight_context(args, model)
    if role_weight_ctx is not None:
        print(
            "Role-reliability loss weighting enabled: "
            f"variant={getattr(args, 'role_weight_node_variant', 'data')}, "
            f"beta_node={role_weight_ctx['beta_node']}, beta_edge={role_weight_ctx['beta_edge']}"
        )
    if getattr(args, 'sft_prior_alignment', False) and train_prior_task_stats:
        print(
            "SFT prior alignment enabled: "
            f"tasks={train_prior_task_stats['num_tasks']}, "
            f"graphs={train_prior_task_stats['num_graphs']}, "
            f"weight_power={getattr(args, 'sft_prior_weight_power', 1.0)}"
        )

    best_validate_loss = float('inf')
    best_epoch = 0

    for epoch in range(args.epochs):
        model.train()
        batch_count = 0
        loss_sum = 0
        role_accuracy_sum = 0

        for graphs in dataloader_train:
            optimizer.zero_grad()

            with torch.autograd.set_detect_anomaly(True):
                # Extract task embeddings from graphs
                task_embeddings = []
                for i, g in enumerate(graphs):
                    if hasattr(g, 'task_embedding'):
                        task_embeddings.append(g.task_embedding)
                    elif 'task_embedding' in g.graph:
                        task_embeddings.append(g.graph['task_embedding'])
                    else:
                        raise ValueError(f"Graph {i} missing task_embedding. Please ensure all graphs have task_embedding attribute or graph['task_embedding'].")

                # Convert to tensors and ensure all are on device
                task_embedding_tensors = []
                for emb in task_embeddings:
                    if isinstance(emb, torch.Tensor):
                        task_embedding_tensors.append(emb.to(args.device))
                    else:
                        task_embedding_tensors.append(torch.tensor(emb, device=args.device).float())

                # Stack all embeddings
                task_embedding = torch.stack(task_embedding_tensors)

                log_ll, batch_role_accuracy = _forward_logprobs(
                    model, graphs, task_embedding, args, role_weight_ctx)
                if getattr(args, 'normalize_graph_loss_by_size', False):
                    size_normalizer = _compute_graph_size_normalizer(graphs, args.device)
                    log_ll = log_ll / size_normalizer
                loss = _sft_loss_from_graph_logprobs(
                    graphs,
                    log_ll,
                    args,
                    train_prior_task_stats,
                )

                role_accuracy_sum += batch_role_accuracy

                if torch.isnan(loss):
                    print('NaN loss detected, skipping batch')
                    continue

                loss.backward()

                grad_norm_sq = 0.0
                for param in model.parameters():
                    if param.grad is None:
                        continue
                    grad_norm_sq += float(param.grad.detach().norm(2).item() ** 2)
                grad_norm = grad_norm_sq ** 0.5

                if args.clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

                optimizer.step()

            loss_sum += loss.item()
            batch_count += 1

        avg_role_accuracy = role_accuracy_sum / batch_count if batch_count > 0 else 0.0

        epoch_loss = loss_sum / batch_count if batch_count > 0 else float('inf')
        print(
            f'Epoch {epoch + 1}/{args.epochs}, Average Training Loss: {epoch_loss:.4f}, Role Prediction Accuracy: {avg_role_accuracy:.2f}%')
        if getattr(args, 'log_gradient_stats', False):
            gradient_log.append({
                'epoch': epoch + 1,
                'avg_training_loss': epoch_loss,
                'avg_role_accuracy': avg_role_accuracy,
                'last_batch_grad_norm_l2': grad_norm if batch_count > 0 else None,
            })

        if dataloader_validate and (epoch + 1) % args.epochs_validate == 0:
            validate_loss, val_role_accuracy = validate(
                args,
                model,
                dataloader_validate,
                validate_prior_task_stats,
                role_weight_ctx,
            )
            print(
                f'Epoch {epoch + 1}/{args.epochs}, Validation Loss: {validate_loss:.4f}, Validation Role Accuracy: {val_role_accuracy:.2f}%')

            if validate_loss < best_validate_loss:
                best_validate_loss = validate_loss
                best_epoch = epoch + 1
                if args.save_model:
                    best_model_path = os.path.join(args.experiment_path, args.model_name)

                    save_content = {
                        'model_state_dict': model.state_dict(),
                        'data_statistics': model.data_statistics,
                        'args': args.__dict__
                    }
                    torch.save(save_content, best_model_path)
                    print(
                        f"Saved best model and statistics to {best_model_path}, Epoch {epoch + 1}, Validation loss: {validate_loss:.4f}")

    if getattr(args, 'log_gradient_stats', False):
        grad_log_path = os.path.join(args.experiment_path, 'gradient_stats.json')
        with open(grad_log_path, 'w') as f:
            json.dump(gradient_log, f, indent=2)
        print(f"Saved gradient statistics to {grad_log_path}")

    print(f'Training completed. Best model at Epoch {best_epoch}, Validation loss: {best_validate_loss:.4f}')


def validate(args, model, dataloader_validate, prior_task_stats=None, rw_ctx=None):
    model.eval()
    loss_sum = 0
    batch_count = 0
    role_accuracy_sum = 0

    with torch.no_grad():
        for batch_idx, batch_graphs in enumerate(dataloader_validate):
            if isinstance(batch_graphs, (list, tuple)):
                if len(batch_graphs) > 0:
                    if isinstance(batch_graphs[0], dict) and 'G' in batch_graphs[0]:
                        batch_graphs = [g['G'] for g in batch_graphs]
                    elif isinstance(batch_graphs, tuple) and isinstance(batch_graphs[0], list):
                        batch_graphs = batch_graphs[0]

            if args.dataset == 'mmlu' or args.dataset_name == 'mmlu':
                batch_graphs = [g for g in batch_graphs if g.number_of_nodes() > 0]
                if not batch_graphs:
                    print(f"Warning: All graphs in validation batch {batch_idx} are empty, skipping")
                    continue

            # Extract task embeddings from graphs
            task_embeddings = []
            for i, g in enumerate(batch_graphs):
                if hasattr(g, 'task_embedding'):
                    task_embeddings.append(g.task_embedding)
                elif 'task_embedding' in g.graph:
                    task_embeddings.append(g.graph['task_embedding'])
                else:
                    raise ValueError(f"Graph {i} in validation batch {batch_idx} missing task_embedding. Please ensure all graphs have task_embedding attribute or graph['task_embedding'].")

            # Convert to tensors and ensure all are on device
            task_embedding_tensors = []
            for emb in task_embeddings:
                if isinstance(emb, torch.Tensor):
                    task_embedding_tensors.append(emb.to(args.device))
                else:
                    task_embedding_tensors.append(torch.tensor(emb, device=args.device).float())

            # Stack all embeddings
            task_embedding = torch.stack(task_embedding_tensors)

            log_probs, batch_role_accuracy = _forward_logprobs(
                model, batch_graphs, task_embedding, args, rw_ctx)
            if getattr(args, 'normalize_graph_loss_by_size', False):
                size_normalizer = _compute_graph_size_normalizer(batch_graphs, args.device)
                log_probs = log_probs / size_normalizer
            loss = _sft_loss_from_graph_logprobs(
                batch_graphs,
                log_probs,
                args,
                prior_task_stats,
            )
            loss_sum += loss.item()
            role_accuracy_sum += batch_role_accuracy
            batch_count += 1

    avg_validate_loss = loss_sum / max(batch_count, 1)
    avg_role_accuracy = role_accuracy_sum / max(batch_count, 1)

    return avg_validate_loss, avg_role_accuracy
