"""Clean student training, cached real risks and per-class RRM updates."""

import torch
import torch.nn.functional as F


def class_images(images, indices):
    """Read unnormalized RGB images from a tensor or a lazy image collection."""
    indices = indices.cpu()
    if torch.is_tensor(images):
        return images.index_select(0, indices.to(images.device))
    return torch.stack([images[i] for i in indices.tolist()])


def normalize(images, mean, std):
    mean = torch.as_tensor(mean, device=images.device, dtype=images.dtype)
    std = torch.as_tensor(std, device=images.device, dtype=images.dtype)
    return (images - mean.view(1, -1, 1, 1)) / std.view(1, -1, 1, 1)


def decode_views(crops, size):
    """Upsample raw quadrant crops to the full image size used by the decoder."""
    return F.interpolate(crops, size=size, mode="bilinear", align_corners=False)


def raw_views(canvases, ids):
    """Decode arbitrary quadrant IDs (top left, top right, bottom left, bottom right)."""
    _, channels, height, width = canvases.shape
    if height % 2 or width % 2:
        raise ValueError("Canvas height and width must both be even.")
    tiles = canvases.reshape(-1, channels, 2, height // 2, 2, width // 2)
    tiles = tiles.permute(0, 2, 4, 1, 3, 5)
    quadrant = ids % 4
    selected = tiles[ids // 4, quadrant // 2, quadrant % 2]
    return decode_views(selected, (height, width))


def decode(canvases, mean, std):
    """Convert B stored canvases to 4B normalized images, in parent-major order."""
    ids = torch.arange(4 * len(canvases), device=canvases.device)
    return normalize(raw_views(canvases, ids), mean, std)


def fit_stage_student(student, canvases, cfg, rng):
    """Fit and freeze a new model on the stage-start snapshot, using clean SGD."""
    student.train()
    optimizer = torch.optim.SGD(student.parameters(), lr=cfg["student_lr"],
                                momentum=cfg["student_momentum"],
                                weight_decay=cfg["student_weight_decay"])
    classes, ipc = canvases.shape[:2]
    flat = canvases.detach().flatten(0, 1)
    for _ in range(cfg["student_epochs"]):
        order = torch.randperm(classes * ipc * 4, generator=rng)
        for ids in order.split(cfg["batch_size"]):
            ids = ids.to(flat.device)
            inputs = normalize(raw_views(flat, ids), cfg["mean"], cfg["std"])
            targets = ids // (4 * ipc)
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(student(inputs), targets).backward()
            optimizer.step()
    student.zero_grad(set_to_none=True)
    return student.requires_grad_(False).eval()


@torch.no_grad()
def _query_losses(models, images, ids, label, cfg, device):
    parts = []
    for batch in ids.split(cfg["batch_size"]):
        x = normalize(class_images(images, batch).to(device), cfg["mean"], cfg["std"])
        y = torch.full((len(x),), label, device=device, dtype=torch.long)
        parts.append(torch.stack([F.cross_entropy(m(x), y, reduction="none") for m in models]))
    return torch.cat(parts, dim=1)


@torch.no_grad()
def stage_targets(models, images, class_indices, cfg, rng, device):
    """Each member sees exactly the same Q queries, sampled with replacement."""
    real_means, samples, losses = [], [], []
    for c, indices in enumerate(class_indices):
        ids = indices[torch.randint(len(indices), (cfg["queries"],), generator=rng)]
        risk = _query_losses(models, images, ids, c, cfg, device)
        real_means.append(risk.mean(dim=1).cpu())
        samples.append(ids)
        losses.append(risk.cpu())
    return torch.stack(real_means), samples, losses


def query_block_errors(initialization_ids, stage_ids, stage_gaps):
    """Reconstruct Fig. 4(c) from cached student-0 minus reference CE gaps.

    Blocks use the ordered stage-one draws, preserving repetitions. The
    comparison uses each distinct eligible image from later stages once.
    All IDs index the same real training split.
    """
    sampling = {"initialization_ids": [ids.tolist() for ids in initialization_ids],
                "stage_query_ids": [[ids.tolist() for ids in stage] for stage in stage_ids],
                "heldout_ids": []}
    sizes = [size for size in (8, 16, 32) if size <= len(stage_ids[0][0])]
    if len(stage_ids) < 2 or not sizes:
        sampling["unavailable_reason"] = "Query-block comparison requires at least two stages and eight first-stage draws."
        return [], sampling

    errors = {size: [] for size in sizes}
    for c, sources in enumerate(initialization_ids):
        later_ids = torch.cat([stage[c] for stage in stage_ids[1:]])
        later_gaps = torch.cat([stage[c] for stage in stage_gaps[1:]])
        order = later_ids.argsort(stable=True)
        ordered_ids = later_ids[order]
        keep = ~torch.isin(ordered_ids, torch.cat((sources, stage_ids[0][c])))
        keep[1:] &= ordered_ids[1:] != ordered_ids[:-1]
        sampling["heldout_ids"].append(ordered_ids[keep].tolist())
        if not keep.any():
            continue
        target = later_gaps[order[keep]].mean()
        first_gaps = stage_gaps[0][c][:32]
        for size in sizes:
            blocks = first_gaps[:len(first_gaps) // size * size].reshape(-1, size)
            errors[size].append((blocks.mean(dim=1) - target).abs().mean().item())

    missing = [c for c, ids in enumerate(sampling["heldout_ids"]) if not ids]
    if missing:
        sampling["unavailable_reason"] = f"No eligible later-stage query in classes {missing}."
        return [], sampling
    rows = [{"queries": size, "mean_absolute_pair_gap_error": sum(values) / len(values),
             "per_class_error": values} for size, values in errors.items()]
    return rows, sampling


def update_class(models, targets, base, residual, optimizer, class_index, cfg):
    """Differentiate the selected matching objective and the reference anchor.

    Compute each member's loss once. Keep input derivatives only when a member
    can still determine the final gradient. This releases a learner's activations
    before evaluating the next model, including for large class canvases.
    """
    decoded = decode((base + residual).clamp(0, 1), cfg["mean"], cfg["std"])
    inputs = decoded.detach().requires_grad_(True)
    labels = torch.full((len(inputs),), class_index, dtype=torch.long, device=inputs.device)
    low, high, largest = float("inf"), -float("inf"), -1.0
    matching = cfg["matching"]
    members = models[:1] if matching == "anchor-only" else models
    for model_index, model in enumerate(members):
        loss = F.cross_entropy(model(inputs), labels)
        loss_value = loss.detach().item()
        error = loss_value - targets[model_index].item()
        if model_index == 0:
            reference_error = error
        if matching == "relative":
            wins = error < low or error > high
        elif matching == "reference-pairs":
            score = error - reference_error
            wins = model_index > 0 and abs(score) > largest
        elif matching == "absolute":
            score = error
            wins = abs(score) > largest
        else:
            wins = matching == "mean-pairs"
        if wins or model_index == 0:
            grad, = torch.autograd.grad(loss, inputs)
        if model_index == 0:
            anchor, anchor_grad = loss_value, grad
        if matching == "relative":
            if error < low:
                low, low_id, low_grad = error, model_index, grad
            if error > high:
                high, high_id, high_grad = error, model_index, grad
        elif matching == "mean-pairs":
            # Average squared differences over all unordered pairs = 2 times
            # the sample variance. Centering cancels in both the value and
            # its derivative, so we can accumulate gradients one model at a time.
            centered = error - reference_error
            if model_index == 0:
                sum_errors = sum_squares = 0.0
                sum_grads = torch.zeros_like(grad)
                weighted_grads = torch.zeros_like(grad)
            sum_errors += centered
            sum_squares += centered * centered
            sum_grads.add_(grad)
            weighted_grads.add_(grad, alpha=centered)
        elif wins:
            largest, signed, worst, worst_grad = abs(score), score, model_index, grad
        del loss
    if matching == "relative":
        spread = high - low
        term, indices = spread ** 2, [low_id, high_id]
        gradient = 2 * spread * (high_grad - low_grad)
        if low_id == high_id:
            # Every error is equal. Any distinct pair maximizes the zero penalty.
            indices = [0, 1]
    elif matching == "absolute":
        term, indices = signed ** 2, [worst]
        gradient = 2 * signed * worst_grad
    elif matching == "reference-pairs":
        term, indices = signed ** 2, [0, worst]
        gradient = 2 * signed * (worst_grad - anchor_grad)
    elif matching == "mean-pairs":
        n = len(members)
        mean_error = sum_errors / n
        term = 2 * max(0.0, sum_squares - sum_errors * mean_error) / (n - 1)
        gradient = 4 * (weighted_grads - mean_error * sum_grads) / (n - 1)
        indices = []
    elif matching == "anchor-only":
        term, indices = 0.0, []
        gradient = torch.zeros_like(anchor_grad)
    else:
        raise ValueError(f"Unknown matching objective: {matching}")
    optimizer.zero_grad(set_to_none=True)
    decoded.backward(gradient + cfg["anchor_weight"] * anchor_grad)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return anchor, term, indices


@torch.no_grad()
def measure_stage_zero(models, base, residual, cfg, scan):
    """Class-averaged synthetic CE of the fixed reference and stage-zero student."""
    sums = base.new_zeros(2)
    for c in range(len(base)):
        x = decode((base[c] + residual[c]).clamp(0, 1), cfg["mean"], cfg["std"])
        y = torch.full((len(x),), c, device=x.device, dtype=torch.long)
        sums += torch.stack([F.cross_entropy(model(x), y) for model in models])
    reference, student = (sums / len(base)).tolist()
    return {"scan": scan, "reference_loss": reference, "student_loss": student}
