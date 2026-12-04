"""Train a tag-id classifier on synthetic crops.

The classifier is a fallback reader: it is asked only about boxes the AprilTag
decoder refused, so the figure of merit is not accuracy but *coverage at a
precision floor* -- what fraction of inputs it can answer while being right
99% of the time.

Training only.  The architectures and the codeword decoding are runtime code
and live in :mod:`yoto.tag_model`, so ``detect`` can load a checkpoint without
importing anything from ``tuning``.
"""

from __future__ import annotations

import contextlib
import functools
import json
import logging
import os
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ParamSpec, TypeVar

import numpy as np
from tqdm import tqdm

from yoto.tag_model import build_model, codebook_bits, decode_bits, is_bit_arch

logger = logging.getLogger(__name__)

TARGET_PRECISION = 0.99

# Patience mode: how hard to cut the LR on a plateau, and how much gain in
# coverage@99 counts as progress rather than run-to-run jitter.
PLATEAU_LR_FACTOR = 0.3
PLATEAU_MIN_GAIN = 1e-4
# WSD: share of the budget spent warming up to the plateau LR.
WSD_WARMUP_FRAC = 0.03


def coverage_at_precision(
    confidence: np.ndarray,
    correct: np.ndarray,
    target: float = TARGET_PRECISION,
) -> tuple[float, float]:
    """Largest share of inputs answerable at ``target`` precision.

    Returns ``(coverage, confidence_threshold)``.
    """
    if confidence.size == 0:
        return 0.0, 1.0
    order = np.argsort(-confidence, kind="stable")
    hits = correct[order].astype(np.float64)
    running = np.cumsum(hits) / np.arange(1, hits.size + 1)
    ok = np.flatnonzero(running >= target)
    if ok.size == 0:
        return 0.0, 1.0
    last = int(ok[-1])
    return (last + 1) / confidence.size, float(confidence[order][last])


def worst_confusions(
    pred: np.ndarray, true: np.ndarray, k: int = 10
) -> list[tuple[int, int, int]]:
    """The k most frequent ``(true, predicted)`` mistakes."""
    bad = pred != true
    if not bad.any():
        return []
    pairs, counts = np.unique(
        np.stack([true[bad], pred[bad]]), axis=1, return_counts=True
    )
    order = np.argsort(-counts)[:k]
    return [(int(pairs[0, i]), int(pairs[1, i]), int(counts[i])) for i in order]


@dataclass
class PoolPaths:
    """Where a generated pool lives."""

    train: Path
    val: Path
    real_val: Path | None = None


def _loader(
    images: np.ndarray,
    labels: np.ndarray,
    batch: int,
    shuffle: bool,
    seed: int | None = None,
) -> Any:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    with warnings.catch_warnings():
        # The pool is a read-only memmap; nothing ever writes to the tensor.
        warnings.filterwarnings("ignore", "The given NumPy array is not writable")
        x = torch.from_numpy(np.ascontiguousarray(images)).unsqueeze(1)
    y = torch.from_numpy(labels.astype(np.int64))
    # Without an explicit generator the shuffle draws on the global torch RNG,
    # so two runs of the same pool see different batch orders.
    gen = None
    if shuffle and seed is not None:
        gen = torch.Generator().manual_seed(seed)
    return DataLoader(
        TensorDataset(x, y),
        batch_size=batch,
        shuffle=shuffle,
        num_workers=0,
        generator=gen,
    )


def _forward(model: Any, x: Any, tta: bool) -> Any:
    """Forward pass, optionally averaging logits over the four 90 turns.

    A tag is square, so a 90 turn is a symmetry of the input domain: the
    four views carry the same evidence and averaging them cancels part of
    the orientation noise.  Costs 4x, on a model that runs in 6 s per video.
    """
    import torch

    if not tta:
        return model(x)
    out = None
    for k in range(4):
        logits = model(torch.rot90(x, k, dims=(2, 3)))
        out = logits if out is None else out + logits
    return out / 4.0


def _evaluate(
    model: Any,
    loader: Any,
    device: Any,
    bits: Any = None,
    no_tag_label: int | None = None,
    tta: bool = False,
    fast: bool = False,
) -> dict[str, Any]:
    import contextlib

    import torch

    amp = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if fast
        else contextlib.nullcontext()
    )
    model.eval()
    conf, pred, true = [], [], []
    bit_hits = bit_total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True).float().div_(255.0).sub_(0.5)
            if fast:
                x = x.contiguous(memory_format=torch.channels_last)
            with amp:
                logits = _forward(model, x, tta)
            logits = logits.float()
            if bits is not None:
                d = decode_bits(logits, bits)
                p, c = d.tag_id, d.confidence
                # Codeword accuracy needs ~all 36 bits right at once, so it is
                # a step function of the quantity actually being learned.  Mean
                # bit accuracy is the smooth version, for monitoring.
                n_ids = bits.shape[0]
                yd = y.to(device, non_blocking=True)
                keep = yd < n_ids
                if bool(keep.any()):
                    hard = (logits[keep, :-1] > 0).float()
                    bit_hits += int((hard == bits[yd[keep]]).sum().item())
                    bit_total += int(hard.numel())
            else:
                probs = torch.softmax(logits, dim=1)
                c, p = probs.max(dim=1)
            conf.append(c.cpu().numpy())
            pred.append(p.cpu().numpy())
            true.append(y.numpy())
    confidence = np.concatenate(conf)
    predicted = np.concatenate(pred)
    actual = np.concatenate(true)

    stats: dict[str, Any] = {}
    if no_tag_label is not None:
        neg = actual == no_tag_label
        if neg.any():
            # A bit head has no no-tag class, so "rejected" means it fell
            # below the operating threshold; scored separately either way.
            stats["n_no_tag"] = int(neg.sum())
            stats["no_tag_median_conf"] = float(np.median(confidence[neg]))
            actual_pos, predicted_pos = actual[~neg], predicted[~neg]
            confidence_pos = confidence[~neg]
        else:
            actual_pos, predicted_pos, confidence_pos = actual, predicted, confidence
    else:
        actual_pos, predicted_pos, confidence_pos = actual, predicted, confidence

    if bit_total:
        stats["bit_accuracy"] = bit_hits / bit_total
    correct = predicted_pos == actual_pos
    coverage, threshold = coverage_at_precision(confidence_pos, correct)
    stats.update(
        {
            "accuracy": float(correct.mean()) if correct.size else 0.0,
            "coverage_at_99": coverage,
            "threshold_at_99": threshold,
            "confusions": worst_confusions(predicted_pos, actual_pos),
            "n": int(correct.size),
        }
    )
    if "no_tag_median_conf" in stats:
        neg = actual == no_tag_label
        # A softmax head rejects by predicting the no-tag class; a bit head
        # has no such class and rejects by falling below the threshold.
        # Either way a false accept is a no-tag crop given a real id.
        accepted = (confidence[neg] > threshold) & (predicted[neg] != no_tag_label)
        stats["no_tag_false_accept"] = float(accepted.mean())
    return stats


_P = ParamSpec("_P")
_R = TypeVar("_R")


def _restores_backend_switches(fn: Callable[_P, _R]) -> Callable[_P, _R]:
    """Put back the cuDNN / TF32 switches *fn* turns on for training.

    They are process-wide.  cuDNN autotuning left on re-tunes for every new
    input shape, and inference batches change size every call: calibration
    run in the same process after training measured 16x slower.
    """

    @functools.wraps(fn)
    def run(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        import torch

        cudnn, matmul = torch.backends.cudnn, torch.backends.cuda.matmul
        saved = (cudnn.benchmark, cudnn.allow_tf32, matmul.allow_tf32)
        try:
            return fn(*args, **kwargs)
        finally:
            cudnn.benchmark, cudnn.allow_tf32, matmul.allow_tf32 = saved

    return run


@_restores_backend_switches
def train_classifier(
    pool_dir: str | Path,
    out_path: str | Path,
    arch: str = "smallcnn",
    epochs: int = 12,
    batch: int = 256,
    lr: float = 3e-4,
    label_smoothing: float = 0.05,
    real_val_dir: str | Path | None = None,
    device_str: str = "cuda",
    tta: bool = False,
    seed: int = 0,
    patience: int | None = None,
    schedule: str = "onecycle",
    cooldown_epochs: int = 5,
    ema_decay: float | None = None,
    monitor: str = "coverage_at_99",
    fast: bool = True,
) -> dict[str, Any]:
    """Train on a generated pool and report coverage at 99% precision.

    ``patience`` stops the run once ``coverage_at_99`` has not improved for
    that many epochs, which makes ``epochs`` a cap rather than the budget.
    It also switches the schedule: ``OneCycleLR`` stretches its anneal over
    exactly ``epochs``, so breaking out of it would leave the LR mid-ramp.

    ``schedule`` picks the shape:

    ``onecycle``
        One rise and fall pinned to ``epochs`` -- the LR is a function of the
        clock, so the budget has to be right up front.
    ``wsd``
        Warmup, then a constant plateau, then a short decay to zero.  The
        plateau is budget-free: the decay is triggered when ``monitor`` stops
        improving, so ``epochs`` is only a cap.
    ``plateau``
        ``ReduceLROnPlateau`` plus early stopping, the classic pairing.

    ``monitor`` names the metric patience and the cooldown trigger watch;
    ``bit_accuracy`` is smooth where ``coverage_at_99`` is a step function.
    ``ema_decay`` keeps an exponential moving average of the weights and
    evaluates that instead, which makes the final weights far less sensitive
    to where the run happened to stop.

    ``fast`` turns on bf16 autocast, ``channels_last``, TF32, cuDNN
    autotuning, ``torch.compile`` and a device-resident pool.  Measured at
    2.55x on an RTX 4090, most of it from ``channels_last`` -- the trunk
    holds 12x12 feature maps through two stride-1 blocks, so it is bound by
    activation layout rather than by arithmetic.  bf16 keeps fp32's exponent
    range, so no loss scaling is involved.
    """
    import time

    import torch

    torch.manual_seed(seed)
    use_cuda = torch.cuda.is_available() and device_str.startswith("cuda")
    fast = bool(fast) and use_cuda
    if fast:
        # Input shape is fixed, so letting cuDNN autotune its algorithms is
        # free; TF32 and bf16 cost precision the metric cannot resolve.
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    pool = Path(pool_dir)
    meta = json.loads((pool / "train" / "dataset.json").read_text())
    n_classes = int(meta.get("n_classes") or int(meta["max_tag_id"]) + 1)
    no_tag_label = meta.get("no_tag_label")
    n_ids = int(meta["max_tag_id"]) + 1

    xtr = np.load(pool / "train" / "images.npy", mmap_mode="r")
    ytr = np.load(pool / "train" / "labels.npy")
    xva = np.load(pool / "val" / "images.npy", mmap_mode="r")
    yva = np.load(pool / "val" / "labels.npy")

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    bit_head = is_bit_arch(arch)
    bits_np = codebook_bits(meta["family"], n_ids) if bit_head else None
    bits = torch.from_numpy(bits_np).to(device) if bit_head else None
    model = build_model(arch, n_classes, nbits=bits_np.shape[1] if bit_head else 36).to(
        device
    )
    raw_model = model
    if fast:
        model = model.to(memory_format=torch.channels_last)
        raw_model = model
        # mode="reduce-overhead" (CUDA graphs) reuses output buffers between
        # replays, which collides with holding the loss for accumulation; it
        # measured +3%, not worth the aliasing hazard.
        model = torch.compile(model)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    ce = torch.nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    bce = torch.nn.BCEWithLogitsLoss(reduction="none")

    train_loader = (
        None if fast else _loader(np.asarray(xtr), ytr, batch, True, seed=seed)
    )
    val_loader = _loader(np.asarray(xva), yva, batch, False)
    peak_lr = lr * 10
    steps_per_epoch = int(xtr.shape[0]) // batch if fast else len(train_loader)
    sched: Any = None
    step_per_batch = schedule == "onecycle"
    if schedule == "onecycle":
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=peak_lr, total_steps=epochs * steps_per_epoch
        )
    elif schedule == "plateau":
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt,
            mode="max",
            factor=PLATEAU_LR_FACTOR,
            patience=max(1, (patience or 4) // 2),
        )
    elif schedule != "wsd":
        raise ValueError(f"unknown schedule {schedule!r}")

    warmup_steps = max(1, int(WSD_WARMUP_FRAC * epochs * steps_per_epoch))
    cooldown_steps = max(1, cooldown_epochs * steps_per_epoch)
    cooldown_from: int | None = None

    def wsd_lr(step: int) -> float:
        """Warmup to the plateau, hold, then decay to zero once triggered."""
        if step < warmup_steps:
            return peak_lr * (step + 1) / warmup_steps
        if cooldown_from is None:
            return peak_lr
        done = (step - cooldown_from) / cooldown_steps
        return peak_lr * max(0.0, 1.0 - done)

    def loss_of(logits: Any, y: Any) -> Any:
        if not bit_head:
            return ce(logits, y)
        # A no-tag sample has no codeword, so its bit targets are masked out
        # and it supervises the is-a-tag logit alone.
        is_tag = (y < n_ids).float()
        safe = torch.clamp(y, max=n_ids - 1)
        target = bits[safe]
        bit_loss = bce(logits[:, :-1], target).mean(dim=1)
        tag_loss = bce(logits[:, -1], is_tag)
        return (bit_loss * is_tag).sum() / is_tag.sum().clamp(min=1.0) + tag_loss.mean()

    history: list[dict[str, Any]] = []
    t_start = time.time()
    epoch_times: list[float] = []
    best_score = -1.0
    best_epoch = -1
    best_state: dict[str, Any] | None = None
    stale = 0
    global_step = 0
    ema_model = None
    if ema_decay:
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

        # use_buffers keeps the BatchNorm running stats averaged too, so the
        # EMA weights are usable without a separate update_bn pass.
        ema_model = AveragedModel(
            raw_model, multi_avg_fn=get_ema_multi_avg_fn(ema_decay), use_buffers=True
        )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    if fast:
        # The pool is 659 MB of uint8 for 300k crops; holding it on the device
        # removes the per-batch host gather, which is 0.94 of the 13.2 s epoch.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "The given NumPy array is not writable")
            xtr_dev = (
                torch.from_numpy(np.ascontiguousarray(xtr)).unsqueeze(1).to(device)
            )
        ytr_dev = torch.from_numpy(ytr.astype(np.int64)).to(device)
        shuffle_gen = torch.Generator(device=device).manual_seed(seed)

        def train_batches() -> Any:
            order = torch.randperm(
                xtr_dev.shape[0], device=device, generator=shuffle_gen
            )
            # Full batches only: a short tail would retrigger compilation.
            for i in range(0, xtr_dev.shape[0] - batch + 1, batch):
                sel = order[i : i + batch]
                yield xtr_dev[sel], ytr_dev[sel]

    else:
        host_loader = train_loader
        assert host_loader is not None

        def train_batches() -> Any:
            for xb, yb in host_loader:
                yield xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)

    amp = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if fast
        else contextlib.nullcontext()
    )
    bar = tqdm(
        range(epochs),
        desc=f"train s{seed}",
        unit="epoch",
        disable=bool(os.environ.get("YOTO_NO_PROGRESS")),
    )
    for epoch in bar:
        t_epoch = time.time()
        model.train()
        # Accumulated on device: float(loss) every step would force 1171
        # synchronisations per epoch and stall the pipeline.
        total = torch.zeros((), device=device, dtype=torch.float32)
        seen = 0
        for x, y in train_batches():
            x = x.float().div_(255.0).sub_(0.5)
            if fast:
                x = x.contiguous(memory_format=torch.channels_last)
            opt.zero_grad(set_to_none=True)
            with amp:
                loss = loss_of(model(x), y)
            loss.backward()
            opt.step()
            if step_per_batch:
                sched.step()
            elif schedule == "wsd":
                for grp in opt.param_groups:
                    grp["lr"] = wsd_lr(global_step)
            global_step += 1
            if ema_model is not None:
                ema_model.update_parameters(raw_model)
            total += loss.detach().float() * y.numel()
            seen += int(y.numel())
        torch.cuda.synchronize() if device.type == "cuda" else None
        epoch_times.append(time.time() - t_epoch)
        scored = model if ema_model is None else ema_model.module
        stats = _evaluate(scored, val_loader, device, bits, no_tag_label, tta, fast)
        stats["epoch"] = epoch
        stats["train_loss"] = float(total) / max(seen, 1)
        history.append(stats)
        bar.set_postfix(
            loss=f"{stats['train_loss']:.4f}",
            acc=f"{stats['accuracy']:.4f}",
            cov99=f"{stats['coverage_at_99']:.4f}",
        )
        logger.debug(
            "epoch %d (%.1fs) loss %.4f  synth-val acc %.4f  coverage@99 %.4f",
            epoch,
            epoch_times[-1],
            stats["train_loss"],
            stats["accuracy"],
            stats["coverage_at_99"],
        )
        score = float(stats.get(monitor, stats["coverage_at_99"]))
        if schedule == "plateau":
            sched.step(score)
        # Keep the best epoch rather than the last: with patience the run can
        # stop after several worse ones, and even a completed OneCycle can end
        # just off its peak.
        if score > best_score + PLATEAU_MIN_GAIN:
            best_score, best_epoch, stale = score, epoch, 0
            keep = raw_model if ema_model is None else ema_model.module
            best_state = {
                k: v.detach().cpu().clone() for k, v in keep.state_dict().items()
            }
        elif best_score <= 0.0:
            # Training sits at chance for a few epochs before it ignites, and
            # coverage@99 is flat at zero throughout.  Starting the patience
            # clock there would kill the run before it ever learns, so the
            # clock only starts once the metric has moved at all.
            stale = 0
        else:
            stale += 1

        # wsd: the plateau runs until progress stops, then the short decay
        # starts; the run ends when that decay has finished.
        if schedule == "wsd":
            forced = epoch >= epochs - cooldown_epochs - 1
            if (
                cooldown_from is None
                and best_score > 0.0
                and (forced or (patience is not None and stale >= patience))
            ):
                cooldown_from = global_step
                logger.info(
                    "cooldown from epoch %d (%s %.4f, %s)",
                    epoch + 1,
                    monitor,
                    best_score,
                    "budget cap" if forced else f"{monitor} flat for {stale}",
                )
            elif cooldown_from is not None and (
                global_step - cooldown_from >= cooldown_steps
            ):
                logger.info("cooldown complete at epoch %d", epoch)
                break
        elif patience is not None and stale >= patience and best_score > 0.0:
            logger.info(
                "early stop at epoch %d: %s flat for %d epochs "
                "(best %.4f at epoch %d)",
                epoch,
                monitor,
                stale,
                best_score,
                best_epoch,
            )
            break

    bar.close()

    # The EMA weights are the point of the EMA, so they are what gets kept;
    # otherwise fall back to the best raw epoch.
    if ema_model is not None:
        model = raw_model = ema_model.module
    elif best_state is not None and best_epoch != len(history) - 1:
        logger.info("restoring epoch %d (%s %.4f)", best_epoch, monitor, best_score)
        raw_model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    train_seconds = time.time() - t_start
    result: dict[str, Any] = {
        "arch": arch,
        "tta": tta,
        "epochs": epochs,
        "epochs_run": len(history),
        "seed": seed,
        "patience": patience,
        "schedule": schedule,
        "ema_decay": ema_decay,
        "fast": fast,
        "monitor": monitor,
        "best_epoch": best_epoch,
        "gpu_peak_mb": (
            torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0.0
        ),
        "n_classes": n_classes,
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "train_seconds": train_seconds,
        "sec_per_epoch": float(np.mean(epoch_times)),
        "samples_per_sec": len(ytr) * epochs / train_seconds,
        "pool": meta,
        "synth_val": history[best_epoch] if best_epoch >= 0 else history[-1],
        "history": [{k: v for k, v in h.items() if k != "confusions"} for h in history],
    }

    if real_val_dir is not None and Path(real_val_dir, "images.npy").is_file():
        xr = np.load(Path(real_val_dir) / "images.npy")
        yr = np.load(Path(real_val_dir) / "labels.npy")
        t = time.time()
        result["real_val"] = _evaluate(
            model, _loader(xr, yr, batch, False), device, bits, no_tag_label, tta, fast
        )
        result["real_val"]["infer_crops_per_sec"] = len(yr) / (time.time() - t)
        logger.info(
            "real crops: acc %.4f  coverage@99 %.4f  n=%d",
            result["real_val"]["accuracy"],
            result["real_val"]["coverage_at_99"],
            result["real_val"]["n"],
        )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": raw_model.state_dict(),
            "arch": arch,
            "n_classes": n_classes,
            "n_ids": n_ids,
            "no_tag_label": no_tag_label,
            "bit_head": bit_head,
            "tta": tta,
            "input_px": int(meta["out_px"]),
            "family": meta["family"],
            "metrics": {k: v for k, v in result.items() if k != "history"},
        },
        out,
    )
    (out.with_suffix(".json")).write_text(json.dumps(result, indent=1) + "\n")
    return result
