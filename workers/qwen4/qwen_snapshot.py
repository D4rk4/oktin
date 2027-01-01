"""Encode and restore Qwen4 prefix state without replacing live buffer pointers.

Only completed QSA pools and the unfinished group's raw keys are needed.  The
remaining raw rows and derived column layout can be regenerated or overwritten.
The caller must snapshot before a cache miss overwrites the retained prefix.
"""

import mmap

import torch


def prefault(tensor):
    """Populate the CPU mapping before CUDA first touches its pages.

    SHA-256 warms the OS file cache through another descriptor. That does
    not populate page table entries for the fresh SafeTensors mapping.
    Read only inside the tensor, including its unaligned last page.
    """
    if tensor.nbytes < mmap.PAGESIZE or not tensor.is_contiguous():
        return
    data = tensor.view(-1).view(torch.uint8)
    data[::mmap.PAGESIZE].sum()
    data[-1].item()


def copy_from_host(dest, source):
    if dest.is_cuda:
        prefault(source)
    dest.copy_(source)


def _own(source, device):
    dest = torch.empty_like(source, device=device)
    copy_from_host(dest, source)
    return dest


def host_snapshot(tensor):
    """Complete device reads before the live prompt slots can be reused."""
    source = tensor.detach().contiguous()
    if not source.is_cuda or source.nbytes < mmap.PAGESIZE:
        return source.cpu()
    # Have the CPU back the new pages before the first device write.
    dest = torch.zeros_like(source, device="cpu")
    dest.copy_(source)
    return dest


def _position(model, end):
    if type(end) is not int or not 1 <= end <= model.c.context:
        raise ValueError("prefix endpoint is outside the model context")
    if end > len(model.positions.ids):
        raise ValueError("prefix endpoint is outside the position buffer")
    if len(model.layers) != model.c.num_hidden_layers or len(model.c.layer_types) != len(model.layers):
        raise ValueError("invalid model layer layout")


def _attention_span(c, a, end, i):
    r = a.r
    if type(r) is not int or r <= 0 or r != c.indexer_compress_ratio:
        raise ValueError("invalid QSA compression ratio")
    groups, remainder = divmod(end, r)
    blocks = (c.context + r - 1) // r
    kv_shape = (c.context, c.num_key_value_heads, c.head_dim)
    if (a.keys.shape != kv_shape or a.values.shape != kv_shape or a.keys.dtype != a.values.dtype
            or a.raw.shape != ((blocks + 1) * r, c.indexer_head_dim)
            or a.pool.shape != (blocks + 1, c.indexer_head_dim)):
        raise ValueError(f"invalid QSA buffer layout in layer {i}")
    return groups, remainder


def _check_columns(c, a, groups, i):
    if (a.columns.ndim != 2 or a.columns.shape[0] != c.indexer_head_dim
            or a.columns.shape[1] < groups or a.columns.dtype != a.pool.dtype
            or a.columns.device != a.pool.device):
        raise ValueError(f"invalid QSA column layout in layer {i}")


def _attention_views(model, end, indexed):
    """Return the initialized, endpoint-specific portions of every QSA cache."""
    views, columns = {}, []
    c = model.c
    for i, (kind, layer) in enumerate(zip(c.layer_types, model.layers, strict=True)):
        if kind == "linear_attention":
            continue
        a = layer.attn
        groups, remainder = _attention_span(c, a, end, i)
        prefix = f"layer.{i}."
        views[prefix + "keys"] = a.keys[:end]
        views[prefix + "values"] = a.values[:end]
        if indexed:
            views[prefix + "pool"] = a.pool[:groups]
            views[prefix + "raw"] = a.raw[end - remainder:end]
        if indexed and a.columns is not None:
            _check_columns(c, a, groups, i)
            columns.append((a.columns[:, :groups], a.pool[:groups]))
    return views, columns


def _check_tensor(name, value, shape, dtype):
    if (not isinstance(value, torch.Tensor) or value.layout != torch.strided
            or value.device.type == "meta" or tuple(value.shape) != tuple(shape) or value.dtype != dtype):
        raise ValueError(f"invalid prefix tensor {name}")


def _check_checkpoint_output(model, end, result, hidden):
    """Check an in-memory point without knowing its draft's layer selection."""
    c = model.c
    if isinstance(result, torch.Tensor) and result.dtype == torch.float32:
        _check_tensor("result", result, (c.vocab_size,), torch.float32)
        if hidden is not None:
            raise ValueError("non-draft prefix cannot have draft features")
        return
    _check_tensor("result", result, (1,), torch.long)
    _check_draft_features(c, end, hidden, len(model.layers))


def _check_draft_features(c, end, hidden, depth):
    if (not isinstance(hidden, torch.Tensor) or hidden.ndim not in (2, 3)
            or not 1 <= hidden.shape[0] <= end):
        raise ValueError("invalid draft feature length")
    if hidden.ndim == 2:
        width = hidden.shape[1]
        valid = width > 0 and width % c.hidden_size == 0 and width // c.hidden_size <= depth
    else:
        valid = hidden.ndim == 3 and tuple(hidden.shape[1:]) == (c.hc_count, c.hidden_size)
    if not valid:
        raise ValueError("invalid draft feature layout")
    _check_tensor("hidden", hidden, hidden.shape, torch.bfloat16)


def snapshot_tensors(model, point, *, indexed=True):
    """Return tensor views for one retained ``prefill._Point``.

    Recurrent state comes from the point, while append-only state comes from
    the model. Dense attention leaves index buffers stale, so pass indexed=False
    for dense requests. The caller owns copying/serialization and synchronization.
    """
    if type(indexed) is not bool:
        raise ValueError("indexed must be a boolean")
    end = point.end
    _position(model, end)
    destinations = tuple(model.prefix_states())
    if len(point.states) != len(destinations):
        raise ValueError("prefix recurrent state count does not match model")
    saved = {}
    for i, (value, dest) in enumerate(zip(point.states, destinations, strict=True)):
        name = f"state.{i}"
        _check_tensor(name, value, dest.shape, dest.dtype)
        saved[name] = value
    views, _ = _attention_views(model, end, indexed)
    saved.update(views)
    _check_checkpoint_output(model, end, point.result, point.hidden)
    saved["result"] = point.result
    if point.hidden is not None:
        saved["hidden"] = point.hidden
    return saved


def _check_draft(model, draft, window):
    if (not isinstance(draft, tuple) or any(type(i) is not int or not 0 <= i < len(model.layers) for i in draft)
            or len(set(draft)) != len(draft)):
        raise ValueError("invalid draft layer selection")
    if window is not None and (type(window) is not int or window <= 0):
        raise ValueError("invalid draft window")


def _output_spec(model, end, draft, window):
    if draft is None:
        if window is not None:
            raise ValueError("non-draft prefix cannot have a draft window")
        return (model.c.vocab_size,), torch.float32, None
    _check_draft(model, draft, window)
    rows = min(end, window) if window is not None else end
    hidden_shape = ((rows, len(draft) * model.c.hidden_size) if draft
                    else (rows, model.c.hc_count, model.c.hidden_size))
    return (1,), torch.long, hidden_shape


def _validated_views(model, end, tensors, draft, window, indexed):
    result_shape, result_dtype, hidden_shape = _output_spec(model, end, draft, window)
    states = tuple(model.prefix_states())
    views, columns = _attention_views(model, end, indexed)
    expected = {f"state.{i}": state for i, state in enumerate(states)}
    expected.update(views)
    names = set(expected) | {"result"}
    if hidden_shape is not None:
        names.add("hidden")
    if not isinstance(tensors, dict) or set(tensors) != names:
        raise ValueError("prefix tensor names do not match model and draft")
    for name, dest in expected.items():
        _check_tensor(name, tensors[name], dest.shape, dest.dtype)
    _check_tensor("result", tensors["result"], result_shape, result_dtype)
    if hidden_shape is not None:
        _check_tensor("hidden", tensors["hidden"], hidden_shape, torch.bfloat16)
    if any(t.device.type != "cpu" for t in tensors.values()):
        raise ValueError("prefix tensors must be mapped on CPU")
    return states, views, columns


def restore_tensors(model, end, tensors, *, draft, window, indexed=True):
    """Validate a mapped snapshot, restore append-only buffers, return its point.

    ``draft`` is None without a draft, () for MTP/ngram, or the target layer
    tuple used by DFlash. ``window`` is the retained feature count, if sliding.
    ``indexed`` must match the request mode used to produce the snapshot.
    No live tensor is modified until every input tensor has been validated.
    """
    # Lazy import lets prefill's disk-cache integration import this codec safely.
    from prefill import _Point

    if type(indexed) is not bool:
        raise ValueError("indexed must be a boolean")
    _position(model, end)
    states, views, columns = _validated_views(model, end, tensors, draft, window, indexed)

    # Point tensors own their storage and survive closing the mapped file.
    saved_states = tuple(_own(tensors[f"state.{i}"], dest.device)
                         for i, dest in enumerate(states))
    device = model.positions.ids.device
    result = _own(tensors["result"], device)
    hidden = _own(tensors["hidden"], device) if draft is not None else None
    for name, dest in views.items():
        copy_from_host(dest, tensors[name])
    for dest, pool in columns:
        dest.copy_(pool.T)
    return _Point(end, saved_states, hidden, result)
