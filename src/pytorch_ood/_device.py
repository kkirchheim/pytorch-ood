"""
Device handling of detectors. Private: the public surface is :attr:`pytorch_ood.api.Detector.device`,
:meth:`pytorch_ood.api.Detector.to` and :class:`pytorch_ood.api.DeviceMismatchError`.

A detector holds three kinds of things (see ``Detector``):

- its *producer* (``model`` / ``encoder`` / ``backbone``) and its *heads*: the user's callables,
  declared by the class with ``_producer_name`` and ``_head_names``;
- its *own state*: every other attribute that is a tensor, a module, a list, tuple or dict of
  those, or a detector;
- everything else (search objects, NumPy arrays, floats, plain functions), which is ignored here.

The detector's device is the one device of its own state and of its heads. The producer is not
part of it: its device only says where raw inputs are sent.
"""

import functools
import re
import warnings
from dataclasses import dataclass
from typing import Callable, Iterator, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor
from torch.nn import Module, Parameter

Device = Union[str, torch.device]


class DeviceMismatchError(RuntimeError):
    """
    Raised when tensors that a detector computes with are on different devices: its own state and
    its head, a representation and the detector, or labels and a representation. The message
    names the devices and how to fix it, usually ``detector.to(device)``.
    """


@dataclass(frozen=True)
class _Source:
    """One attribute that contributes to the detector's device."""

    path: str  # e.g. "mu", "_base.mu", "_whitening[2]", "head"
    device: torch.device
    head: bool  # the user's head (True) or the detector's own state (False)
    how: str  # how the device was read, e.g. "first parameter"; empty for a tensor


# -- reading devices ------------------------------------------------------------------------


def _module_device(module: Module) -> Optional[Tuple[torch.device, str]]:
    parameter = next(module.parameters(), None)
    if parameter is not None:
        return parameter.device, "first parameter"
    buffer = next(module.buffers(), None)
    if buffer is not None:
        return buffer.device, "first buffer"
    return None


def _callable_device(value) -> Optional[Tuple[torch.device, str]]:
    """
    The device of a callable of the user: a module, a bound method of a module, or a
    ``functools.partial`` of those. ``None`` if it cannot be read (lambda, plain function, module
    without parameters and buffers).
    """
    if isinstance(value, functools.partial):
        return _callable_device(value.func)
    if isinstance(value, Module):
        return _module_device(value)
    # builtins and tensor methods have a __self__ too, so test for a module
    owner = getattr(value, "__self__", None)
    if isinstance(owner, Module):
        found = _module_device(owner)
        return None if found is None else (found[0], f"{found[1]} of its module")
    return None


def _declared(detector) -> Tuple[Optional[str], Tuple[str, ...]]:
    cls = type(detector)
    return getattr(cls, "_producer_name", None), tuple(getattr(cls, "_head_names", ()))


def _is_detector(value) -> bool:
    from .api import Detector

    return isinstance(value, Detector)


def _state_sources(value, path: str) -> Iterator[_Source]:
    if isinstance(value, Tensor):
        yield _Source(path, value.device, False, "")
    elif isinstance(value, Module):
        found = _module_device(value)
        if found is not None:
            yield _Source(path, found[0], False, found[1])
    elif _is_detector(value):
        yield from sources(value, prefix=f"{path}.")
    elif isinstance(value, (list, tuple)):
        for i, inner in enumerate(value):
            yield from _state_sources(inner, f"{path}[{i}]")
    elif isinstance(value, dict):
        for key, inner in value.items():
            yield from _state_sources(inner, f"{path}[{key!r}]")


def sources(detector, prefix: str = "") -> Iterator[_Source]:
    """Everything that defines the detector's device: its own state and its heads."""
    producer, heads = _declared(detector)
    for name, value in vars(detector).items():
        if name == producer or name in heads or value is None:
            continue
        yield from _state_sources(value, prefix + name)
    for name in heads:
        found = _callable_device(getattr(detector, name, None))
        if found is not None:
            yield _Source(prefix + name, found[0], True, found[1])


def _describe(found: Sequence[_Source]) -> str:
    lines = []
    for s in found:
        owner = "your head" if s.head else "held by the detector"
        how = f", {s.how}" if s.how else ""
        lines.append(f"  {s.path}: {s.device} ({owner}{how})")
    return "\n".join(lines)


def single_device(detector, found: Sequence[_Source]) -> Optional[torch.device]:
    """
    The one device of ``found``, or ``None`` if it is empty.

    :raises DeviceMismatchError: if they are on more than one device
    """
    devices = {s.device for s in found}
    if len(devices) > 1:
        raise DeviceMismatchError(
            f"{type(detector).__name__} holds tensors on more than one device:\n"
            f"{_describe(found)}\n"
            "Tensors held by the detector were copied when it was built or created by fit(), "
            "so they do not follow a model that is moved later. "
            "Move everything with detector.to(device)."
        )
    return devices.pop() if devices else None


def head_device(detector) -> Optional[torch.device]:
    """The device of the detector's heads, if it can be read."""
    found = [s for s in sources(detector) if s.head]
    return found[0].device if found else None


# -- checking representations ---------------------------------------------------------------


def _tensors(value, name: str) -> Iterator[Tuple[str, Tensor]]:
    if isinstance(value, Tensor):
        yield name, value
    elif isinstance(value, (list, tuple)):
        for i, inner in enumerate(value):
            yield from _tensors(inner, f"{name}[{i}]")


def check_device(
    detector,
    arguments: Sequence[Tuple[str, object]],
    labels: Optional[Tuple[str, object]] = None,
    against_detector: bool = True,
    produced_by: Optional[str] = None,
) -> None:
    """
    Raise unless every tensor in ``arguments`` (also in lists and tuples) is on the detector's
    device, if it has one, and all of them and ``labels`` are on one device. Nothing is moved.

    :param arguments: pairs ``(name, value)``
    :param labels: pair ``(name, value)`` of the labels, if any
    :param against_detector: compare with the detector's device. ``False`` for fits that take
        their data on any device.
    :param produced_by: name of the producer, if the arguments are its output and not something
        the caller passed
    :raises DeviceMismatchError: on a mismatch
    """
    found = [nt for name, value in arguments for nt in _tensors(value, name)]
    if against_detector:
        state = list(sources(detector))
        device = single_device(detector, state)
        if device is not None:
            for name, tensor in found:
                if tensor.device != device:
                    raise DeviceMismatchError(
                        _mismatch(detector, name, tensor, device, state, produced_by)
                    )
    if not found:
        return
    first_name, first = found[0]
    for name, tensor in found[1:]:
        if tensor.device != first.device:
            raise DeviceMismatchError(
                f"{name} is on {tensor.device}, but {first_name} is on {first.device}."
            )
    if labels is not None and isinstance(labels[1], Tensor) and labels[1].device != first.device:
        raise DeviceMismatchError(
            f"{labels[0]} is on {labels[1].device}, but {first_name} is on {first.device}. "
            f"Move {labels[0]} to {first.device}."
        )


def _mismatch(detector, name, tensor, device, state, produced_by) -> str:
    cls = type(detector).__name__
    if produced_by is not None:
        return (
            f"The output of `{produced_by}` is on {tensor.device}, but {cls} computes on "
            f"{device}, the device of:\n{_describe(state)}\n"
            f"Move the detector with detector.to({str(tensor.device)!r})."
        )
    return (
        f"{name} is on {tensor.device}, but {cls} computes on {device}, the device of:\n"
        f"{_describe(state)}\n"
        f"Move {name} to {device}, or move the detector with detector.to({str(tensor.device)!r})."
    )


# -- raw inputs -----------------------------------------------------------------------------

# Device mismatches have no exception type of their own, so they are recognised by their text.
# One alternative per family of wordings (checked with torch 2.6 and 2.14):
_DEVICE_ERROR = re.compile(
    # linear, matmul, cat, batch norm, embedding, losses, torch.func
    r"Expected all tensors to be on the same device"
    # indexing with a mask or indices on another device
    r"|indices should be either on cpu or on the same device"
    # RNNs
    r"|Input and parameter tensors are not at the same device"
    # convolutions; dtype mismatches use the same sentence, so the two types are compared
    r"|Input type \((?P<input>[\w.]+)\) and weight type \((?P<weight>[\w.]+)\) should be the same"
)


def _is_device_error(error: BaseException) -> bool:
    if not isinstance(error, RuntimeError) or isinstance(error, DeviceMismatchError):
        return False
    match = _DEVICE_ERROR.search(str(error))
    if match is None:
        return False
    if match.group("input") is not None:
        return ("cuda" in match.group("input")) != ("cuda" in match.group("weight"))
    return True


def producer_device(detector, name: Optional[str] = None) -> Tuple[Optional[torch.device], str]:
    """
    Where raw inputs are sent: the device of the producer (for a list, of its first element that
    has one), else the detector's device, else ``None``. The second value says how it was found.
    """
    name = name or _declared(detector)[0]
    value = getattr(detector, name, None)
    items = list(enumerate(value)) if isinstance(value, (list, tuple)) else [(None, value)]
    for index, item in items:
        found = _callable_device(item)
        if found is not None:
            label = name if index is None else f"{name}[{index}]"
            return found[0], f"taken from the {found[1]} of `{label}`"
    device = single_device(detector, list(sources(detector)))
    if device is not None:
        return device, f"the device of the detector, as none could be read from `{name}`"
    return None, f"no device could be read from `{name}`"


def call_producer(
    detector,
    x: Tensor,
    call: Optional[Callable] = None,
    name: Optional[str] = None,
):
    """
    Send ``x`` to the device of the producer and call it. If the call fails with a device
    mismatch, the error says where the inputs were sent and why.

    :param call: what to call with the inputs, if not the producer itself (a slice of a list of
        layers, a model that is called for its hooks)
    :param name: attribute of the producer, defaults to ``_producer_name``
    """
    name = name or _declared(detector)[0]
    device, why = producer_device(detector, name)
    if device is not None:
        x = x.to(device)
    fn = call if call is not None else getattr(detector, name)
    try:
        return fn(x)
    except RuntimeError as error:
        if not _is_device_error(error):
            raise
        where = (
            f"were sent to {device}, {why}"
            if device is not None
            else f"stayed on {x.device}: {why}"
        )
        raise DeviceMismatchError(
            f"Calling `{name}` of {type(detector).__name__} failed with a device mismatch. "
            f"The inputs {where}. If `{name}` computes elsewhere, move the inputs or the model "
            f"yourself.\nOriginal error: {error}"
        ) from error


def first_tensor(output) -> Tensor:
    """The first tensor of what a producer returned (a tensor, or a list or tuple of them)."""
    if isinstance(output, Tensor):
        return output
    if isinstance(output, (list, tuple)) and len(output) > 0:
        return first_tensor(output[0])
    raise TypeError(f"expected a tensor or a list of tensors, got {type(output).__name__}")


def check_fit_device(detector, fit_device: torch.device, name: Optional[str] = None) -> None:
    """
    Raise if the detector has a device and it is not the device the producer returns its output
    on. ``fit(loader)`` does not move existing state.
    """
    name = name or _declared(detector)[0]
    state = list(sources(detector))
    device = single_device(detector, state)
    if device is not None and device != fit_device:
        raise DeviceMismatchError(
            f"The output of `{name}` is on {fit_device}, but {type(detector).__name__} computes "
            f"on {device}, the device of:\n{_describe(state)}\n"
            f"Move the detector with detector.to({str(fit_device)!r})."
        )


# -- moving ---------------------------------------------------------------------------------


def place(value, device: Device):
    """``value`` on ``device``: a tensor, or a list or tuple of tensors. Other values as they are."""
    if isinstance(value, Tensor):
        return value.to(device)
    if isinstance(value, (list, tuple)):
        return type(value)(place(v, device) for v in value)
    return value


def _move_state(value, device: torch.device):
    if isinstance(value, Parameter):
        return Parameter(value.detach().to(device), requires_grad=value.requires_grad)
    if isinstance(value, Tensor):
        return value.to(device)
    if isinstance(value, Module) or _is_detector(value):
        return value.to(device)
    if isinstance(value, list):
        value[:] = [_move_state(inner, device) for inner in value]
        return value
    if isinstance(value, tuple):
        return tuple(_move_state(inner, device) for inner in value)
    if isinstance(value, dict):
        for key in list(value):
            value[key] = _move_state(value[key], device)
        return value
    return value


def move_own_state(detector, device: Device) -> None:
    """Move the detector's own state to ``device``. The producer and the heads stay."""
    device = torch.device(device)
    producer, heads = _declared(detector)
    for name, value in list(vars(detector).items()):
        if name == producer or name in heads:
            continue
        moved = _move_state(value, device)
        if moved is not value:
            setattr(detector, name, moved)


def _move_callable(value, device: torch.device) -> bool:
    if isinstance(value, functools.partial):
        return _move_callable(value.func, device)
    if isinstance(value, Module):
        value.to(device)
        return True
    owner = getattr(value, "__self__", None)
    if isinstance(owner, Module):
        owner.to(device)
        return True
    return False


def move_callables(detector, device: Device) -> None:
    """
    Move the producer and the heads to ``device``, in place. Warns for those that cannot be
    moved: only modules, bound methods of modules and partials of those can.
    """
    device = torch.device(device)
    producer, heads = _declared(detector)
    for name in ([producer] if producer else []) + list(heads):
        value = getattr(detector, name, None)
        if value is None:
            continue
        items = list(enumerate(value)) if isinstance(value, (list, tuple)) else [(None, value)]
        for index, item in items:
            if not _move_callable(item, device):
                label = name if index is None else f"{name}[{index}]"
                warnings.warn(
                    f"{type(detector).__name__}.to({str(device)!r}) could not move `{label}` "
                    f"(a {type(item).__name__}). Make sure it computes on {device}.",
                    stacklevel=3,
                )


# -- out of memory --------------------------------------------------------------------------


def _nbytes(values: Sequence) -> int:
    return sum(t.numel() * t.element_size() for v in values for _, t in _tensors(v, ""))


def explain_out_of_memory(detector, device: torch.device, the_set: Sequence, error: Exception):
    """
    The out-of-memory error ``error`` with a hint on fitting large sets; raise it ``from error``.
    """
    gib = _nbytes(the_set) / 2**30
    return type(error)(
        f"Out of memory while fitting {type(detector).__name__} on {device}: the fit set has "
        f"{gib:.2f} GiB. A detector is fitted on the device of its model. To fit on the CPU, "
        "extract the representations yourself and call fit_features / fit_logits with CPU "
        f"tensors on a detector that is on the CPU, then call detector.to({str(device)!r}).\n"
        f"Original error: {error}"
    )
