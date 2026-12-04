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
from typing import (
    TYPE_CHECKING,
    Callable,
    Iterable,
    Iterator,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

import torch
from torch import Tensor
from torch.nn import Module, Parameter

if TYPE_CHECKING:
    from .api import Detector

Device = Union[str, torch.device]


class DeviceMismatchError(RuntimeError):
    """
    Raised when tensors that a detector computes with are on different devices: its own state and
    its head, a representation and the detector, or labels and a representation. The message
    names the devices and how to fix it.
    """

    # documented and re-exported there; also what tracebacks and pickle name
    __module__ = "pytorch_ood.api"


@dataclass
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


def _read_device(value) -> Optional[Tuple[torch.device, str]]:
    """
    The device of a callable of the user: a module, a bound method of a module, or a
    ``functools.partial`` of those. ``None`` if it cannot be read (lambda, plain function, module
    without parameters and buffers).
    """
    if isinstance(value, functools.partial):
        return _read_device(value.func)
    if isinstance(value, Module):
        return _module_device(value)
    # builtins and tensor methods have a __self__ too, so test for a module
    owner = getattr(value, "__self__", None)
    if isinstance(owner, Module):
        found = _module_device(owner)
        return None if found is None else (found[0], f"{found[1]} of its module")
    return None


def device_of(value) -> Optional[torch.device]:
    """
    The device a driver sends raw inputs to for the callable ``value`` (see
    :func:`_read_device`), or ``None`` if it cannot be read.
    """
    found = _read_device(value)
    return None if found is None else found[0]


def _declared(detector: "Detector") -> Tuple[Optional[str], Tuple[str, ...]]:
    cls = type(detector)
    return getattr(cls, "_producer_name", None), tuple(getattr(cls, "_head_names", ()))


def _is_detector(value) -> bool:
    # api imports this module, so the class cannot be imported here; it marks itself
    return getattr(type(value), "_is_detector", False)


_SCALARS = (bool, int, float, str)


# called with (path, device, head, how) for each source; path is None when names are not needed
_Add = Callable[[Optional[str], torch.device, bool, str], None]


def _join(path: Optional[str], suffix: str) -> Optional[str]:
    return None if path is None else path + suffix


def _visit_state(value, path: Optional[str], add: _Add) -> None:
    if isinstance(value, Tensor):
        # PyTorch combines 0-dim CPU tensors with tensors on any device, like Python numbers
        if value.dim() > 0 or value.device.type != "cpu":
            add(path, value.device, False, "")
    elif isinstance(value, _SCALARS):
        return
    elif isinstance(value, Module):
        found = _module_device(value)
        if found is not None:
            add(path, found[0], False, found[1])
    elif isinstance(value, (list, tuple)):
        for i, inner in enumerate(value):
            _visit_state(inner, _join(path, f"[{i}]"), add)
    elif isinstance(value, dict):
        for key, inner in value.items():
            _visit_state(inner, _join(path, f"[{key!r}]"), add)
    elif _is_detector(value):
        _visit(value, _join(path, "."), add)


def _visit(detector: "Detector", prefix: Optional[str], add: _Add) -> None:
    producer, heads = _declared(detector)
    for name, value in vars(detector).items():
        if name == producer or name in heads or value is None:
            continue
        _visit_state(value, _join(prefix, name), add)
    for name in heads:
        found = _read_device(getattr(detector, name, None))
        if found is not None:
            add(_join(prefix, name), found[0], True, found[1])


def sources(detector: "Detector") -> List[_Source]:
    """Everything that defines the detector's device: its own state and its heads."""
    found: List[_Source] = []
    _visit(detector, "", lambda *source: found.append(_Source(*source)))
    return found


def _describe(found: Sequence[_Source]) -> str:
    lines = []
    for s in found:
        owner = "your head" if s.head else "held by the detector"
        how = f", {s.how}" if s.how else ""
        lines.append(f"  {s.path}: {s.device} ({owner}{how})")
    return "\n".join(lines)


def single_device(detector: "Detector", found: Sequence[_Source]) -> Optional[torch.device]:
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
            f"{_move_everything(detector, found)}"
        )
    return devices.pop() if devices else None


def _move_everything(detector: "Detector", found: Sequence[_Source]) -> str:
    """The fix for state on several devices. It names the device of the head or, without one, of
    the producer: ``to()`` moves them too, so another target would move the model of the user."""
    heads = {s.device for s in found if s.head}
    read = _read_device(getattr(detector, _declared(detector)[0] or "", None))
    if len(heads) == 1:
        return f"Move the detector to its head with detector.to({str(heads.pop())!r})."
    if not heads and read is not None:
        return f"Move the detector to its model with detector.to({str(read[0])!r})."
    return "Move everything with detector.to(device); this also moves the model and head."


# -- checking representations ---------------------------------------------------------------


def _tensors(value, name: str) -> Iterator[Tuple[str, Tensor]]:
    if isinstance(value, Tensor):
        yield name, value
    elif isinstance(value, (list, tuple)):
        for i, inner in enumerate(value):
            yield from _tensors(inner, f"{name}[{i}]")


def _add_tensor_devices(value, out: Set[torch.device]) -> None:
    if isinstance(value, Tensor):
        out.add(value.device)
    elif isinstance(value, (list, tuple)):
        for inner in value:
            _add_tensor_devices(inner, out)


def on_one_device(detector: "Detector", values: Iterable) -> bool:
    """
    Whether the tensors in ``values`` (also in lists and tuples), the detector's own state and its
    heads are all on one device. The cheap test of the wrapped methods, which builds no names: if
    it fails, :func:`check_device` builds the error.
    """
    devices: Set[torch.device] = set()
    for value in values:
        _add_tensor_devices(value, devices)
    _visit(detector, None, lambda path, device, head, how: devices.add(device))
    return len(devices) <= 1


def check_device(
    detector: "Detector",
    arguments: Sequence[Tuple[str, object]],
    labels: Optional[Tuple[str, object]] = None,
    produced_by: Optional[str] = None,
) -> None:
    """
    Raise unless every tensor in ``arguments`` (also in lists and tuples) is on the detector's
    device, if it has one, and all of them and ``labels`` are on one device. Nothing is moved.

    :param arguments: pairs ``(name, value)``
    :param labels: pair ``(name, value)`` of the labels, if any
    :param produced_by: name of the producer, if the arguments are its output and not something
        the caller passed
    :raises DeviceMismatchError: on a mismatch
    """
    found = [nt for name, value in arguments for nt in _tensors(value, name)]
    state = sources(detector)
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
                f"{name} is on {tensor.device}, but {first_name} is on {first.device}. "
                f"Pass them on one device, e.g. with {name}.to({str(first.device)!r})."
            )
    if labels is not None and isinstance(labels[1], Tensor) and labels[1].device != first.device:
        raise DeviceMismatchError(
            f"{labels[0]} is on {labels[1].device}, but {first_name} is on {first.device}. "
            f"Move {labels[0]} to {first.device} with {labels[0]}.to({str(first.device)!r})."
        )


def _mismatch(
    detector: "Detector",
    name: str,
    tensor: Tensor,
    device: torch.device,
    state: Sequence[_Source],
    produced_by: Optional[str],
) -> str:
    cls = type(detector).__name__
    if produced_by is not None:
        return (
            f"The output of `{produced_by}` is on {tensor.device}, but {cls} computes on "
            f"{device}, the device of:\n{_describe(state)}\n"
            f"{_move_to_model(tensor.device)}"
        )
    if _holds_callables(detector):
        # detector.to() would move the user's model or head along with it
        return (
            f"{name} is on {tensor.device}, but {cls} computes on {device}, the device of:\n"
            f"{_describe(state)}\n"
            f"Move {name} with {name}.to({str(device)!r})."
        )
    return (
        f"{name} is on {tensor.device}, but {cls} computes on {device}, the device of:\n"
        f"{_describe(state)}\n"
        f"Move {name} with {name}.to({str(device)!r}), or move the detector with "
        f"detector.to({str(tensor.device)!r})."
    )


def _move_to_model(device: torch.device) -> str:
    """The fix for a detector that is elsewhere than the output of its model."""
    return (
        f"Move the detector to the model with detector.to({str(device)!r}). to() moves only what "
        "the detector holds when it is called; state that a later fit creates is placed where "
        "the fit data is."
    )


def _holds_callables(detector: "Detector") -> bool:
    """Whether the detector, or a detector nested in it, holds a producer or a head."""
    producer, heads = _declared(detector)
    if any(getattr(detector, n, None) is not None for n in (producer, *heads) if n):
        return True
    return any(_is_detector(v) and _holds_callables(v) for v in vars(detector).values())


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


def producer_device(
    detector: "Detector", name: Optional[str] = None
) -> Tuple[Optional[torch.device], str]:
    """
    Where raw inputs are sent: the device of the producer (for a list, of its first element that
    has one), else the detector's device, else ``None``. The second value says how it was found.
    """
    name = name or _declared(detector)[0]
    value = getattr(detector, name, None) if name else None
    items = list(enumerate(value)) if isinstance(value, (list, tuple)) else [(None, value)]
    for index, item in items:
        found = _read_device(item)
        if found is not None:
            label = name if index is None else f"{name}[{index}]"
            return found[0], f"taken from the {found[1]} of `{label}`"
    device = single_device(detector, sources(detector))
    if device is not None:
        return device, f"the device of the detector, as none could be read from `{name}`"
    return None, f"no device could be read from `{name}`"


def call_producer(
    detector: "Detector",
    x: Tensor,
    call: Optional[Callable] = None,
    name: Optional[str] = None,
):
    """
    Send ``x`` to the device of the producer and call it. If the call fails with a device
    mismatch, the error says where the inputs were sent and why.

    :param call: what to call with the inputs, if not the producer itself (a slice of a list of
        layers, a model that is called for its hooks, a detector's own scoring function)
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
        explained = explain_call_error(
            error, type(detector).__name__, name, device, why, x.device, own_code=call is not None
        )
        if explained is None:
            raise
        raise explained from error


def explain_call_error(
    error: RuntimeError,
    cls: str,
    name: str,
    device: Optional[torch.device],
    why: str,
    x_device: torch.device,
    own_code: bool = False,
) -> Optional[DeviceMismatchError]:
    """
    The explanation for ``error``, raised by a call of the producer, if it is a device mismatch:
    where the inputs were sent and why. ``None`` otherwise.

    :param cls: name of the detector's class
    :param name: attribute of the producer
    :param device: where the inputs were sent, ``None`` if they were not moved
    :param why: how ``device`` was found
    :param x_device: where the inputs were when the call failed
    :param own_code: whether the detector's own code was called with the inputs, which may cause
        the mismatch itself
    """
    if not _is_device_error(error):
        return None
    where = (
        f"were sent to {device}, {why}" if device is not None else f"stayed on {x_device}: {why}"
    )
    if not own_code:
        message = (
            f"Calling `{name}` of {cls} failed with a device mismatch. The inputs {where}. "
            f"If `{name}` computes on another device, pass a module, a bound method or a "
            "functools.partial of those, so that the inputs are sent to its device, or move the "
            "inputs inside the callable, e.g. `lambda x: model(x.to(device))`. A module has to "
            "be on one device."
        )
    else:
        message = (
            f"A device mismatch occurred while {cls} computed with `{name}`. The inputs {where}."
        )
    return DeviceMismatchError(f"{message}\nOriginal error: {error}")


def explain_head_error(
    detector: "Detector", error: BaseException, arguments: Sequence[Tuple[str, object]]
) -> Optional[DeviceMismatchError]:
    """
    The explanation for ``error`` if it is a device mismatch and the detector has a head whose
    device cannot be read (a lambda or plain function), so that it could not be checked
    beforehand. ``None`` otherwise.

    :param arguments: pairs ``(name, value)`` passed to the method that raised
    """
    if not _is_device_error(error):
        return None
    heads = [
        name
        for name in _declared(detector)[1]
        if getattr(detector, name, None) is not None
        and _read_device(getattr(detector, name)) is None
    ]
    if not heads:
        return None
    where = ", ".join(f"{name} on {t.device}" for n, v in arguments for name, t in _tensors(v, n))
    names = ", ".join(f"`{name}`" for name in heads)
    return DeviceMismatchError(
        f"A device mismatch occurred while {type(detector).__name__} computed with {names}, "
        f"whose device cannot be read (a lambda or plain function), so the arguments could not "
        f"be checked: {where}. Put them on the device {names} computes on (Benchmark.evaluate "
        f"places them on `device=` if the detector has no device of its own), or give {names} as a module, a bound method or a "
        "functools.partial of those, so that its device can be read.\n"
        f"Original error: {error}"
    )


def first_tensor(output) -> Tensor:
    """The first tensor of what a producer returned (a tensor, or a list or tuple of them)."""
    if isinstance(output, Tensor):
        return output
    if isinstance(output, (list, tuple)) and len(output) > 0:
        return first_tensor(output[0])
    raise TypeError(f"expected a tensor or a list of tensors, got {type(output).__name__}")


def check_fit_device(
    detector: "Detector", fit_device: torch.device, name: Optional[str] = None
) -> None:
    """
    Raise if the detector has a device and it is not the device the producer returns its output
    on. ``fit(loader)`` does not move existing state.
    """
    name = name or _declared(detector)[0]
    state = sources(detector)
    device = single_device(detector, state)
    if device is not None and device != fit_device:
        raise DeviceMismatchError(
            f"The output of `{name}` is on {fit_device}, but {type(detector).__name__} computes "
            f"on {device}, the device of:\n{_describe(state)}\n"
            f"{_move_to_model(fit_device)}"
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
        if value.device == device:
            return value
        return Parameter(value.detach().to(device), requires_grad=value.requires_grad)
    if isinstance(value, Tensor):
        return value.to(device)
    if isinstance(value, _SCALARS):
        return value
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


def move_own_state(detector: "Detector", device: Device) -> None:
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


def move_callables(detector: "Detector", device: Device) -> None:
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


def explain_out_of_memory(
    detector: "Detector",
    device: torch.device,
    the_set: Sequence,
    error: Exception,
    method: str,
):
    """
    The out-of-memory error ``error`` with a hint on fitting large sets; raise it ``from error``.

    :param method: name of the fit method that was called, e.g. ``"fit_features"``
    """
    cls = type(detector).__name__
    gib = _nbytes(the_set) / 2**30
    what = f"fitting {cls} on {device}"
    fix = (
        "A detector is fitted where the model returns its output (fit(loader)), or where the "
        f"representation you pass is ({method}). To fit on the CPU, extract the "
        f"representations yourself, call {method} with CPU tensors on a detector that holds "
        "nothing on the GPU (for ViM or DICE, build it from CPU weights; detector.to('cpu') "
        f"would also move your model), and move it with detector.to({str(device)!r}) "
        "afterwards. A nearest-neighbor search (KNN, NNGuide) can be kept on the CPU with "
        "search=TorchNearestNeighbors(device='cpu')."
    )
    return type(error)(
        f"Out of memory while {what}: the fit set has {gib:.2f} GiB. {fix}\n"
        f"Original error: {error}"
    )
