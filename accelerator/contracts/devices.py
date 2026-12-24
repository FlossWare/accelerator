"""Device-provider and model-registry contracts
(issue FlossWare/thinkpad-p1-gen8#26).

Three facts that must never be conflated:

1. **Discovery** -- the accelerator is present on the bus (PCI device,
   driver bound).  Reported by :meth:`DeviceProvider.discover`.
2. **Readiness** -- the runtime initialized for it (plugin loaded, compiler
   available, pipeline built).  Reported by :meth:`DeviceProvider.readiness`.
3. **Execution** -- a request actually ran on the device.  Proven ONLY by a
   completed result's ``executed_on``; loading a plugin is not evidence of
   execution (see thinkpad-p1-gen8 issue #6, "plugin loading is not NPU
   execution").
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum


class DeviceKind(Enum):
    """Accelerator kinds FlossWare targets.  'CPU' is a device too -- it is
    never a silent substitute for an accelerator."""

    NPU = 'NPU'
    GPU = 'GPU'
    CPU = 'CPU'


@dataclass(frozen=True)
class DeviceInfo:
    """A discovered device (presence only -- not readiness, not execution)."""

    kind: DeviceKind
    present: bool
    pci_id: str | None = None           # e.g. '8086:7d1d'
    driver: str | None = None           # e.g. 'intel-npu-driver 1.32.0'
    details: dict = field(default_factory=dict)


@dataclass(frozen=True)
class DeviceReadiness:
    """Runtime readiness for one device kind.

    ``ready`` means the runtime can *attempt* execution; it is still not
    proof any request ever ran.  ``reason`` explains an unready runtime so
    operators see *why* (driver missing, compiler type wrong, ...).
    """

    kind: DeviceKind
    ready: bool
    reason: str | None = None
    details: dict = field(default_factory=dict)


class DeviceProvider(ABC):
    """Reports device presence and runtime readiness, separately."""

    @abstractmethod
    def discover(self) -> list:
        """All devices of interest and whether each is present."""

    @abstractmethod
    def readiness(self) -> list:
        """Current :class:`DeviceReadiness` per device kind of interest."""

    def ready_for(self, kind: DeviceKind) -> DeviceReadiness | None:
        """Readiness for *kind*, or None when the kind is not reported."""
        for r in self.readiness():
            if r.kind is kind:
                return r
        return None


class ModelRegistry(ABC):
    """Describes available models and their supported limits."""

    @abstractmethod
    def models(self) -> list:
        """Names of all registered models."""

    @abstractmethod
    def describe(self, model: str):
        """:class:`~accelerator.contracts.model.ModelInfo` for *model*.

        Raises:
            KeyError: unknown model.
        """
