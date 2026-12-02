# SPDX-License-Identifier: Apache-2.0
# Derived from npu-wrench npuwrench/op.py (Copyright (C) 2026 boxwrench,
# Apache-2.0), itself derived from amd/IRON's MLIROperator pattern. See NOTICE.
"""One instruction stream of the two-stage universal q4nx GEMV program."""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import aie.utils as aie_utils
from iron.common import (
    AIERuntimeArgSpec, DesignGenerator, KernelObjectArtifact, MLIROperator,
    PythonGeneratedMLIRArtifact,
)
from ml_dtypes import bfloat16

from . import layout, spec
from .kernel import stage_kernels


@dataclass
class UniGEMV(MLIROperator):
    """One ``(which, n_out, E)`` dispatch variant of the shared program."""

    which: str
    n_out: int
    E: int = 1
    wdepth: int = 2
    win: int = 2
    context: object = field(default=None, repr=False)

    def __post_init__(self):
        self.dim = spec.A_DIM if self.which == "A" else spec.D_DIM
        MLIROperator.__init__(self, context=self.context)

    @property
    def name(self):
        return f"SVG_{self.which}{self.n_out}_E{self.E}_{aie_utils.get_current_device().resolve().name}"

    @property
    def swiglu(self) -> bool:
        return self.which == "D"

    def quantized_size(self) -> int:
        return layout.packed_bytes(self.n_out * self.dim)

    def _kerns(self):
        return stage_kernels()

    def get_mlir_artifact(self):
        return PythonGeneratedMLIRArtifact(
            f"{self.name}.mlir",
            DesignGenerator(Path(__file__).resolve().parent / "design.py", "uni_multi",
                            (aie_utils.get_current_device(), self.which, self.n_out, self.E,
                             self.wdepth, self.win),
                            {"kerns": self._kerns()}))

    def get_kernel_artifacts(self):
        return [KernelObjectArtifact.from_extern(k) for k in self._kerns().values()]

    def get_arg_spec(self):
        """``(out, X, W0..W{E-1})``; the runtime binds arguments in this order."""
        xin = 2 * self.dim if self.swiglu else self.dim
        nx = self.E if self.swiglu else 1
        return ([AIERuntimeArgSpec("out", (self.E * self.n_out,), dtype=bfloat16),
                 AIERuntimeArgSpec("in", (nx * xin,), dtype=bfloat16)]
                + [AIERuntimeArgSpec("in", (self.quantized_size() // 4,), dtype=np.uint32)] * self.E)
