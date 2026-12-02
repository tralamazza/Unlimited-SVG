# SPDX-License-Identifier: Apache-2.0
"""The Linux Strix Halo XDNA2 inference path for baidu/Unlimited-SVG.

``svg_npu.model`` is the CPU oracle (pinned checkpoint, image prefix, prefill);
``svg_npu.layout``/``encoder``/``pack`` build the q4nx weights the device stages
read; ``svg_npu.design``/``op``/``kernel``/``q4nx_gemv.cc`` are the resident
two-stage GEMV program; ``svg_npu.gemv`` compiles, loads and dispatches it;
``svg_npu.decode`` is the native decode loop.

Nothing is imported here on purpose: ``infer_npu.py --help`` must work on a
machine without the AIE toolchain.
"""
