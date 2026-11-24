from __future__ import annotations

from sglang.srt.dllm.config import DllmConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.utils.common import ceil_align, is_pin_memory_available

# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""
Store information about requests and batches.

The following is the flow of data structures for a batch:

ScheduleBatch -> ModelWorkerBatch -> ForwardBatch

- ScheduleBatch is managed by `scheduler.py::Scheduler`.
  It contains high-level scheduling data. Most of the data is on the CPU.
- ModelWorkerBatch is managed by `tp_worker.py::TpModelWorker`.
  It is a subset of `ScheduleBatch` that only contains data related to the model forward on GPU.
  It will be transformed from CPU scheduler to GPU model runner.
- ForwardBatch is managed by `model_runner.py::ModelRunner`.
  It contains low-level tensor data. Most of the data consists of GPU tensors.

TODO(lmzheng): ModelWorkerBatch seems a bit redundant and we consider removing it in the future.
"""
import copy
import dataclasses
import logging
import re
import os
from concurrent.futures import Future
from enum import Enum, auto
from functools import lru_cache
from http import HTTPStatus
from itertools import chain
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np
import torch

from sglang.srt.constrained.base_grammar_backend import BaseGrammarObject
from sglang.srt.disaggregation.base import BaseKVSender
from sglang.srt.disaggregation.decode_schedule_batch_mixin import (
    ScheduleBatchDisaggregationDecodeMixin,
)
from sglang.srt.disaggregation.utils import FAKE_BOOTSTRAP_HOST, DisaggregationMode
from sglang.srt.distributed.parallel_state import get_tensor_model_parallel_rank
from sglang.srt.dllm.mixin.req import ReqDllmMixin
from sglang.srt.environ import envs
from sglang.srt.layers.attention.fla.chunk_delta_h import CHUNK_SIZE as FLA_CHUNK_SIZE
from sglang.srt.managers.embed_types import PositionalEmbeds
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    MatchPrefixParams,
    zero_match_result,
)
from sglang.srt.mem_cache.common import (
    alloc_for_decode,
    alloc_for_extend,
    evict_from_tree_cache,
    release_kv_cache,
)
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.splice_timing import timed, timed_sync
from sglang.srt.mem_cache.swa_memory_pool import SWATokenToKVPoolAllocator
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
)
from sglang.srt.observability.metrics_collector import (
    DPCooperationInfo,
    SchedulerMetricsCollector,
)
from sglang.srt.observability.req_time_stats import (
    APIServerReqTimeStats,
    DPControllerReqTimeStats,
    SchedulerReqTimeStats,
)
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs, get_global_server_args
from sglang.srt.utils import flatten_nested_list
from sglang.srt.utils.cuda_ipc_transport_utils import CudaIpcTensorTransportProxy

if TYPE_CHECKING:
    from typing import Any, Dict

    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.managers.hisparse_coordinator import HiSparseCoordinator
    from sglang.srt.observability.scheduler_metrics_mixin import PrefillStats
    from sglang.srt.session.session_controller import Session
    from sglang.srt.speculative.eagle_info import EagleDraftInput
    from sglang.srt.speculative.spec_info import SpecInput, SpeculativeAlgorithm


# ── module-level (top of schedule_batch.py): load the recorded HKVD selection ──
# Experiment harness: read the probe's per-run recompute indices ONCE and key
# them by run_q_off (+ ins_off when present). This proves the selective-fold
# IDEA on the same requests you probed; it is NOT a live selector.
import os, json
SGLANG_DAG_SPLICE = os.environ.get("SGLANG_DAG_SPLICE", "0") == "1"
_SPLICE_GATE_LOGGED = False


def _splice_backend_rope_ok():
    """Splicing preconditions checked once per process. Refuses (returns
    False) when the model's RoPE is length-dependent (dynamic NTK, longrope):
    KV computed under one prompt length is not exact under another. Warns,
    without refusing, when the attention backend is not FlashInfer: only
    FlashInferAttnBackend plans attention over mid-prompt gap spans, so gap
    splicing (SGLANG_SPLICE_GAP_FOLD_ENABLE) is off on any other backend."""
    global _SPLICE_GATE_LOGGED
    from sglang.srt.mem_cache.dag_splice import splice_rope_ok
    if not _SPLICE_GATE_LOGGED:
        _SPLICE_GATE_LOGGED = True
        a = get_global_server_args()
        backend = a.prefill_attention_backend or a.attention_backend
        if backend != "flashinfer":
            logging.getLogger(__name__).warning(
                f"InfixCache: attention backend is {backend!r}, not 'flashinfer'; mid-prompt "
                f"gap splicing is disabled (only FlashInferAttnBackend plans gap spans). "
                f"Pass --attention-backend flashinfer.")
    return splice_rope_ok()


_HKVD_SEL = None   # { run_q_off: {"ins_off": int, "recompute": set(local idx), "n": int} }
# Default raised from the original 16 for the RAG-document-donor regime,
# where realistic matched spans are hundreds-to-thousands of tokens and the
# divergence-scoring toll (~0.09-0.12ms/splice, see divergence.py) isn't
# worth paying on tiny fragment matches. Still overridable per-workload.
MIN_REUSE = int(os.environ.get("SGLANG_SPLICE_MIN_REUSE", "128"))
# Ablation control (Experiment 1b/3a) -- see dag_splice.py's own definition
# for why this must reach walk_plan too, not just match_prefix.
SGLANG_SPLICE_FOLD_ACCOUNTING_FIX = (
    os.environ.get("SGLANG_SPLICE_FOLD_ACCOUNTING_FIX", "0") == "1"
)
# DAG hops share donor KV in place (see radix_cache_cpp.py / dag_splice.py).
SGLANG_DAG_INPLACE_SHARE = os.environ.get("SGLANG_DAG_INPLACE_SHARE", "0") == "1"
SGLANG_SPLICE_DISABLE_DAG_MERGE = (
    os.environ.get("SGLANG_SPLICE_DISABLE_DAG_MERGE", "0") == "1"
    or os.environ.get("SGLANG_SPLICE_CONTENT_INDEX_ONLY", "0") == "1"
)
def _load_hkvd_selection():
    global _HKVD_SEL
    if _HKVD_SEL is not None:
        return _HKVD_SEL
    _HKVD_SEL = {}
    path = os.environ.get("SGLANG_HKVD_SEL_IN", "")
    if not path or not os.path.exists(path):
        return _HKVD_SEL
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("_smoke") or "run_q_off" not in rec:
                    continue
                q = int(rec["run_q_off"])
                _HKVD_SEL[q] = {
                    "ins_off": int(rec.get("ins_off", -1)),
                    "recompute": set(int(i) for i in rec.get("local_recompute_idx", [])),
                    "n": int(rec.get("n", 0)),
                }
        #print(f"[HKVD-FOLD] loaded {len(_HKVD_SEL)} recorded selections from {path}")
    except Exception as e:
        print(f"[HKVD-FOLD] failed to load selection file {path}: {e}")
    return _HKVD_SEL

# ============================================================================
# PATH 1 -- adaptive compute ratio in the live fold.
# Drop predict_budget() near the top of schedule_batch.py (module level), then
# replace the fixed-k logic in your fold block with the marked section below.
#
# It picks a recompute fraction per mid-prompt infix run from CHEAP features
# available at fold time (run length + insert offset), using tiers learned from
# your oracle CSV. Selection is still CONTIGUOUS (trailing block) -- this is the
# finishable path-1 baseline; expect to need a higher ratio than scattered HKVD.
# ============================================================================

def predict_budget(run_len: int, ins_off: int) -> float:
    """Return recompute fraction in {0.2, 0.5, 1.0} for a mid-prompt infix run.

    Tiers are a conservative reading of the oracle data:
      - short runs diverge token-by-token -> need more recompute
      - long shared runs are mostly identical -> need less
    Contiguous selection is weak at low budget, so we floor at 0.5 unless the
    run is long enough that even contiguous recovers at 0.2. Tune on your sweep.
    """
    # all live infix runs are mid-prompt (ins_off > 0); kept as a guard.
    if ins_off <= 0:
        return 0.0                      # prefix-aligned (shouldn't happen live)
    if run_len >= 400:
        return 0.2                      # large overlap, little drift
    if run_len >= 150:
        return 0.5                      # medium
    return 1.0                          # short run -> recompute fully (safe)


# ----------------------------------------------------------------------------
# IN THE FOLD BLOCK, replace your current k/keep computation with this:
#
#     run_idx = torch.cat([idx for (_, _, _, idx) in run]).to(
#         self.prefix_indices.device, dtype=self.prefix_indices.dtype)
#     room = (len(self.fill_ids) - 1) - len(self.prefix_indices)
#     if room > 0:
#         run_idx = run_idx[:room]
#         # --- adaptive ratio (path 1) ---
#         ins_off = int(run[0][1]) if run else 0      # insert_offset of first span
#         frac = predict_budget(run_idx.numel(), ins_off)
#         k = int(frac * run_idx.numel())             # recompute trailing k
#         keep = run_idx[: run_idx.numel() - k]
#         self.prefix_indices = torch.cat([self.prefix_indices, keep])
#         self.infix_fold_len  = int(keep.numel())
#         self.was_infix_folded = True
#         self.infix_fold_total = int(keep.numel())
#         logger.info(f"[infix] run_len={run_idx.numel()} ins_off={ins_off} "
#                     f"frac={frac} k={k} keep={keep.numel()}")
# ----------------------------------------------------------------------------



INIT_INCREMENTAL_DETOKENIZATION_OFFSET = 5

# Constant used as the base offset for MM (multimodal) pad values.
# This ensures pad_values don't overlap with valid text token IDs.
MM_PAD_SHIFT_VALUE = 1_000_000

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def sanity_check_mm_pad_shift_value(vocab_size: int) -> None:
    if vocab_size > MM_PAD_SHIFT_VALUE:
        raise ValueError(
            f"Model vocab_size ({vocab_size}) exceeds MM_PAD_SHIFT_VALUE ({MM_PAD_SHIFT_VALUE}). "
            f"MM pad_values may overlap with valid token IDs. "
            f"Please increase MM_PAD_SHIFT_VALUE in schedule_batch.py."
        )


def _compute_pad_value(hash: int) -> int:
    """Compute pad value from hash."""
    return MM_PAD_SHIFT_VALUE + (hash % (1 << 30))


class BaseFinishReason:
    def __init__(self, is_error: bool = False):
        self.is_error = is_error

    def to_json(self):
        raise NotImplementedError()


class FINISH_MATCHED_TOKEN(BaseFinishReason):
    def __init__(self, matched: Union[int, List[int]]):
        super().__init__()
        self.matched = matched

    def to_json(self):
        return {
            "type": "stop",  # to match OpenAI API's return value
            "matched": self.matched,
        }


class FINISH_MATCHED_STR(BaseFinishReason):
    def __init__(self, matched: str):
        super().__init__()
        self.matched = matched

    def to_json(self):
        return {
            "type": "stop",  # to match OpenAI API's return value
            "matched": self.matched,
        }


class FINISHED_MATCHED_REGEX(BaseFinishReason):
    def __init__(self, matched: str):
        super().__init__()
        self.matched = matched

    def to_json(self):
        return {
            "type": "stop",  # to match OpenAI API's return value
            "matched": self.matched,
        }


class FINISH_LENGTH(BaseFinishReason):
    def __init__(self, length: int):
        super().__init__()
        self.length = length

    def to_json(self):
        return {
            "type": "length",  # to match OpenAI API's return value
            "length": self.length,
        }


class FINISH_ABORT(BaseFinishReason):
    def __init__(self, message=None, status_code=None, err_type=None):
        super().__init__(is_error=True)
        self.message = message or "Aborted"
        self.status_code = status_code
        self.err_type = err_type

    def to_json(self):
        return {
            "type": "abort",
            "message": self.message,
            "status_code": self.status_code,
            "err_type": self.err_type,
        }


class Modality(Enum):
    IMAGE = auto()
    VIDEO = auto()
    AUDIO = auto()

    @staticmethod
    def from_str(modality_str: str):
        try:
            return Modality[modality_str.upper()]
        except KeyError:
            raise ValueError(
                f"Invalid modality string: {modality_str}. Valid modalities are: {[m.name for m in Modality]}"
            )

    @staticmethod
    def all():
        return [Modality.IMAGE, Modality.VIDEO, Modality.AUDIO]


class MultimodalInputFormat(Enum):
    NORMAL = auto()
    PROCESSOR_OUTPUT = auto()
    PRECOMPUTED_EMBEDDING = auto()


@dataclasses.dataclass
class MultimodalDataItem:
    """
    One MultimodalDataItem represents a single multimodal input (one image, one video, or one audio).
    For example, if there are 3 images and 1 audio, there will be 4 MultimodalDataItems.

    Each item has its own hash and pad_value, enabling per-image RadixAttention caching.

    We put the common fields first and the model-specific fields in model_specific_data.
    """

    modality: Modality
    hash: int = None
    pad_value: int = None
    offsets: Optional[list] = None

    format: MultimodalInputFormat = MultimodalInputFormat.NORMAL

    # the raw features returned by processor, e.g. pixel_values or audio_features
    feature: Union[torch.Tensor, np.ndarray] = None
    # the precomputed embeddings, passed as final encoder embeddings
    # One and only one of the feature and precomputed_embeddings will be empty
    precomputed_embeddings: Optional[Union[torch.Tensor, np.ndarray]] = None

    # Model-specific data stored in a dictionary
    model_specific_data: dict[str, Any] = dataclasses.field(default_factory=dict)

    def __getattr__(self, name: str):
        if (
            "model_specific_data" in self.__dict__
            and name in self.__dict__["model_specific_data"]
        ):
            return self.__dict__["model_specific_data"][name]
        else:
            raise AttributeError(
                f"'{self.__class__.__name__}' object has no attribute '{name}'"
            )

    def __setitem__(self, key: str, value: Any):
        if key in self.__dict__:
            self.__dict__[key] = value
        else:
            self.model_specific_data[key] = value

    def set(self, key: str, value: Any):
        self.__setitem__(key, value)

    @staticmethod
    def is_empty_list(l):
        if l is None:
            return True
        return len([item for item in flatten_nested_list(l) if item is not None]) == 0

    def set_pad_value(self):
        """
        Set the pad value after first hashing the data
        """
        if self.pad_value is not None:
            return

        from sglang.srt.managers.mm_utils import hash_feature

        if envs.SGLANG_MM_SKIP_COMPUTE_HASH.get():
            import uuid

            self.hash = uuid.uuid4().int
            self.pad_value = _compute_pad_value(self.hash)
            return
        if self.hash is None:
            if self.feature is not None:
                hashed_feature = self.feature
            else:
                hashed_feature = self.precomputed_embeddings
            self.hash = hash_feature(hashed_feature)
        assert self.hash is not None
        self.pad_value = _compute_pad_value(self.hash)

    def is_modality(self, modality: Modality) -> bool:
        return self.modality == modality

    def is_audio(self):
        return self.modality == Modality.AUDIO

    def is_image(self):
        return self.modality == Modality.IMAGE

    def is_video(self):
        return self.modality == Modality.VIDEO

    def is_valid(self) -> bool:
        return self.is_image() or self.is_video() or self.is_audio()

    def validate(self):
        ...
        # TODO

    def is_precomputed_embedding(self):
        return self.format == MultimodalInputFormat.PRECOMPUTED_EMBEDDING

    @staticmethod
    def from_dict(obj: dict):
        kwargs = dict(obj)
        modality = kwargs.pop("modality")
        if isinstance(modality, str):
            modality = Modality[modality]
        ret = MultimodalDataItem(modality=modality, **kwargs)
        ret.validate()
        return ret

    def reconstruct(self):
        if not isinstance(self.feature, CudaIpcTensorTransportProxy):
            return

        reconstruct_device = torch.cuda.current_device()
        if isinstance(self.feature, CudaIpcTensorTransportProxy):
            self.feature = self.feature.reconstruct_on_target_device(reconstruct_device)
        if isinstance(self.precomputed_embeddings, CudaIpcTensorTransportProxy):
            self.precomputed_embeddings = (
                self.precomputed_embeddings.reconstruct_on_target_device(
                    reconstruct_device
                )
            )
        for extra_key in self.model_specific_data:
            if isinstance(
                self.model_specific_data[extra_key], CudaIpcTensorTransportProxy
            ):
                extra_data = self.model_specific_data[
                    extra_key
                ].reconstruct_on_target_device(reconstruct_device)
                self.model_specific_data[extra_key] = extra_data


@dataclasses.dataclass
class MultimodalProcessorOutput:
    """Raw output from multimodal processors, before pad/hash computation.

    This is the typed replacement for the dict previously returned by
    ``BaseMultimodalProcessor.process_mm_data_async``.  Unlike
    ``MultimodalInputs``, items here do NOT carry pad_value or hash yet.
    """

    mm_items: List[MultimodalDataItem]
    input_ids: Optional[List[int]] = None

    # image
    im_token_id: Optional[int] = None
    im_start_id: Optional[int] = None
    im_end_id: Optional[int] = None
    slice_start_id: Optional[int] = None
    slice_end_id: Optional[int] = None

    # video
    video_token_id: Optional[int] = None

    # audio
    audio_token_id: Optional[int] = None
    audio_start_id: Optional[int] = None
    audio_end_id: Optional[int] = None

    # QWen2-VL related
    mrope_positions: Optional[torch.Tensor] = None
    mrope_position_delta: Optional[torch.Tensor] = None

    # Moss-VL related
    vision_position_ids: Optional[torch.Tensor] = None
    media_nums_per_sample: Optional[List[int]] = None
    visible_frame_counts: Optional[torch.Tensor] = None

    # for transformers-compatibility
    token_type_ids: Optional[torch.Tensor] = None

    @staticmethod
    def from_dict(d: dict) -> "MultimodalProcessorOutput":
        return MultimodalProcessorOutput(
            mm_items=d["mm_items"],
            input_ids=d.get("input_ids"),
            im_token_id=d.get("im_token_id"),
            im_start_id=d.get("im_start_id"),
            im_end_id=d.get("im_end_id"),
            slice_start_id=d.get("slice_start_id"),
            slice_end_id=d.get("slice_end_id"),
            video_token_id=d.get("video_token_id"),
            audio_token_id=d.get("audio_token_id"),
            audio_start_id=d.get("audio_start_id"),
            audio_end_id=d.get("audio_end_id"),
            mrope_positions=d.get("mrope_positions"),
            mrope_position_delta=d.get("mrope_position_delta"),
            vision_position_ids=d.get("vision_position_ids"),
            media_nums_per_sample=d.get("media_nums_per_sample"),
            visible_frame_counts=d.get("visible_frame_counts"),
        )


@dataclasses.dataclass
class MultimodalInputs:
    """The multimodal data related inputs."""

    # items of data
    mm_items: List[MultimodalDataItem]
    image_pad_len: Optional[list] = None
    num_image_tokens: Optional[int] = None

    # image
    im_token_id: Optional[int] = None
    im_start_id: Optional[int] = None
    im_end_id: Optional[int] = None
    slice_start_id: Optional[int] = None
    slice_end_id: Optional[int] = None

    # video
    video_token_id: Optional[int] = None

    # audio
    audio_token_id: Optional[int] = None
    audio_start_id: Optional[int] = None
    audio_end_id: Optional[int] = None

    # QWen2-VL related
    mrope_positions: Optional[torch.Tensor] = None
    mrope_position_delta: Optional[torch.Tensor] = None
    mrope_position_delta_repeated_cache: Optional[torch.Tensor] = None

    # Moss-VL related
    vision_position_ids: Optional[torch.Tensor] = None
    media_nums_per_sample: Optional[List[int]] = None
    visible_frame_counts: Optional[torch.Tensor] = None

    def release_features(self):
        """Release feature tensors to free GPU memory."""
        for item in self.mm_items:
            item.feature = None

    @staticmethod
    def from_processor_output(obj: "MultimodalProcessorOutput"):
        mm_items = obj.mm_items
        for mm_item in mm_items:
            mm_item.reconstruct()

        ret = MultimodalInputs(
            mm_items=mm_items,
        )

        assert isinstance(ret.mm_items, list)
        ret.mm_items = [item for item in ret.mm_items if item.is_valid()]

        if envs.SGLANG_MM_BUFFER_SIZE_MB.get() > 0:
            # Multi-modal feature hashing optimization:
            # When SGLANG_MM_BUFFER_SIZE_MB > 0, we temporarily move feature tensors to GPU
            # for faster hash computation, while avoiding OOM issues.
            from sglang.srt.managers.mm_utils import (
                init_feature_buffer,
                is_feature_buffer_initialized,
                reset_buffer_offset,
                try_add_to_buffer,
            )

            device = torch.cuda.current_device() if torch.cuda.is_available() else "cpu"
            if not is_feature_buffer_initialized():
                init_feature_buffer(device)
            reset_buffer_offset()
            for item in ret.mm_items:
                if item.feature is not None:
                    if isinstance(item.feature, torch.Tensor):
                        item.feature = try_add_to_buffer(item.feature)

        for item in ret.mm_items:
            item.set_pad_value()

        if envs.SGLANG_MM_BUFFER_SIZE_MB.get() > 0:
            for item in ret.mm_items:
                if item.feature is not None:
                    item.feature = item.feature.to("cpu", non_blocking=True)

        optional_args = [
            "mrope_positions",
            "mrope_position_delta",
            "im_token_id",
            "im_start_id",
            "im_end_id",
            "video_token_id",
            "slice_start_id",
            "slice_end_id",
            "audio_start_id",
            "audio_end_id",
            "audio_token_id",
            "vision_position_ids",
            "media_nums_per_sample",
            "visible_frame_counts",
        ]
        for arg in optional_args:
            val = getattr(obj, arg, None)
            if val is not None:
                setattr(ret, arg, val)

        return ret

    def contains_image_inputs(self) -> bool:
        return any(item.is_image() for item in self.mm_items)

    def contains_video_inputs(self) -> bool:
        return any(item.is_video() for item in self.mm_items)

    def contains_audio_inputs(self) -> bool:
        return any(item.is_audio() for item in self.mm_items)

    def contains_mm_input(self) -> bool:
        return any(True for item in self.mm_items if item.is_valid())

    def merge(self, other: MultimodalInputs):
        """
        merge image inputs when requests are being merged
        """

        # args needed to be merged
        optional_args = [
            "mm_items",
            "image_pad_len",
        ]
        for arg in optional_args:
            self_arg = getattr(self, arg, None)
            if self_arg is not None:
                setattr(self, arg, self_arg + getattr(other, arg))

        mrope_positions = self.mrope_positions
        if mrope_positions is not None:
            if other.mrope_positions is None:
                self.mrope_positions = mrope_positions
            else:
                self.mrope_positions = torch.cat(
                    [self.mrope_positions, other.mrope_positions], dim=1
                )

        mrope_position_delta = self.mrope_position_delta
        if mrope_position_delta is not None:
            if other.mrope_position_delta is None:
                self.mrope_position_delta = mrope_position_delta
            else:
                self.mrope_position_delta = torch.cat(
                    [self.mrope_position_delta, other.mrope_position_delta], dim=0
                )

        for key, val in other.__dict__.items():
            if "_id" in key:
                # set token_ids
                if getattr(self, key, None) is None:
                    setattr(self, key, getattr(other, key, None))
        # other args would be kept intact


class Req(ReqDllmMixin):
    """The input and output status of a request."""

    def __init__(
        self,
        rid: str,
        origin_input_text: str,
        origin_input_ids: List[int],
        sampling_params: SamplingParams,
        return_logprob: bool = False,
        top_logprobs_num: int = 0,
        dllm_config: Optional[DllmConfig] = None,
        token_ids_logprob: List[int] = None,
        stream: bool = False,
        origin_input_ids_unpadded: Optional[Tuple[int]] = None,
        lora_id: Optional[str] = None,
        input_embeds: Optional[List[List[float]]] = None,
        positional_embed_overrides: Optional[PositionalEmbeds] = None,
        token_type_ids: List[int] = None,
        session: Optional[Session] = None,
        custom_logit_processor: Optional[str] = None,
        require_reasoning: bool = False,
        return_hidden_states: bool = False,
        return_routed_experts: bool = False,
        routed_experts_start_len: int = 0,
        return_indexer_topk: bool = False,
        eos_token_ids: Optional[Set[int]] = None,
        bootstrap_host: Optional[str] = None,
        bootstrap_port: Optional[int] = None,
        bootstrap_room: Optional[int] = None,
        disagg_mode: Optional[DisaggregationMode] = None,
        routed_dp_rank: Optional[int] = None,
        disagg_prefill_dp_rank: Optional[int] = None,
        vocab_size: Optional[int] = None,
        priority: Optional[int] = None,
        metrics_collector: Optional[SchedulerMetricsCollector] = None,
        extra_key: Optional[str] = None,
        routing_key: Optional[str] = None,
        dimensions: Optional[int] = None,
        http_worker_ipc: Optional[str] = None,
        time_stats: Optional[
            Union[APIServerReqTimeStats, DPControllerReqTimeStats]
        ] = None,
        return_pooled_hidden_states: bool = False,
        multi_item_delimiter_indices: Optional[List[int]] = None,
    ):
        self.dag_first_offset = 1 << 60
        self.dag_rotate_spans = []
        self.dag_matched_len = 0
        self.dag_locked_nodes = []
        # Input and output info
        self.hkvd_live_selection = None

        self.rid = rid
        # per-request splice budget bounds (custom_params splice_rmin/rmax)
        if isinstance(sampling_params.custom_params, dict):
            from sglang.srt.mem_cache import divergence
            divergence.register_request_budget(rid, sampling_params.custom_params)
        self.origin_input_text = origin_input_text
        self.origin_input_ids_unpadded = (
            origin_input_ids_unpadded
            if origin_input_ids_unpadded
            else origin_input_ids  # Before image padding
        )
        self.origin_input_ids = origin_input_ids
        # Each decode stage's output ids
        self.output_ids = []
        # fill_ids = origin_input_ids + output_ids. Updated if chunked.
        self.fill_ids = []
        self.session = session
        self.input_embeds = input_embeds
        self.positional_embed_overrides = positional_embed_overrides
        self.multi_item_delimiter_indices = multi_item_delimiter_indices

        # For req-level memory management
        self.kv_committed_len = 0
        self.kv_allocated_len = 0
        self.kv_committed_freed = False
        self.kv_overallocated_freed = False

        # for corss-endoder model
        self.token_type_ids = token_type_ids

        # The length of KV that have been removed in swa cache.
        # SWA KV cache eviction behavior differs by cache type:
        # - Radix cache: KV in range [cache_protected_len, swa_evicted_seqlen) is freed manually in
        #   `ScheduleBatch.maybe_evict_swa`; KV in range [0, cache_protected_len) is freed during radix cache eviction.
        # - Chunk cache: KV in range [0, swa_evicted_seqlen) is freed manually in `ScheduleBatch.maybe_evict_swa`.
        self.swa_evicted_seqlen = 0

        # The index of the extend / decode batch
        self.extend_batch_idx = 0
        self.decode_batch_idx = 0

        # For multi-http worker
        self.http_worker_ipc = http_worker_ipc

        # Require reasoning for the request
        self.require_reasoning = require_reasoning

        # State indicating whether the reasoning phase has finished (only meaningful when require_reasoning is True)
        self._is_reasoning_over = False
        self.reasoning_tokens = 0

        # Sampling info
        if isinstance(sampling_params.custom_params, dict):
            sampling_params = copy.copy(sampling_params)
            sampling_params.custom_params = sampling_params.custom_params | {
                "__req__": self
            }
        self.sampling_params = sampling_params
        self.custom_logit_processor = custom_logit_processor
        self.return_hidden_states = return_hidden_states

        # extra key for classifying the request (e.g. cache_salt)
        if lora_id is not None:
            extra_key = (
                extra_key or ""
            ) + lora_id  # lora_id is concatenated to the extra key

        self.extra_key = extra_key
        # Bucketed dynamic NTK: KV is exact only within one NTK bucket, and the
        # radix tree dedups by tokens, so each bucket gets its own namespace.
        from sglang.srt.layers.rotary_embedding.rope_spec import (
            get_model_rope_spec, ntk_buckets, request_bucket)
        if ntk_buckets(get_model_rope_spec()) is not None:
            self.extra_key = f"{extra_key or ''}#ntk{request_bucket(self)}"
        self.lora_id = lora_id
        self.routing_key = routing_key

        # Memory pool info
        self.req_pool_idx: Optional[int] = None
        self.mamba_pool_idx: Optional[torch.Tensor] = None  # shape (1)
        self.mamba_ping_pong_track_buffer: Optional[torch.Tensor] = None  # shape (2)
        self.mamba_next_track_idx: Optional[int] = None  # 0 or 1
        self.mamba_last_track_seqlen: Optional[int] = (
            None  # seq len of the last cached mamba state
        )
        # the branching point seqlen to track mamba state. If set, given by prefix match,
        # it will be the tracked seqlen in the ping pong buffer for the right prefill pass.
        self.mamba_branching_seqlen: Optional[int] = None

        # Check finish
        self.tokenizer = None
        self.finished_reason: Optional[BaseFinishReason] = None
        # finished position (in output_ids), used when checking stop conditions with speculative decoding
        self.finished_len = None
        # Whether this request has finished output
        self.finished_output = None
        # If we want to abort the request in the middle of the event loop,
        # set to_finish instead of directly setting finished_reason.
        # Note: We should never set finished_reason in the middle, the req will get filtered and never respond
        self.to_finish: Optional[BaseFinishReason] = None
        self.stream = stream
        self.eos_token_ids = eos_token_ids
        self.vocab_size = vocab_size
        self.priority = priority

        # For incremental decoding
        # ----- | --------- read_ids -------|
        # ----- |   surr_ids  |
        # xxxxx | xxxxxxxxxxx | xxxxxxxxxxx |
        # ----- ^ ----------- ^ ----------- ^
        # ----- 1 ----------- 2 ----------- 3
        # 1: surr_offset
        # 2: read_offset
        # 3: last token
        self.surr_offset = None  # Surrounding offset to defeat the cleanup algorithm
        self.read_offset = None
        self.decoded_text = ""

        # For multimodal inputs
        self.multimodal_inputs: Optional[MultimodalInputs] = None

        # Prefix info
        # The indices to kv cache for the shared prefix.
        self.prefix_indices: torch.Tensor = torch.empty((0,), dtype=torch.int64)


        self.was_infix_folded = False        # sticky: set once a fold happens, never reset per-round
        self.infix_fold_total = 0            # cumulative folded length across rounds
        self.skip_radix_cache_insert = False
        self.infix_locked_nodes = []
        
 
        # Number of tokens to run prefill.
        self.extend_input_len = 0
        # The relative logprob_start_len in an extend batch
        self.extend_logprob_start_len = 0
        # TODO(ispobock): rename to last_device_node
        self.last_node: Any = None
        self.last_host_node: Any = None
        self.best_match_node: Any = None
        self.host_hit_length = 0
        # Tokens loaded from storage backend (L3) during prefetch for this request
        self.storage_hit_length = 0
        # The node to lock until for swa radix tree lock ref
        self.swa_uuid_for_lock: Optional[int] = None
        # Whether the prefill-time SWA tree lock has been released early
        self.swa_prefix_lock_released: bool = False
        # The prefix length that is inserted into the tree cache
        self.cache_protected_len: int = 0

        # Whether or not if it is chunked. It increments whenever
        # it is chunked, and decrement whenever chunked request is
        # processed.
        self.is_chunked = 0

        # For retraction
        self.is_retracted = False
        # Indicates if the req has ever been retracted.
        self.retracted_stain = False

        # Incremental streamining
        self.send_token_offset: int = 0
        self.send_decode_id_offset: int = 0
        # TODO (Byron): send_output_token_logprobs_offset and send_decode_id_offset can be different in disaggregation mode
        # because the decode server does not have the first output token logprobs
        self.send_output_token_logprobs_offset: int = 0

        # Logprobs (arguments)
        self.return_logprob = return_logprob
        # Start index to compute logprob from.
        self.logprob_start_len = 0
        self.top_logprobs_num = top_logprobs_num
        self.token_ids_logprob = token_ids_logprob
        self.temp_scaled_logprobs = False
        self.top_p_normalized_logprobs = False

        # Logprobs (return values)
        # True means the input logprob has been already sent to detokenizer.
        self.input_logprob_sent: bool = False
        self.input_token_logprobs_val: Optional[List[float]] = None
        self.input_token_logprobs_idx: Optional[List[int]] = None
        self.input_top_logprobs_val: Optional[List[float]] = None
        self.input_top_logprobs_idx: Optional[List[int]] = None
        self.input_token_ids_logprobs_val: Optional[List[float]] = None
        self.input_token_ids_logprobs_idx: Optional[List[int]] = None
        # Temporary holder to store input_token_logprobs.
        self.input_token_logprobs: Optional[List[Tuple[int]]] = None
        self.temp_input_top_logprobs_val: Optional[List[torch.Tensor]] = None
        self.temp_input_top_logprobs_idx: Optional[List[int]] = None
        self.temp_input_token_ids_logprobs_val: Optional[List[float]] = None
        self.temp_input_token_ids_logprobs_idx: Optional[List[int]] = None
        
        if return_logprob:
            # shape: (bs, 1)
            self.output_token_logprobs_val = []
            self.output_token_logprobs_idx = []
            # shape: (bs, k)
            self.output_top_logprobs_val = []
            self.output_top_logprobs_idx = []
            # Can contain either lists or GPU tensors (delayed copy optimization for prefill-only scoring)
            self.output_token_ids_logprobs_val: List[
                Union[List[float], torch.Tensor]
            ] = []
            self.output_token_ids_logprobs_idx = []
        else:
            self.output_token_logprobs_val = self.output_token_logprobs_idx = (
                self.output_top_logprobs_val
            ) = self.output_top_logprobs_idx = self.output_token_ids_logprobs_val = (
                self.output_token_ids_logprobs_idx
            ) = None
        self.hidden_states: List[List[float]] = []
        self.hidden_states_tensor = None  # Note: use tensor instead of list to transfer hidden_states when PD + MTP
        self.output_topk_p = None
        self.output_topk_index = None

        # capture routed experts
        self.return_routed_experts = return_routed_experts
        self.routed_experts_start_len = routed_experts_start_len
        self.routed_experts: Optional[torch.Tensor] = (
            None  # cpu tensor: shape (seqlen, topk)
        )

        self.return_indexer_topk = return_indexer_topk
        self.indexer_topk: Optional[torch.Tensor] = (
            None  # cpu tensor: shape (seqlen, num_indexer_layers, index_topk)
        )
        # Customized info
        self.customized_info: Optional[Dict[str, List[Any]]] = None

        # Embedding (return values)
        self.embedding = None

        # Constrained decoding
        self.grammar_key: Optional[Tuple[str, str]] = None
        self.grammar: Optional[Union[BaseGrammarObject, Future[BaseGrammarObject]]] = (
            None
        )
        self.grammar_wait_ct = 0

        # The number of cached tokens that were already cached in the KV cache
        self.cached_tokens = 0
        self.already_computed = 0

        # Detailed breakdown of cached tokens by source (for HiCache)
        self.cached_tokens_device = 0  # Tokens from device cache (GPU)
        self.cached_tokens_host = 0  # Tokens from host cache (CPU memory)
        self.cached_tokens_storage = 0  # Tokens from L3 storage backend
        self._cache_breakdown_computed = (
            False  # Track if breakdown was already computed
        )

        # Per-request count of verification forward passes.
        self.spec_verify_ct = 0

        # Per-request count of accepted draft tokens (excludes the bonus token).
        self.spec_num_correct_drafts = 0

        # Acceptance histogram for speculative decoding.
        # List index = number of accepted tokens in a step, List value = count of steps with that many accepted tokens.
        # Example: histogram[0] = 5 means 5 steps with 0 accepted tokens, histogram[3] = 10 means 10 steps with 3 accepted tokens.
        self.spec_correct_drafts_histogram: List[int] = []

        # The number of times this request has been retracted / preempted.
        self.retraction_count = 0
        self.retraction_mb_id = None

        # For observability
        self.metrics_collector = metrics_collector
        if time_stats is not None:
            self.time_stats = SchedulerReqTimeStats.new_from_obj(time_stats)
        else:
            self.time_stats = SchedulerReqTimeStats(disagg_mode=disagg_mode)
        self.time_stats.set_metrics_collector(metrics_collector)
        self.time_stats.set_scheduler_recv_time()
        self.has_log_time_stats: bool = False

        # For disaggregation
        self.bootstrap_host: str = bootstrap_host
        self.bootstrap_port: Optional[int] = bootstrap_port
        self.bootstrap_room: Optional[int] = bootstrap_room
        self.skip_radix_cache_insert = bootstrap_host == FAKE_BOOTSTRAP_HOST
        self.disagg_kv_sender: Optional[BaseKVSender] = None

        self.routed_dp_rank: Optional[int] = routed_dp_rank
        self.disagg_prefill_dp_rank: Optional[int] = disagg_prefill_dp_rank

        # the start index of the sent kv cache
        # We want to send it chunk by chunk for chunked prefill.
        # After every chunk forward, we do the following:
        # kv_send(req.input_ids[req.start_send_idx:len(req.fill_ids)])
        # start_send_idx = len(req.fill_ids)
        self.start_send_idx: int = 0

        # For overlap schedule, we delay the kv transfer until `process_batch_result_disagg_prefill` rather than `process_prefill_chunk` in non-overlap
        # This is because kv is not ready in `process_prefill_chunk`.
        # We use `tmp_end_idx` to store the end index of the kv cache to send.
        self.tmp_end_idx: int = -1
        self.metadata_buffer_index: int = -1

        # For Matryoshka embeddings
        self.dimensions = dimensions

        # Whether to return pooled hidden states (pre-head transformer output)
        self.return_pooled_hidden_states = return_pooled_hidden_states
        self.pooled_hidden_state = None

        # For diffusion LLM
        self.init_diffusion_llm(dllm_config)

        # For hisparse
        self.hisparse_staging = False

        self.infix_spans = []          # list of (offset, length, cached_kv_indices)

    @property
    def seqlen(self) -> int:
        """Get the current sequence length of the request."""
        return len(self.origin_input_ids) + len(self.output_ids)

    @property
    def is_prefill_only(self) -> bool:
        """Check if this request is prefill-only (no token generation needed)."""
        # NOTE: when spec is enabled, prefill_only optimizations are disabled

        spec_alg = get_global_server_args().speculative_algorithm
        return self.sampling_params.max_new_tokens == 0 and spec_alg is None

    @property
    def output_ids_through_stop(self) -> List[int]:
        """Get the output ids through the stop condition. Stop position is included."""
        if self.finished_len is not None:
            return self.output_ids[: self.finished_len]
        return self.output_ids

    def _cache_commit_len(self) -> int:
        # Report only the prompt prefix so thinking + answer fall into the
        # overallocated range and are reclaimed by release_kv_cache. #22373.
        if get_global_server_args().strip_thinking_cache and self.reasoning_tokens > 0:
            return min(self.kv_committed_len, len(self.origin_input_ids))
        return self.kv_committed_len

    def pop_committed_kv_cache(self) -> int:
        """Return the length of committed KV cache and mark them as freed."""
        assert (
            not self.kv_committed_freed
        ), f"Committed KV cache already freed ({self.kv_committed_len=})"
        self.kv_committed_freed = True
        return self._cache_commit_len()

    def pop_overallocated_kv_cache(self) -> Tuple[int, int]:
        """Return the range of over-allocated KV cache and mark them as freed."""

        # NOTE: This function is called when there is over-allocation of KV cache.
        # Over-allocation: we allocate more KV cache than the committed length.
        # e.g., speculative decoding may allocate more KV cache than actually used.
        assert (
            not self.kv_overallocated_freed
        ), f"Overallocated KV cache already freed, {self.kv_committed_len=}, {self.kv_allocated_len=}"
        self.kv_overallocated_freed = True
        return self._cache_commit_len(), self.kv_allocated_len

    def update_spec_correct_drafts_histogram(self, num_correct_drafts: int):
        """Update the speculative decoding acceptance histogram.

        Args:
            num_correct_drafts: Number of correct draft tokens (no bonus) in this step.
        """
        if len(self.spec_correct_drafts_histogram) <= num_correct_drafts:
            self.spec_correct_drafts_histogram.extend(
                [0] * (num_correct_drafts - len(self.spec_correct_drafts_histogram) + 1)
            )
        self.spec_correct_drafts_histogram[num_correct_drafts] += 1

    def extend_image_inputs(self, image_inputs):
        if self.multimodal_inputs is None:
            self.multimodal_inputs = image_inputs
        else:
            self.multimodal_inputs.merge(image_inputs)

    def finished(self) -> bool:
        # Whether request reached finished condition
        return self.finished_reason is not None
    #==============================FABLE========================================    
    def init_next_round_input(
        self,
        tree_cache: Optional[BasePrefixCache] = None,
        cow_mamba: Optional[bool] = None,
    ):
        if self.is_dllm():
            self._init_fill_ids_for_dllm()
            self.determine_dllm_phase()
        else:
            self.fill_ids = self.origin_input_ids + self.output_ids

        input_len = len(self.fill_ids)

        if (
            self.session is not None
            and self.session.streaming
            and self.return_logprob
            and self.logprob_start_len >= 0
        ):
            logger.warning(
                "logprob_start_len=%d is not supported for streaming sessions "
                "and will be ignored (rid=%s). Only new-token logprobs are returned.",
                self.logprob_start_len,
                self.rid,
            )
            self.logprob_start_len = -1

        max_prefix_len = input_len - 1
        if self.return_logprob and self.logprob_start_len >= 0:
            max_prefix_len = min(max_prefix_len, self.logprob_start_len)
        max_prefix_len = max(max_prefix_len, 0)
        token_ids = self.fill_ids[:max_prefix_len]

        if self.positional_embed_overrides is not None:
            max_prefix_len = 0
            token_ids = []

        # reset fold record every round
        self.infix_fold_len = 0
        self.is_infix_graph_req = False
        

        # ── HKVD probe mode: when set, we DO NOT fold the infix run, so that
        #    prefill computes fresh KV/V for the infix tokens. We still keep
        #    match_result.infix_spans intact so prepare_for_extend can publish
        #    forward_batch.infix_rotate for the probe to read. ──────────────
        _hkvd = os.environ.get("SGLANG_HKVD_LOG", "0") == "1"

        if tree_cache is not None:
            from sglang.srt.mem_cache.bucket_namespace import set_request_bucket
            set_request_bucket(getattr(tree_cache, 'tree', None), self)
            if cow_mamba is None:
                cow_mamba = tree_cache.supports_mamba()
            # SGLANG_SPLICE_FOLD_ACCOUNTING_FIX: a fold copy made by an earlier
            # call that no prefill consumed yet (a waiting request can be
            # re-initialized before admission) is about to be dropped by the
            # fresh match below: free it and stop counting it, instead of
            # leaking it and double counting splice_fold_len.
            _pending = getattr(self, "pending_fold_slots", None)
            if _pending and SGLANG_SPLICE_FOLD_ACCOUNTING_FIX:
                for _own in _pending:
                    tree_cache.token_to_kv_pool_allocator.free(_own)
                    self.splice_fold_len = max(
                        0, int(getattr(self, "splice_fold_len", 0)) - int(_own.numel()))
            self.pending_fold_slots = []
            # pending repair gaps belong to this round's match only
            self.front_repair_gaps = None
            with timed("init.match_prefix_full"):
              match_result = tree_cache.match_prefix(
                MatchPrefixParams(
                    key=RadixKey(token_ids=token_ids, extra_key=self.extra_key),
                    req=self,
                    cow_mamba=cow_mamba,
                )
              )
              # Bucketed dynamic NTK (rope_spec): any cache type -- reuse only
              # KV computed in this request's bucket; cut the prefix at the
              # first slot from another bucket and match again with that key.
              from sglang.srt.layers.rotary_embedding.rope_spec import (
                  bucket_match_len, get_model_rope_spec, ntk_buckets)
              if ntk_buckets(get_model_rope_spec()) is not None:
                  _di = match_result.device_indices
                  _k = bucket_match_len(self, _di)
                  _k -= _k % max(1, getattr(tree_cache, "page_size", 1) or 1)
                  if _di is not None and _k < int(_di.numel()):
                      match_result = tree_cache.match_prefix(
                          MatchPrefixParams(
                              key=RadixKey(token_ids=token_ids[:_k], extra_key=self.extra_key),
                              req=self,
                              cow_mamba=cow_mamba,
                          )
                      )
            import time as _time; _tp1 = _time.perf_counter()
            # ── persist infix spans on the request for prepare_for_extend ──
            self.infix_spans = list(getattr(match_result, "infix_spans", []))
            self.dag_matched_len = max(
                int(getattr(self, "dag_matched_len", 0)),
                int(getattr(match_result, "dag_matched_len", 0)),
            )
            self.dag_first_offset = min(int(getattr(self, "dag_first_offset", 1 << 60)), int(getattr(match_result, "dag_first_offset", 1 << 60)))
            # ── DAG position correction: merged segments inside the prefix
            #    whose stored position differs from their query position need
            #    the same RoPE delta-rotation the fold path used. Reuse
            #    infix_rotate_meta / the span tuples verbatim — forward_extend
            #    doesn't care whether a span came from a fold or a dag hop. ──
            
            self.dag_rotate_spans = []
            _plen_new = int(match_result.device_indices.numel())
            for (q_off, ins_off, length, slots, node_id) in self.infix_spans:
                if slots is not None and int(q_off) < _plen_new:
                    self.dag_rotate_spans.append(
                        (int(q_off), int(ins_off), int(length), slots, node_id)
                    )
            """print(f"[DAG-BUILD] rid={self.rid[:8]} spans_in={len(self.infix_spans)} "
                  f"rot_out={len(self.dag_rotate_spans)} plen={_plen_new}")"""      
            new_locks = list(getattr(match_result, "dag_locked_nodes", ()))
            if new_locks:
                if not hasattr(self, "dag_locked_nodes"):
                    self.dag_locked_nodes = []
                self.dag_locked_nodes.extend(new_locks)
            _run = getattr(match_result, "infix_spans", ())
            """print(f"[FOLD-SRC] rid={getattr(self,'rid','')[:8]} "
                  f"n={len(_run)} first_len={len(_run[0]) if _run else 0}")"""
            self.is_infix_graph_req = getattr(match_result, "is_infix_graph_req", False)
            self.infix_fold_len = getattr(match_result, "infix_fold_len", 0)
            if envs.SGLANG_RADIX_FORCE_MISS.get():
                match_result = zero_match_result(tree_cache, match_result)
            # Transfer the lock instead of bare-overwriting self.last_node: this
            # match_result.last_device_node was never locked by anything else,
            # so leaving the old value's lock in place (leak) while pointing
            # last_node at an unlocked new node creates a real ref-count
            # deficit. Under stable trie matching the fresh match here almost
            # always reproduces the exact node cache_unfinished_req's own
            # dec/inc roll last set last_node to (a few lines below, in the
            # *previous* round), so this is normally a same-node no-op -- but
            # under concurrent DAG-merge churn (radix_cache_cpp.py's
            # tree_walk_dag), the same prefix can re-resolve to a *different*
            # node between the two calls. Without this transfer, that
            # silently orphans the old node's lock (leak) and leaves the new
            # one unlocked, so a later dec_lock_ref on it (the next roll, or
            # cache_finished_req's final release) decrements a lock that was
            # never acquired -- on a popular shared ancestor (walk_to_root
            # walks the whole chain), enough of these from unrelated requests
            # eventually drive its ref_count to zero early and crash whatever
            # request's turn it is next, even one with perfectly correct
            # accounting of its own.
            #
            # Only transfer when this request actually HOLDS a lock, i.e. it
            # has been admitted (req_pool_idx is set on admission and cleared
            # after cache_finished_req releases the lock). A request still in
            # the waiting queue holds none -- PrefillAdder takes its own lock
            # on admission -- so locking here too left one extra lock per
            # request that cache_finished_req's single dec never released:
            # every ingested document stayed pinned, protected_size grew to
            # the whole pool, and admission spun forever on NO_TOKEN (qasper
            # n=64: protected=40071 of 40216 with nothing running).
            _new_last_node = match_result.last_device_node
            if self.req_pool_idx is not None and self.last_node != _new_last_node:
                if self.last_node is not None:
                    tree_cache.dec_lock_ref(self.last_node)
                tree_cache.inc_lock_ref(_new_last_node)
            (
                self.prefix_indices,
                self.last_node,
                self.last_host_node,
                self.best_match_node,
                self.host_hit_length,
                self.mamba_branching_seqlen,
            ) = (
                match_result.device_indices,
                match_result.last_device_node,
                match_result.last_host_node,
                match_result.best_match_node,
                match_result.host_hit_length,
                match_result.mamba_branching_seqlen,
            )
            # SGLANG_DAG_INPLACE_SHARE: an admitted (chunked) request never
            # moves backwards. Its rows up to inplace_prefilled_len (set by
            # cache_unfinished_req) are already computed in its own
            # req_to_token row, but the re-match can come back shorter: the
            # tree could not record them (the insert stops at a slot borrowed
            # in place), or the repair trim of the shared document is applied
            # again on every chunk (arm C's fixed budget always trims).
            # Restarting there recomputed the same rows into fresh slots every
            # round -- capped at the next REUSE span by add_chunked_req --
            # until the KV pool ran dry. Repair applies once, when the
            # document is first reused.
            _progress = min(int(getattr(self, "inplace_prefilled_len", 0) or 0),
                            max_prefix_len)
            if (self.req_pool_idx is not None
                    and _progress > len(self.prefix_indices)):
                self.prefix_indices = tree_cache.req_to_token_pool.req_to_token[
                    self.req_pool_idx, :_progress
                ].to(dtype=self.prefix_indices.dtype, device=self.prefix_indices.device)

            #================================Aliased[NEW]=====================================
            # ── HKVD-SELECTIVE ALIAS FOLD (zero-copy, selection-aware) ───────
            # clone_kv_slots ALIASES donor slots (no copy, no fresh memory).
            # Donor nodes stay LOCKED for the request lifetime; released once
            # in cache_finished_req by dropping the lock (never by freeing).
            # NEW: consumes tree_cache.hkvd_selection_by_node — the per-node
            # dirty-token sets published by the live selector. Because
            # prefix_indices must be CONTIGUOUS, each fold is truncated at the
            # first page containing a dirty token; that token and everything
            # after it fall through to normal prefill (genuine recompute).
            run = getattr(match_result, "infix_spans", ())
            _hkvd_fold = os.environ.get("SGLANG_HKVD_FOLD", "0") == "1"
            self.was_infix_folded   = False
            self.infix_owned        = None
            self.infix_locked_nodes = []
            self.infix_rotate_meta  = []
            self.infix_fold_total   = 0
            if (
                run
                and _hkvd_fold
                and self.positional_embed_overrides is None
                and not self.is_dllm()
                and not (self.return_logprob and self.logprob_start_len >= 0)
            ):
                locked_nodes = []
                try:
                    run = [s for s in run if int(s[0]) >= len(self.prefix_indices)]
                    if not run:
                        raise RuntimeError("no foldable blocks outside prefix")

                    B = int(getattr(tree_cache, "page_size", 1)) or 1

                    # ── PROFITABILITY GUARD: skip spans too small to pin ──
                    _min_env = int(os.environ.get("SGLANG_INFIX_MIN_FOLD", "0"))
                    MIN_FOLD_TOKENS = B #_min_env if _min_env > 0 else 2 * B
                    run = [s for s in run if int(s[2]) >= MIN_FOLD_TOKENS]
                    if not run:
                        raise RuntimeError("all spans below profitability threshold")

                    # ── HEADROOM GUARD: don't pin donors when pool is tight ──
                    fold_tokens = sum(int(s[2]) for s in run)
                    try:
                        free_size = tree_cache.token_to_kv_pool_allocator.available_size()
                    except Exception:
                        free_size = 0
                    try:
                        evictable_size = tree_cache.evictable_size()
                    except Exception:
                        evictable_size = 0
                    remaining_need = (
                        len(self.fill_ids) - len(self.prefix_indices) - fold_tokens
                        + int(getattr(self.sampling_params, "max_new_tokens", 0) or 0)
                    )
                    HEADROOM_FACTOR = float(
                        os.environ.get("SGLANG_INFIX_HEADROOM", "1.5")
                    )
                    if (free_size + evictable_size - fold_tokens
                            < remaining_need * HEADROOM_FACTOR):
                        raise RuntimeError(
                            f"insufficient headroom: free={free_size} "
                            f"evictable={evictable_size} pinning={fold_tokens} "
                            f"need~{remaining_need}"
                        )

                    # ── SELECTION MAP: donor node_id -> dirty local idx set ──
                    sel_map = getattr(tree_cache, "hkvd_selection_by_node", None) or {}

                    fold_idx_list, rotate_meta = [], []
                    _seen_nodes = set()

                    for span in run:
                        offset  = int(span[0])
                        ins_off = int(span[1])
                        length  = int(span[2])
                        cidx    = span[3].to(self.prefix_indices.device,
                                             dtype=self.prefix_indices.dtype)
                        node_id = span[4] if len(span) > 4 else None

                        # ── CONSUME SELECTION: truncate at first dirty page ──
                        stop_after = False
                        sel = sel_map.get(node_id) if node_id is not None else None
                        if sel:
                            dirty = [int(i) for i in sel if 0 <= int(i) < length]
                            if dirty:
                                first = (min(dirty) // B) * B  # page-align down
                                if first <= 0:
                                    # span begins with a dirty page: nothing
                                    # foldable here or after (contiguity)
                                    break
                                cidx = cidx[:first]
                                length = first
                                stop_after = True

                        if length <= 0 or cidx.numel() == 0:
                            break

                        fold_idx_list.append(cidx)
                        rotate_meta.append((offset, ins_off, length))
                        # lock each donor node exactly ONCE (many spans share a
                        # node). Locks HELD for the request lifetime (aliased).
                        if node_id is not None and node_id not in _seen_nodes:
                            tree_cache.tree.lock_ref(node_id, True)
                            locked_nodes.append(node_id)
                            _seen_nodes.add(node_id)

                        if stop_after:
                            break  # rest of this span + later spans -> prefill

                    if fold_idx_list:
                        donor = torch.cat(fold_idx_list)
                        # zero-copy: returns the donor slots themselves (aliased)
                        owned = tree_cache.clone_kv_slots(donor)

                        if owned is None:
                            raise RuntimeError("alias failed; fallback to prefill")
                        owned = owned.to(self.prefix_indices.device,
                                         dtype=self.prefix_indices.dtype)

                        max_total = len(self.fill_ids) - 1
                        if len(self.prefix_indices) + owned.numel() > max_total:
                            owned = owned[: max_total - len(self.prefix_indices)]
                        if B > 1 and owned.numel() % B != 0:
                            owned = owned[: (owned.numel() // B) * B]

                        if owned.numel() == 0:
                            raise RuntimeError("nothing left to fold after clip")

                        self.prefix_indices     = torch.cat([self.prefix_indices, owned])
                        self.infix_fold_len     = int(owned.numel())
                        # SHARED alias: donors stay locked, slots are never freed
                        # by this request, and prefix_indices must not be treated
                        # as insertable interior-owned KV.
                        self.was_infix_folded   = True
                        self.infix_owned        = None
                        self.infix_locked_nodes = locked_nodes
                        self.infix_rotate_meta  = rotate_meta
                        self.infix_fold_total   = int(owned.numel())
                        logger.info(
                            f"[infix] ALIAS fold: folded={owned.numel()} "
                            f"runs={len(rotate_meta)} "
                            f"(shared, zero-copy, selection-aware)"
                        )
                    else:
                        raise RuntimeError(
                            "selection left nothing foldable; full prefill"
                        )
                except Exception as e:
                    # on any failure, make sure donors are not left locked
                    for nid in locked_nodes:
                        try:
                            tree_cache.tree.lock_ref(nid, False)
                        except Exception:
                            pass
                    self.was_infix_folded   = False
                    self.infix_owned        = None
                    self.infix_locked_nodes = []
                    self.infix_rotate_meta  = []
                    self.infix_fold_total   = 0
                    logger.warning(f"[infix] alias fold skipped: {e}")
            # ─────────────────────────────────────────────────────────────────
            #===============================================================================

            if match_result.cache_protected_len is not None:
                self.cache_protected_len = match_result.cache_protected_len
            else:
                self.cache_protected_len = len(self.prefix_indices)

            if self.is_dllm():
                self._update_block_offset_for_dllm()

        if (
            self.is_retracted
            and self.multimodal_inputs is not None
            and self.multimodal_inputs.mrope_positions is not None
        ):
            from sglang.srt.managers.mm_utils import (
                extend_mrope_positions_for_retracted_request,
            )

            self.multimodal_inputs.mrope_positions = (
                extend_mrope_positions_for_retracted_request(
                    self.multimodal_inputs.mrope_positions, len(self.output_ids)
                )
            )
        self.splice_segs = []            # kept for diff-mode debugging only
        if not hasattr(self, "splice_locked_nodes"):
            self.splice_locked_nodes = []
        self.splice_fold_len = int(getattr(self, "splice_fold_len", 0))
        # 1(b)/Phase 2: list of (offset, length, own_slots) for mid-round
        # REUSE spans found by find_gap_spans, in increasing offset order.
        # Consumed (and possibly partially discarded, if a later chunk-cap
        # truncates the round short of some of them) in prepare_for_extend.
        if not hasattr(self, "splice_gap_spans"):
            self.splice_gap_spans = []
        # SGLANG_SPLICE_SCATTER_ENABLE: in-progress alternating KEEP/RECOMPUTE
        # island partition for the donor span currently being consumed by
        # dag_splice._splice_fold_scatter, persisted across scheduling rounds
        # (a single span can take many rounds to fully fold). None when no
        # scatter partition is in flight. See dag_splice.py's
        # _score_and_partition/_splice_fold_scatter for the producer/consumer.
        if not hasattr(self, "scatter_plan"):
            self.scatter_plan = None
            self.scatter_plan_idx = 0
            self.scatter_plan_q_off = None
            self.scatter_plan_node_id = None
            self.scatter_plan_node_off_base = None
        # Marker for the cursor value we last searched from. init_next_round_input
        # can run more than once for the same request before prepare_for_extend
        # actually consumes the result (observed in practice - same cursor,
        # called twice in a row); re-searching then would re-materialize
        # (alloc + K/V copy) the same spans and leak the earlier allocation
        # when overwritten. The search result is a pure function of
        # cursor+plan+tree-state, so skipping whenever cursor is unchanged
        # from the last search is always correct, not just a workaround.
        if not hasattr(self, "_gap_search_cursor"):
            self._gap_search_cursor = None
        import time as _time
        from sglang.srt.mem_cache.splice_timing import add as _tadd
        _tp2 = _time.perf_counter()
        if "_tp1" in dir():
            _tadd("init.post_match", _tp2 - _tp1)
        from sglang.srt.constants import NO_REUSE_RID_PREFIX
        if SGLANG_DAG_SPLICE and tree_cache is not None \
                and _splice_backend_rope_ok() \
                and len(self.fill_ids) > len(self.prefix_indices) \
                and not str(self.rid).startswith(NO_REUSE_RID_PREFIX):
            # walk_plan rescans the whole sequence (anchor hashing over all
            # of fill_ids) - compute it ONCE per round and share it between
            # fold and splice_segs instead of calling it twice.
            with timed("splice.walk_plan"):
                plan = tree_cache.tree.walk_plan(
                    self.fill_ids, MIN_REUSE, SGLANG_SPLICE_DISABLE_DAG_MERGE
                )
            # SGLANG_ROPE_CROSS_BUCKET_MAX_GAP (bucketed dynamic NTK): fill the
            # plan's misses from neighbouring NTK buckets; returns `plan`
            # unchanged when off
            from sglang.srt.mem_cache.bucket_namespace import cross_bucket_plan
            with timed("splice.cross_bucket_plan"):
                plan = cross_bucket_plan(
                    tree_cache.tree, self, self.fill_ids, plan, MIN_REUSE,
                    SGLANG_SPLICE_DISABLE_DAG_MERGE,
                    getattr(tree_cache, "page_size", 1) or 1)
            # SGLANG_SPLICE_GAP_PROBE: hold back the probed run (round 1) or
            # measure it and fold its rest back in (round 2)
            from sglang.srt.mem_cache.dag_splice import gap_probe_step
            _tf = _time.perf_counter()
            plan = gap_probe_step(self, tree_cache, plan, MIN_REUSE)
            _tadd("init.gap_probe_step", _time.perf_counter() - _tf)

            # separate kill-switch from SGLANG_DAG_SPLICE: fold writes KV for
            # real (no diff-mode compare). L0 verified exact; L1+ reuses a
            # donor's context-dependent KV as an accepted approximation.
            appended = 0
            if os.environ.get("SGLANG_SPLICE_FOLD_ENABLE") == "1":
                from sglang.srt.mem_cache.dag_splice import (
                    SGLANG_SPLICE_SCATTER_ENABLE,
                    splice_fold_contiguous,
                    _splice_fold_scatter,
                )
                with timed_sync("splice.fold"):  # fold writes KV on the GPU
                    if SGLANG_SPLICE_SCATTER_ENABLE:
                        appended = _splice_fold_scatter(self, tree_cache, plan)
                    else:
                        appended = splice_fold_contiguous(self, tree_cache, MIN_REUSE, plan)
            if appended:
                self.splice_fold_len += appended
                """print(f"[SPLICE-FOLD] rid={self.rid[:8]} skipped={appended} "
                      f"plen={len(self.prefix_indices)}", flush=True)"""

            if os.environ.get("SGLANG_SPLICE_HEAD_PROBE_DEBUG") == "1" and \
                    getattr(self, "head_probe", None) is not None:
                print(f"[HEAD-PROBE-PLAN] rid={self.rid} prefix={len(self.prefix_indices)} "
                      f"fold={appended} plan={[tuple(int(x) for x in s) for s in plan if s[0] == 1][:6]}",
                      flush=True)
            # plan REUSE segments still ahead of the (possibly fold-extended)
            # prefix, for apply_splice to validate/splice in diff_mode.
            cursor = len(self.prefix_indices)
            self.splice_segs = [
                seg for seg in plan if seg[0] == 1 and seg[1] >= cursor
            ]

            # 1(b)/Phase 2: look for qualifying REUSE spans strictly inside
            # this round's prospective window (not the leading edge - fold
            # above already took whatever was reachable there). Gated
            # separately from SGLANG_SPLICE_FOLD_ENABLE per the plan (own
            # kill switch, can't regress the already-validated leading-edge
            # fold). Not supported yet under DP attention / two-batch-overlap
            # / spec decoding (assume batch.extend_lens == [r.extend_input_len
            # for r in reqs], which this feature deliberately breaks), nor
            # input_embeds / positional_embed_overrides / return_logprob
            # (their prepare_for_extend slicing assumes a dense row for
            # every position in [prefix_len, prefix_len+extend_input_len),
            # which a gap span violates).
            # prefill attention over a gap's KV is only planned by
            # FlashInferAttnBackend (update_with_gap_spans)
            _args = get_global_server_args()
            if (os.environ.get("SGLANG_SPLICE_GAP_FOLD_ENABLE") == "1"
                    and (_args.prefill_attention_backend or _args.attention_backend) == "flashinfer"
                    and not get_global_server_args().enable_dp_attention
                    and not get_global_server_args().enable_two_batch_overlap
                    and get_global_server_args().speculative_algorithm is None
                    and self.input_embeds is None
                    and self.positional_embed_overrides is None
                    # output-token logprobs only (logprob_start_len at the
                    # prompt's end, the default for return_logprob without a
                    # start) compute no input logprobs, so gaps are fine
                    and (not self.return_logprob
                         or self.logprob_start_len >= len(self.origin_input_ids))):
                # drop stale entries: cursor has advanced past them since
                # they were found, meaning a completed round already folded
                # them (their slots are real req_to_token entries now - not
                # a leak to drop the reference here).
                self.splice_gap_spans = [
                    g for g in self.splice_gap_spans if g[0] >= cursor
                ]
                # SGLANG_SPLICE_FRONT_REPAIR / SGLANG_SPLICE_INTERIOR_REPAIR:
                # a span whose repaired blocks are computed this round (left
                # by match_prefix or the fold above); its already-scored KEEP
                # runs go in as the first gaps. Runs regardless of
                # _gap_search_cursor -- a repeat match_prefix at the same
                # cursor re-produces them. Only runs ending before any gap
                # already held are taken (a repeat's gaps are exactly the
                # held ones), so no held gap's slots are ever dropped.
                if getattr(self, "front_repair_gaps", None):
                    from sglang.srt.mem_cache.dag_splice import materialize_front_repair_gaps
                    limit = min((g[0] for g in self.splice_gap_spans),
                                default=len(self.fill_ids))
                    _tf = _time.perf_counter()
                    spans = materialize_front_repair_gaps(
                        self, tree_cache, cursor, len(self.fill_ids) - 1, limit)
                    _tadd("init.front_repair_gaps", _time.perf_counter() - _tf)
                    self.splice_gap_spans = spans + self.splice_gap_spans
                _tadd("init.to_max_gaps", _time.perf_counter() - _tp2)
                max_gaps = int(os.environ.get("SGLANG_SPLICE_MAX_GAPS_PER_ROUND", "1"))
                if (cursor != self._gap_search_cursor
                        and len(self.splice_gap_spans) < max_gaps):
                    from sglang.srt.mem_cache.dag_splice import find_gap_spans
                    # never absorb the last token: extend must compute >= 1 token
                    gap_end = len(self.fill_ids) - 1
                    search_from = (self.splice_gap_spans[-1][0] + self.splice_gap_spans[-1][1]
                                   if self.splice_gap_spans else cursor)
                    if gap_end > search_from:
                        with timed("splice.find_gaps"):
                            self.splice_gap_spans.extend(find_gap_spans(
                                self, tree_cache, plan, search_from, gap_end,
                                max_gaps=max_gaps - len(self.splice_gap_spans)))
                    self._gap_search_cursor = cursor
                if os.environ.get("SGLANG_SPLICE_HEAD_PROBE_DEBUG") == "1" and \
                        getattr(self, "head_probe", None) is not None:
                    print(f"[HEAD-PROBE-GAPS] rid={self.rid} cursor={cursor} "
                          f"gaps={[(int(g[0]), int(g[1])) for g in self.splice_gap_spans]}",
                          flush=True)

        _tadd("init.splice_block", _time.perf_counter() - _tp2)
        self.set_extend_input_len(len(self.fill_ids) - len(self.prefix_indices))


    # Based on https://github.com/vllm-project/vllm/blob/7a64d24aad69e4d2548aa0bf528d9fe63428ab01/vllm/transformers_utils/detokenizer.py#L194-L313
    def init_incremental_detokenize(self):
        first_iter = self.surr_offset is None or self.read_offset is None

        output_ids = self.output_ids_through_stop

        if first_iter:
            self.read_offset = len(self.origin_input_ids_unpadded)
            self.surr_offset = max(
                self.read_offset - INIT_INCREMENTAL_DETOKENIZATION_OFFSET, 0
            )
            self.surr_and_decode_ids = (
                self.origin_input_ids_unpadded[self.surr_offset :] + output_ids
            )
            self.cur_decode_ids_len = len(output_ids)
        else:
            self.surr_and_decode_ids.extend(output_ids[self.cur_decode_ids_len :])
            self.cur_decode_ids_len = len(output_ids)

        return self.surr_and_decode_ids, self.read_offset - self.surr_offset

    def tail_str(self) -> str:
        # Check stop strings and stop regex patterns together
        if (
            len(self.sampling_params.stop_strs) == 0
            and len(self.sampling_params.stop_regex_strs) == 0
        ):
            return ""

        max_len_tail_str = max(
            self.sampling_params.stop_str_max_len + 1,
            self.sampling_params.stop_regex_max_len + 1,
        )

        tail_len = min(max_len_tail_str, len(self.output_ids))
        return self.tokenizer.decode(self.output_ids[-tail_len:])

    def check_match_stop_str_prefix(self) -> bool:
        """
        Check if the suffix of tail_str overlaps with any stop_str prefix
        """
        if not self.sampling_params.stop_strs:
            return False

        tail_str = self.tail_str()

        # Early return if tail_str is empty
        if not tail_str:
            return False

        for stop_str in self.sampling_params.stop_strs:
            if not stop_str:
                continue
            # Check if stop_str is contained in tail_str (fastest check first)
            if stop_str in tail_str:
                return True

            # Check if tail_str suffix matches stop_str prefix
            # Only check if stop_str is not empty, it's for stream output
            min_len = min(len(tail_str), len(stop_str))
            for i in range(1, min_len + 1):
                if tail_str[-i:] == stop_str[:i]:
                    return True

        return False

    def _check_token_based_finish(self, new_accepted_tokens: List[int]) -> bool:
        if self.sampling_params.ignore_eos:
            return False

        # Check stop token ids
        matched_eos = False

        for i, token_id in enumerate(new_accepted_tokens):
            if self.sampling_params.stop_token_ids:
                matched_eos |= token_id in self.sampling_params.stop_token_ids
            if self.eos_token_ids:
                matched_eos |= token_id in self.eos_token_ids
            if self.tokenizer is not None:
                matched_eos |= token_id == self.tokenizer.eos_token_id
                if self.tokenizer.additional_stop_token_ids:
                    matched_eos |= token_id in self.tokenizer.additional_stop_token_ids
            if matched_eos:
                self.finished_reason = FINISH_MATCHED_TOKEN(matched=token_id)
                matched_pos = len(self.output_ids) - len(new_accepted_tokens) + i
                self.finished_len = matched_pos + 1
                return True

        return False

    def _check_str_based_finish(self):
        if (
            len(self.sampling_params.stop_strs) > 0
            or len(self.sampling_params.stop_regex_strs) > 0
        ):
            tail_str = self.tail_str()

            # Check stop strings
            if len(self.sampling_params.stop_strs) > 0:
                for stop_str in self.sampling_params.stop_strs:
                    if stop_str in tail_str or stop_str in self.decoded_text:
                        self.finished_reason = FINISH_MATCHED_STR(matched=stop_str)
                        return True

            # Check stop regex
            if len(self.sampling_params.stop_regex_strs) > 0:
                for stop_regex_str in self.sampling_params.stop_regex_strs:
                    if re.search(stop_regex_str, tail_str):
                        self.finished_reason = FINISHED_MATCHED_REGEX(
                            matched=stop_regex_str
                        )
                        return True

        return False

    def _check_vocab_boundary_finish(self, new_accepted_tokens: List[int] = None):
        for i, token_id in enumerate(new_accepted_tokens):
            if token_id > self.vocab_size or token_id < 0:
                offset = len(self.output_ids) - len(new_accepted_tokens) + i
                if self.sampling_params.stop_token_ids:
                    self.output_ids[offset] = next(
                        iter(self.sampling_params.stop_token_ids)
                    )
                if self.eos_token_ids:
                    self.output_ids[offset] = next(iter(self.eos_token_ids))
                self.finished_reason = FINISH_MATCHED_STR(matched="NaN happened")
                self.finished_len = offset + 1
                return True

        return False

    def check_finished(self, new_accepted_len: int = 1):
        if self.finished():
            return

        if self.to_finish:
            self.finished_reason = self.to_finish
            self.to_finish = None
            return

        if len(self.output_ids) >= self.sampling_params.max_new_tokens:
            self.finished_reason = FINISH_LENGTH(
                length=self.sampling_params.max_new_tokens
            )
            self.finished_len = self.sampling_params.max_new_tokens
            return

        if self.grammar is not None:
            if self.grammar.is_terminated():
                self.finished_reason = FINISH_MATCHED_TOKEN(matched=self.output_ids[-1])
                return

        new_accepted_tokens = self.output_ids[-new_accepted_len:]

        if self._check_token_based_finish(new_accepted_tokens):
            return

        if self._check_vocab_boundary_finish(new_accepted_tokens):
            return

        if self._check_str_based_finish():
            return

    def reset_for_retract(self):
        # Increment retraction count before resetting other state. We should not reset this
        # since we are tracking the total number of retractions for each request.
        self.retraction_count += 1

        self.prefix_indices = torch.empty((0,), dtype=torch.int64)
        self.routed_experts = None
        self.indexer_topk = None
        self.last_node = None
        self.cache_protected_len = 0
        self.swa_uuid_for_lock = None
        self.swa_prefix_lock_released = False
        self.extend_input_len = 0
        self.is_retracted = True
        self.retracted_stain = True
        self.input_token_logprobs = None
        self.temp_input_top_logprobs_val = None
        self.temp_input_top_logprobs_idx = None
        self.extend_logprob_start_len = 0
        self.is_chunked = 0
        self.mamba_pool_idx = None
        self.mamba_ping_pong_track_buffer = None
        self.mamba_next_track_idx = None
        self.mamba_last_track_seqlen = None
        self.mamba_branching_seqlen = None
        self.already_computed = 0
        self.kv_allocated_len = 0
        self.kv_committed_len = 0
        self.kv_committed_freed = False
        self.kv_overallocated_freed = False
        self.swa_evicted_seqlen = 0
        self.extend_batch_idx = 0
        self.decode_batch_idx = 0

        # When using input_embeds, we cannot easily mix the original input embeddings
        # with the newly generated output token IDs during re-prefill of retracted request.
        # output_ids will have no use, but will lead to wrong size cache indexes.
        # Therefore, we discard the generated output_ids and restart prefill and generation
        # to ensure shape consistency in KV cache.
        if self.input_embeds is not None:
            self.output_ids = []

    def offload_kv_cache(self, req_to_token_pool, token_to_kv_pool_allocator):
        token_indices = req_to_token_pool.req_to_token[
            self.req_pool_idx, : self.seqlen - 1
        ]
        # Copies over both the kv cache and mamba state if available
        self.kv_cache_cpu = token_to_kv_pool_allocator.get_cpu_copy(
            token_indices, mamba_indices=self.mamba_pool_idx
        )

    def load_kv_cache(self, req_to_token_pool, token_to_kv_pool_allocator):
        token_indices = req_to_token_pool.req_to_token[
            self.req_pool_idx, : self.seqlen - 1
        ]
        # Loads both the kv cache and mamba state if exists
        token_to_kv_pool_allocator.load_cpu_copy(
            self.kv_cache_cpu, token_indices, mamba_indices=self.mamba_pool_idx
        )
        del self.kv_cache_cpu

    def log_time_stats(self):
        # If overlap schedule, we schedule one decode batch ahead so this gets called twice.
        if self.has_log_time_stats:
            return

        bootstrap_info = (
            f", bootstrap_room={self.bootstrap_room}"
            if self.bootstrap_room is not None
            else ""
        )
        prefix = (
            f"ReqTimeStats("
            f"rid={self.rid}{bootstrap_info}, "
            f"input_len={len(self.origin_input_ids)}, "
            f"cached_input_len={self.cached_tokens}, "
            f"output_len={len(self.output_ids)}, "
            f"type={self.time_stats.disagg_mode_str()})"
        )
        logger.info(f"{prefix}: {self.time_stats.convert_to_duration()}")
        self.has_log_time_stats = True

    def set_extend_input_len(self, extend_input_len: int):
        # Setting extend_input_len and computing the relative logprob_start_len in an extend batch
        #
        # Key variables:
        # - logprob_start_len: Absolute position in full sequence where logprob computation begins
        # - extend_logprob_start_len: Relative position within current extend batch where logprob computation begins
        # - extend_input_len: Number of tokens that need to be processed in this extend batch
        self.extend_input_len = extend_input_len
        if self.logprob_start_len == -1:
            logprob_start_len = len(self.fill_ids)
        else:
            # logprob_start_len should be at least the length of the prefix indices
            logprob_start_len = max(self.logprob_start_len, len(self.prefix_indices))
        self.extend_logprob_start_len = min(
            logprob_start_len - len(self.prefix_indices),
            self.extend_input_len,
        )

    def set_finish_with_abort(self, error_msg: str):
        if get_tensor_model_parallel_rank() == 0:
            logger.error(f"{error_msg}, {self.rid=}")
        self.multimodal_inputs = None
        self.grammar = None
        self.origin_input_ids = [0]  # set it to one token to skip the long prefill
        self.return_logprob = False
        self.logprob_start_len = -1
        self.to_finish = FINISH_ABORT(
            error_msg, HTTPStatus.BAD_REQUEST, "BadRequestError"
        )

    def update_reasoning_tokens(self, token_id, think_end_id):
        if self._is_reasoning_over:
            return

        if not isinstance(token_id, list):
            token_id = [token_id]

        try:
            end_pos = token_id.index(think_end_id)
            self.reasoning_tokens += end_pos + 1
            self._is_reasoning_over = True
        except ValueError:
            self.reasoning_tokens += len(token_id)

    def __repr__(self):
        return (
            f"Req(rid={self.rid}, "
            f"input_ids={self.origin_input_ids}, output_ids={self.output_ids}, "
            f"{self.grammar=}, "
            f"{self.sampling_params=})"
        )


@dataclasses.dataclass
class ScheduleBatch(ScheduleBatchDisaggregationDecodeMixin):
    """Store all information of a batch on the scheduler."""

    # Request, memory pool, and cache
    reqs: List[Req]
    req_to_token_pool: ReqToTokenPool = None
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator = None
    tree_cache: BasePrefixCache = None
    is_hybrid_swa: bool = False

    # Batch configs
    model_config: ModelConfig = None
    forward_mode: ForwardMode = None
    enable_overlap: bool = False
    # Tell whether the current running batch is full so that we can skip
    # the check of whether to prefill new requests.
    # This is an optimization to reduce the overhead of the prefill check.
    batch_is_full: bool = False

    # For chunked prefill in PP
    chunked_req: Optional[Req] = None

    # Sampling info
    sampling_info: SamplingBatchInfo = None

    # Batched arguments to model runner
    input_ids: torch.Tensor = None  # shape: [b], int64
    input_embeds: torch.Tensor = None  # shape: [b, hidden_size], float32
    # Token replacement embeddings and absolute positions (optional).
    replace_embeds: Optional[torch.Tensor] = None
    replace_positions: Optional[torch.Tensor] = None
    ne_token_table: torch.Tensor = None
    token_type_ids: torch.Tensor = None  # shape: [b], int64
    req_pool_indices: torch.Tensor = None  # shape: [b], int64
    seq_lens: torch.Tensor = None  # shape: [b], int64
    seq_lens_cpu: torch.Tensor = None  # shape: [b], int64
    # The output locations of the KV cache
    out_cache_loc: torch.Tensor = None  # shape: [b], int64
    output_ids: torch.Tensor = None  # shape: [b], int64

    # For hybrid GDN prefix cache
    mamba_track_indices: torch.Tensor = None  # shape: [b], int64
    mamba_track_mask: torch.Tensor = None  # shape: [b], bool
    mamba_track_seqlens: torch.Tensor = None  # shape: [b], int64

    # For multimodal inputs
    multimodal_inputs: Optional[List] = None

    # The sum of all sequence lengths
    seq_lens_sum: int = None
    # The original sequence lengths, Qwen-1M related
    orig_seq_lens: torch.Tensor = None  # shape: [b], int32

    # For DP attention
    inner_idle_batch: Optional[ScheduleBatch] = None
    global_num_tokens: Optional[List[int]] = None
    global_num_tokens_for_logprob: Optional[List[int]] = None
    is_extend_in_batch: bool = False
    all_extend_in_batch: bool = False
    can_run_dp_cuda_graph: bool = False
    tbo_split_seq_index: Optional[int] = None
    global_forward_mode: Optional[ForwardMode] = None

    # For processing logprobs
    return_logprob: bool = False
    top_logprobs_nums: Optional[List[int]] = None
    token_ids_logprobs: Optional[List[List[int]]] = None

    # For logits and logprob post processing
    temp_scaled_logprobs: bool = False
    top_p_normalized_logprobs: bool = False

    # For extend and mixed chunekd prefill
    prefix_lens: List[int] = None
    extend_lens: List[int] = None
    extend_num_tokens: Optional[int] = None
    decoding_reqs: List[Req] = None
    extend_logprob_start_lens: List[int] = None
    # It comes empty list if logprob is not required.
    extend_input_logprob_token_ids: Optional[torch.Tensor] = None

    # For encoder-decoder architectures
    encoder_cached: Optional[List[bool]] = None
    encoder_lens: Optional[torch.Tensor] = None
    encoder_lens_cpu: Optional[List[int]] = None
    encoder_out_cache_loc: Optional[torch.Tensor] = None

    # For matryoshka embeddings
    dimensions: Optional[list[int]] = None

    # Whether to return pooled hidden states (pre-head transformer output)
    return_pooled_hidden_states: bool = False

    # For split prefill
    split_index: int = 0
    split_prefill_finished: bool = False
    split_forward_count: int = 1
    split_forward_batch: ForwardBatch = None
    seq_lens_cpu_cache: torch.Tensor = None

    # Forward-pass metrics
    fpm_start_time: float = 0.0

    # Stream
    has_stream: bool = False

    # Has grammar
    has_grammar: bool = False

    # Device
    device: str = "cuda"

    # Speculative decoding
    spec_algorithm: SpeculativeAlgorithm = None
    # spec_info: Optional[SpecInput] = None
    spec_info: Optional[SpecInput] = None

    # Whether to return hidden states
    return_hidden_states: bool = False

    # Whether to return captured experts
    return_routed_experts: bool = False

    return_indexer_topk: bool = False

    # Whether this batch is prefill-only (no token generation needed)
    is_prefill_only: bool = False

    # Multi-item scoring delimiter indices (set during prepare_for_extend)
    multi_item_delimiter_indices: Optional[List[torch.Tensor]] = None

    # hicache pointer for synchronizing data loading from CPU to GPU
    hicache_consumer_index: int = -1

    # Diffusion LLM
    dllm_config: Optional[DllmConfig] = None

    # Metrics
    dp_cooperation_info: Optional[DPCooperationInfo] = None
    prefill_stats: Optional[PrefillStats] = None
    forward_iter: Optional[int] = None

    # HiSparse
    hisparse_coordinator: Optional[HiSparseCoordinator] = None

    @classmethod
    def init_new(
        cls,
        reqs: List[Req],
        req_to_token_pool: ReqToTokenPool,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
        tree_cache: BasePrefixCache,
        model_config: ModelConfig,
        enable_overlap: bool,
        spec_algorithm: SpeculativeAlgorithm,
        chunked_req: Optional[Req] = None,
        dllm_config: Optional[DllmConfig] = None,
    ):
        return_logprob = any(req.return_logprob for req in reqs)

        is_hybrid_swa = False
        if isinstance(token_to_kv_pool_allocator, SWATokenToKVPoolAllocator):
            is_hybrid_swa = True

        batch = cls(
            reqs=reqs,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            tree_cache=tree_cache,
            is_hybrid_swa=is_hybrid_swa,
            model_config=model_config,
            enable_overlap=enable_overlap,
            return_logprob=return_logprob,
            has_stream=any(req.stream for req in reqs),
            has_grammar=any(req.grammar for req in reqs),
            device=req_to_token_pool.device,
            spec_algorithm=spec_algorithm,
            return_hidden_states=any(req.return_hidden_states for req in reqs),
            return_routed_experts=any(req.return_routed_experts for req in reqs),
            return_indexer_topk=any(req.return_indexer_topk for req in reqs),
            is_prefill_only=all(req.is_prefill_only for req in reqs),
            chunked_req=chunked_req,
            dllm_config=dllm_config,
        )
        return batch

    def batch_size(self):
        return len(self.reqs)

    def is_empty(self):
        return len(self.reqs) == 0

    def is_dllm(self):
        return self.dllm_config is not None

    def prepare_encoder_info_extend(self, input_ids: List[int], seq_lens: List[int]):
        _pin = is_pin_memory_available(self.device)
        self.encoder_lens_cpu = []
        self.encoder_cached = []

        for req in self.reqs:
            im = req.multimodal_inputs
            if im is None or im.num_image_tokens is None:
                # No image input
                self.encoder_lens_cpu.append(0)
                self.encoder_cached.append(True)
            else:
                self.encoder_lens_cpu.append(im.num_image_tokens)
                self.encoder_cached.append(
                    self.forward_mode.is_decode()
                    or len(req.prefix_indices) >= im.num_image_tokens
                )

        self.encoder_lens = torch.tensor(
            self.encoder_lens_cpu, dtype=torch.int64, pin_memory=_pin
        ).to(self.device, non_blocking=True)

        # Strip encoder infos
        pt = 0
        decoder_out_cache_loc = []
        encoder_out_cache_loc = []
        for i, req in enumerate(self.reqs):
            encoder_len = self.encoder_lens_cpu[i]
            seq_lens[i] -= encoder_len

            if len(req.prefix_indices) < encoder_len:
                # NOTE: the encoder part should be considered as a whole
                assert len(req.prefix_indices) == 0
                input_ids[i] = input_ids[i][encoder_len:]
                encoder_out_cache_loc.append(self.out_cache_loc[pt : pt + encoder_len])
                decoder_out_cache_loc.append(
                    self.out_cache_loc[pt + encoder_len : pt + req.extend_input_len]
                )
                self.extend_lens[i] -= encoder_len
                self.extend_num_tokens -= encoder_len
            else:
                decoder_out_cache_loc.append(
                    self.out_cache_loc[pt : pt + req.extend_input_len]
                )
                self.prefix_lens[i] -= encoder_len

            pt += req.extend_input_len

        # Reassign
        self.input_ids = torch.tensor(
            sum(input_ids, []), dtype=torch.int64, pin_memory=_pin
        ).to(self.device, non_blocking=True)
        self.seq_lens = torch.tensor(seq_lens, dtype=torch.int64, pin_memory=_pin).to(
            self.device, non_blocking=True
        )
        self.seq_lens_cpu = torch.tensor(seq_lens, dtype=torch.int64)

        if not decoder_out_cache_loc:
            self.out_cache_loc = torch.zeros(0, dtype=torch.int64).to(
                self.device, non_blocking=True
            )
        else:
            self.out_cache_loc = torch.cat(decoder_out_cache_loc)

        if not encoder_out_cache_loc:
            self.encoder_out_cache_loc = torch.zeros(0, dtype=torch.int64).to(
                self.device, non_blocking=True
            )
        else:
            self.encoder_out_cache_loc = torch.cat(encoder_out_cache_loc)

        assert (
            len(self.out_cache_loc) == self.extend_num_tokens
        ), f"Expected {len(self.out_cache_loc)}, got {self.extend_num_tokens}"

        if self.extend_input_logprob_token_ids is not None:
            new_token_ids_parts = []
            offset = 0
            for i, req in enumerate(self.reqs):
                encoder_len = self.encoder_lens_cpu[i]
                old_start_len = self.extend_logprob_start_lens[i]
                old_contribution = req.extend_input_len - old_start_len

                if len(req.prefix_indices) < encoder_len:
                    tokens_to_strip = max(0, encoder_len - old_start_len)
                    new_token_ids_parts.append(
                        self.extend_input_logprob_token_ids[
                            offset + tokens_to_strip : offset + old_contribution
                        ]
                    )
                    self.extend_logprob_start_lens[i] = max(
                        0, old_start_len - encoder_len
                    )
                else:
                    new_token_ids_parts.append(
                        self.extend_input_logprob_token_ids[
                            offset : offset + old_contribution
                        ]
                    )

                offset += old_contribution

            if new_token_ids_parts:
                self.extend_input_logprob_token_ids = torch.cat(new_token_ids_parts)
            else:
                self.extend_input_logprob_token_ids = None

        for i, req in enumerate(self.reqs):
            encoder_len = self.encoder_lens_cpu[i]
            if encoder_len == 0:
                continue
            if len(req.prefix_indices) < encoder_len:
                req.extend_input_len -= encoder_len
                req.extend_logprob_start_len = max(
                    0, req.extend_logprob_start_len - encoder_len
                )
            req.logprob_start_len = max(req.logprob_start_len, encoder_len)        
    def prepare_for_extend(self):
        with timed("batch.prepare_extend"):
            return self._prepare_for_extend()

    def _prepare_for_extend(self):
        self.forward_mode = ForwardMode.EXTEND

        if self.is_dllm():
            # For DLLM, we use a separate forward mode
            self.forward_mode = ForwardMode.DLLM_EXTEND

        # Init tensors
        reqs = self.reqs

        # 1(b)/Phase 2: a chunk-cap decided AFTER init_next_round_input
        # (schedule_policy.py) may have truncated req.fill_ids short of some
        # previously-found gap spans. A truncation cuts fill_ids at one
        # point, so this drops every span at or after that cut (keeping
        # every span before it) in one pass - no need to find "the" cut
        # index. Using a truncated-away span would silently corrupt
        # req_to_token, so discard + free here instead - the tokens it would
        # have covered just get recomputed normally (no leak, no correctness
        # risk, only a missed skip for this one round; find_gap_spans may
        # re-find it later).
        for r in reqs:
            gaps = getattr(r, "splice_gap_spans", None) or []
            if not gaps:
                continue
            keep = []
            for g_off, g_len, g_own in gaps:
                if g_off + g_len > len(r.fill_ids):
                    if os.environ.get("SGLANG_SPLICE_GAP_INPLACE") == "1":
                        # a borrowed gap (dag_splice SGLANG_SPLICE_GAP_INPLACE)
                        # holds the donor node's slots: drop, never free
                        tree = self.tree_cache.tree
                        g_own = g_own[~tree.owned_slot_mask(g_own).to(g_own.device)]
                    self.tree_cache.token_to_kv_pool_allocator.free(g_own)
                    """print(f"[SPLICE-GAP-DISCARD] rid={r.rid[:8]} off={g_off} "
                          f"len={g_len} truncated_end={len(r.fill_ids)}", flush=True)"""
                else:
                    keep.append((g_off, g_len, g_own))
            r.splice_gap_spans = keep

        if os.environ.get("SGLANG_DEBUG_GAP_ROUNDS") == "1":
            for r in reqs:
                if re.fullmatch(r"[a-g]-\d+", str(r.rid)):
                    print(f"[GAP-ROUND] rid={r.rid} origin={len(r.origin_input_ids)} "
                          f"fill={len(r.fill_ids)} prefix={len(r.prefix_indices)} "
                          f"gaps={[(int(g[0]), int(g[1])) for g in (getattr(r, 'splice_gap_spans', None) or [])]}",
                          flush=True)

        input_ids = []
        for r in reqs:
            gaps = getattr(r, "splice_gap_spans", None) or []
            if not gaps:
                input_ids.append(r.fill_ids[len(r.prefix_indices):])
            else:
                ids = []
                pos = len(r.prefix_indices)
                for g_off, g_len, _g_own in gaps:
                    ids.extend(r.fill_ids[pos:g_off])
                    pos = g_off + g_len
                ids.extend(r.fill_ids[pos:])
                input_ids.append(ids)
        extend_num_tokens = sum(len(ids) for ids in input_ids)
        seq_lens = [len(r.fill_ids) for r in reqs]
        orig_seq_lens = [max(len(r.fill_ids), len(r.origin_input_ids)) for r in reqs]
        prefix_lens = [len(r.prefix_indices) for r in reqs]
        # extend_lens is the actually-computed row count per request (what
        # gets allocated/fed through the model this round), NOT necessarily
        # seq_len - prefix_len: gap spans shrink it below that, same
        # invariant already asserted at prepare_for_decode's
        # `len(self.out_cache_loc) == self.extend_num_tokens`. req.extend_input_len
        # itself is deliberately left untouched (still == seq_len - prefix_len)
        # since scheduling/chunk-cap code elsewhere depends on that equality.
        extend_lens = [len(ids) for ids in input_ids]
        # aligned with reqs/prefix_lens/extend_lens - consumed by
        # alloc_for_extend/write_cache_indices (mem_cache/common.py) to size
        # allocation and scatter-write around each request's gaps, if any.
        # One list per request (possibly empty), not Optional-single-tuple.
        self.splice_gap_spans = [getattr(r, "splice_gap_spans", None) or [] for r in reqs]

        # For matryoshka embeddings
        if self.model_config.is_matryoshka and any(
            r.dimensions is not None for r in reqs
        ):
            self.dimensions = [
                r.dimensions if r.dimensions else self.model_config.hidden_size
                for r in reqs
            ]

        # OR across the batch so ForwardBatch matches a single fused forward; requests
        # that did not ask for PHS still skip attaching it in the output processor.
        self.return_pooled_hidden_states = any(
            r.return_pooled_hidden_states for r in reqs
        )

        token_type_ids = [
            r.token_type_ids for r in reqs if r.token_type_ids is not None
        ]

        _pin = is_pin_memory_available(self.device)
        input_ids_tensor = torch.tensor(
            list(chain.from_iterable(input_ids)), dtype=torch.int64, pin_memory=_pin
        ).to(self.device, non_blocking=True)
        seq_lens_tensor = torch.tensor(seq_lens, dtype=torch.int64, pin_memory=_pin).to(
            self.device, non_blocking=True
        )
        seq_lens_cpu = torch.tensor(seq_lens, dtype=torch.int64)
        orig_seq_lens_tensor = torch.tensor(
            orig_seq_lens, dtype=torch.int32, pin_memory=_pin
        ).to(self.device, non_blocking=True)

        token_type_ids_tensor = None
        if len(token_type_ids) > 0:
            token_type_ids_tensor = torch.tensor(
                sum(token_type_ids, []), dtype=torch.int64, pin_memory=_pin
            ).to(self.device, non_blocking=True)

        # Set batch fields needed by alloc_for_extend
        self.prefix_lens = prefix_lens
        self.extend_lens = extend_lens
        self.seq_lens = seq_lens_tensor
        self.seq_lens_cpu = seq_lens_cpu
        self.extend_num_tokens = extend_num_tokens

        # Allocate memory
        out_cache_loc, req_pool_indices_tensor, req_pool_indices = alloc_for_extend(
            self
        )

        # Set fields
        input_embeds = []
        all_replace_embeds: List[torch.Tensor] = []
        all_replace_positions: List[int] = []
        has_replace_embeds = False
        input_id_pointer = 0
        input_id_lens = [len(input_id) for input_id in input_ids]
        extend_input_logprob_token_ids = []
        multimodal_inputs = []
        mamba_track_mask_cpu = []
        mamba_track_indices_cpu = []
        mamba_track_seqlens_cpu = []

        # ── INFIX: init ONCE before the loop so every request's runs accumulate ──
        self.infix_rotate = []
        infix_local_rows = []     # extend-tensor row of each folded infix token
        infix_donor_slots = []    # donor (cached) KV slot for that same token
        # SGLANG_SPLICE_REPAIR_LAYERS: extend rows of fully recomputed chunks
        # and their donor slots (dag_splice._record_layer_repair)
        layer_repair_rows, layer_repair_donors = [], []
        _lr_base = 0
        _row_base = 0             # running start of each request's extend slice
        _owned_cursor = 0
        
        _hkvd_build_log = os.environ.get("SGLANG_HKVD_LOG", "0") == "1"
        
        # ────────────────────────────────────────────────────────────────────────

        for i, (req, seq_len, pre_len) in enumerate(zip(reqs, seq_lens, prefix_lens)):
            req.req_pool_idx = req_pool_indices[i]
            # one-shot span shape/survival check
            _spans = getattr(req, "infix_spans", None)
            owned = getattr(req, "infix_owned", None)
            if _hkvd_build_log:
                print(f"[STEP1-SPANS] req#{i} "
                      f"has_attr={hasattr(req, 'infix_spans')} "
                      f"type={type(_spans).__name__} "
                      f"n={0 if not _spans else len(_spans)}")
            tokens_skipped = getattr(req, "cpsr_frozen_len", 0)
            assert seq_len - pre_len - tokens_skipped == req.extend_input_len

            # Save the delta so the model runner can shift the tensor dimensions symmetrically
            req.position_delta = tokens_skipped
            
            # schedule_batch.py  — fix the donor slice (device_indices is already the matched block, length-sized)
            for (offset, insert_offset, length, cached_idx, node_id) in getattr(
                req, "infix_spans", []
            ):
                if _hkvd_build_log:
                    print(f"[DONOR-DBG] off={offset} ins={insert_offset} len={length} "
                          f"cidx_numel={cached_idx.numel()} pre_len={pre_len} seq_len={seq_len}")
                blk = cached_idx[int(insert_offset) : int(insert_offset) + int(length)]          
                cidx = cached_idx.to(self.device, non_blocking=True)
                # device_indices from match_prefix is ALREADY the length-sized block.
                # Only slice by insert_offset if the tensor is bigger than length.
                if cidx.numel() == int(length):
                    blk = cidx
                elif cidx.numel() >= int(insert_offset) + int(length):
                    blk = cidx[int(insert_offset): int(insert_offset) + int(length)]
                else:
                    continue
                if blk.numel() != int(length):
                    continue
                if offset < pre_len:
                    continue
                end = offset + int(length)
                if end > seq_len:
                    continue
                self.req_to_token_pool.req_to_token[
                    req.req_pool_idx, offset:end
                ] = blk
                self.infix_rotate.append((blk, offset, insert_offset, i))
                for j in range(int(length)):
                    infix_local_rows.append(_row_base + (offset - pre_len + j))
                infix_donor_slots.append(blk)
            # ── DAG segments: in-prefix merged spans needing position
            #    correction. Unlike fold spans, their slots are ALREADY in
            #    req_to_token (they arrived via prefix_indices), so we emit
            #    ONLY the rotation tuple — no page-table write, no extend-row
            #    bookkeeping (they are cached tokens, not extend tokens).
            for (q_off, ins_off, length, slots, _nid) in getattr(
                req, "dag_rotate_spans", []
            ):
                if slots is None or int(q_off) >= pre_len:
                    continue  # only in-prefix dag spans; beyond-prefix is fold's job
                blk = slots.to(self.device, non_blocking=True)
                if blk.numel() != int(length):
                    continue
                self.infix_rotate.append((blk, int(q_off), int(ins_off), i))
                if _hkvd_build_log:
                    print(f"[DAG-ROT] req#{i} q_off={q_off} ins_off={ins_off} "
                          f"len={length} node={_nid}")
            # SGLANG_SPLICE_REPAIR_LAYERS: the part of each recorded chunk this
            # round prefills -> its extend rows and the matching donor slots.
            # A request's rows skip its gap spans (borrowed KV, not prefilled),
            # so rows are counted with the gap-aware extend_lens, not _row_base.
            if getattr(req, "layer_repair", None):
                gaps = self.splice_gap_spans[i]
                start = pre_len + (0 if gaps else tokens_skipped)
                for (lr_off, lr_slots) in req.layer_repair:
                    lo = max(int(lr_off), start)
                    hi = min(int(lr_off) + lr_slots.numel(), seq_len)
                    if lo >= hi:
                        continue
                    pos = torch.arange(lo, hi)
                    keep = torch.ones(hi - lo, dtype=torch.bool)
                    before = torch.zeros(hi - lo, dtype=torch.int64)
                    for g_off, g_len, _g_own in gaps:
                        g_off, g_len = int(g_off), int(g_len)
                        keep &= ~((pos >= g_off) & (pos < g_off + g_len))
                        before += (pos >= g_off + g_len).long() * g_len
                    rows = _lr_base + (pos - start) - before
                    keep &= (rows >= _lr_base) & (rows < _lr_base + extend_lens[i])
                    if keep.any():
                        layer_repair_rows.append(rows[keep])
                        layer_repair_donors.append(lr_slots[(pos - int(lr_off))[keep]])
            _lr_base += extend_lens[i]
            # advance the running base by this request's PHYSICAL extend length
            _row_base += (seq_len - pre_len - tokens_skipped)
            # ──────────────────────────────────────────────────────────────────────


            req.extend_batch_idx += 1

            # update req-level memory management fields
            req.kv_committed_len = seq_len
            req.kv_allocated_len = seq_len

            # If input_embeds are available, store them
            if req.input_embeds is not None:
                input_embeds.extend(
                    req.input_embeds[pre_len : pre_len + req.extend_input_len]
                )

            if req.positional_embed_overrides is not None:
                embeds_to_add = []
                for embed_idx, pos in enumerate(
                    req.positional_embed_overrides.positions
                ):
                    extend_pos = pos - pre_len
                    if extend_pos < 0 or extend_pos >= req.extend_input_len:
                        continue  # Outside current extend chunk, skip
                    embeds_to_add.append((embed_idx, input_id_pointer + extend_pos))
                if embeds_to_add:
                    has_replace_embeds = True
                    indices, positions = zip(*embeds_to_add)
                    all_replace_embeds.append(
                        req.positional_embed_overrides.embeds[list(indices)]
                    )
                    all_replace_positions.extend(positions)
            input_id_pointer += input_id_lens[i]

            multimodal_inputs.append(req.multimodal_inputs)

            if not req.retracted_stain:
                # pre_len can be stale (< already_computed) for requests whose
                # match touched a DAG hop: cache_unfinished_req intentionally
                # skips refreshing prefix_indices in that case (canonical tree
                # slots aren't safely adoptable for dag/fold-touched matches),
                # so pre_len stays frozen at the initial small match length
                # across later chunked-prefill rounds while already_computed
                # keeps advancing. Clamp so that mismatch can't report a
                # request becoming "less cached" over time.
                new_cached = max(0, pre_len - req.already_computed)
                req.cached_tokens += new_cached

                if not req._cache_breakdown_computed:
                    host_total = req.host_hit_length
                    storage_portion = min(host_total, req.storage_hit_length)
                    host_portion = host_total - storage_portion
                    device_portion = max(0, len(req.prefix_indices) - host_total)

                    req.cached_tokens_device = device_portion
                    req.cached_tokens_host = host_portion
                    req.cached_tokens_storage = storage_portion
                    req._cache_breakdown_computed = True

                req.already_computed = seq_len
            req.is_retracted = False

            if get_global_server_args().enable_mamba_extra_buffer():
                self._mamba_radix_cache_v2_req_prepare_for_extend(
                    req,
                    mamba_track_mask_cpu,
                    mamba_track_indices_cpu,
                    mamba_track_seqlens_cpu,
                )

            if self.return_logprob:
                global_start_idx, global_end_idx = (
                    len(req.prefix_indices),
                    len(req.fill_ids),
                )
                if req.logprob_start_len == -1:
                    logprob_start_len = len(req.origin_input_ids)
                else:
                    logprob_start_len = req.logprob_start_len
                if global_start_idx < logprob_start_len:
                    global_start_idx = logprob_start_len

                logprob_token_ids = req.origin_input_ids[
                    global_start_idx + 1 : global_end_idx + 1
                ]
                extend_input_logprob_token_ids.extend(logprob_token_ids)

                extend_input_logprob_token_ids.extend(
                    [0]
                    * (
                        req.extend_input_len
                        - req.extend_logprob_start_len
                        - len(logprob_token_ids)
                    )
                )

        if self.return_logprob:
            extend_input_logprob_token_ids = torch.tensor(
                extend_input_logprob_token_ids
            )
            extend_input_logprob_token_ids.clamp_(0, self.model_config.vocab_size - 1)
        else:
            extend_input_logprob_token_ids = None

        if has_replace_embeds:
            replace_embeds_tensor = torch.cat(all_replace_embeds, dim=0).to(
                self.device, non_blocking=True
            )
            replace_positions_tensor = torch.tensor(
                all_replace_positions, dtype=torch.long, device=self.device
            )
        else:
            replace_embeds_tensor = None
            replace_positions_tensor = None

        self.input_ids = input_ids_tensor
        self.req_pool_indices = req_pool_indices_tensor
        self.orig_seq_lens = orig_seq_lens_tensor
        self.out_cache_loc = out_cache_loc
        self.input_embeds = (
            torch.tensor(input_embeds, pin_memory=_pin).to(
                self.device, non_blocking=True
            )
            if input_embeds
            else None
        )
        self.replace_embeds = replace_embeds_tensor
        self.replace_positions = replace_positions_tensor

        # ── Step 1: materialize the recompute mask + donor-slot tensors ──
        # All-False mask = behavior identical to today (Step 2 flips the
        # high-deviation rows to True). infix_local_rows maps each folded token
        # to its row in the extend tensor; infix_donor_slots is the cached KV
        # slot the per-layer snap-back will read from.
        if infix_local_rows:
            self.infix_local_rows = torch.tensor(
                infix_local_rows, dtype=torch.int64, device=self.device
            )
            self.infix_donor_slots = torch.cat(infix_donor_slots).to(
                self.device, dtype=torch.int64
            )
            self.infix_recompute_mask = torch.zeros(
                self.extend_num_tokens, dtype=torch.bool, device=self.device
            )
        else:
            self.infix_local_rows = None
            self.infix_donor_slots = None
            self.infix_recompute_mask = None
        self.layer_repair = None
        if layer_repair_rows:
            lr_rows = torch.cat(layer_repair_rows)
            lr_donors = torch.cat([d.to(self.device) for d in layer_repair_donors])
            ok = lr_rows < self.extend_num_tokens  # never index past this batch
            if not bool(ok.all()):
                print(f"[LAYER-REPAIR] dropped {int((~ok).sum())} rows past "
                      f"extend_num_tokens={self.extend_num_tokens}", flush=True)
            if bool(ok.any()):
                self.layer_repair = (lr_rows[ok].to(self.device, dtype=torch.int64),
                                     lr_donors[ok.to(lr_donors.device)].to(dtype=torch.int64))

        for mm_input in multimodal_inputs:
            if mm_input is None:
                continue
            if isinstance(mm_input.vision_position_ids, torch.Tensor):
                mm_input.vision_position_ids = mm_input.vision_position_ids.to(
                    self.device, non_blocking=True
                )
            if isinstance(mm_input.visible_frame_counts, torch.Tensor):
                mm_input.visible_frame_counts = mm_input.visible_frame_counts.to(
                    self.device, non_blocking=True
                )
        self.multimodal_inputs = multimodal_inputs
        self.token_type_ids = token_type_ids_tensor
        self.seq_lens_sum = sum(seq_lens)

        if get_global_server_args().enable_mis and any(
            r.multi_item_delimiter_indices is not None for r in reqs
        ):
            assert all(
                r.multi_item_delimiter_indices is not None for r in reqs
            ), "MIS batch must have delimiter indices on every request"
            self.multi_item_delimiter_indices = [
                torch.tensor(r.multi_item_delimiter_indices, dtype=torch.int64)
                for r in reqs
            ]
        else:
            self.multi_item_delimiter_indices = None

        if self.return_logprob:
            self.top_logprobs_nums = [r.top_logprobs_num for r in reqs]
            self.token_ids_logprobs = [r.token_ids_logprob for r in reqs]

        self.extend_logprob_start_lens = [r.extend_logprob_start_len for r in reqs]
        self.extend_input_logprob_token_ids = extend_input_logprob_token_ids

        if get_global_server_args().enable_mamba_extra_buffer():
            self.mamba_track_indices = torch.tensor(
                mamba_track_indices_cpu,
                dtype=torch.int64,
                device=self.device,
            )
            self.mamba_track_mask = torch.tensor(
                mamba_track_mask_cpu,
                dtype=torch.bool,
                device=self.device,
            )
            self.mamba_track_seqlens = torch.tensor(
                mamba_track_seqlens_cpu,
                dtype=torch.int64,
                device=self.device,
            )

        if self.model_config.is_encoder_decoder:
            self.prepare_encoder_info_extend(input_ids, seq_lens)

        # Build sampling info
        self.sampling_info = SamplingBatchInfo.from_schedule_batch(
            self,
            self.model_config.vocab_size,
        )
    
    def _mamba_radix_cache_v2_req_prepare_for_extend(
        self,
        req: Req,
        mamba_track_mask_cpu: List[bool],
        mamba_track_indices_cpu: List[int],
        mamba_track_seqlens_cpu: List[int],
    ):
        def _force_track_h(i: int) -> int:
            assert i % FLA_CHUNK_SIZE == 0
            # There are 3 cases for mamba_track_seqlen passed to mamba_track_seqlens_cpu:
            # 1) aligned with FLA_CHUNK_SIZE-> retrieve from last_recurrent_state
            #    a) is the last position -> retrieve from last_recurrent_state
            #    b) is NOT the last position -> retrieve from h
            # 2) unaligned with FLA_CHUNK_SIZE -> retrieve from h
            # Currently, the math calculation only supports case 1a and 2. So for 1b, we need to add 1
            # to force the math calculation to retrieve the correct mamba state from h.
            return i + 1

        mamba_cache_chunk_size = get_global_server_args().mamba_cache_chunk_size
        mask = req.extend_input_len >= mamba_cache_chunk_size
        mamba_track_mask_cpu.append(mask)
        mamba_track_indices_cpu.append(
            req.mamba_ping_pong_track_buffer[req.mamba_next_track_idx].item()
        )
        mamba_track_seqlen = -1
        if mask:
            # mamba_track_seqlen is used to calculate the indices to track in
            # hybrid_linear_attn_backend's _init_track_ssm_indices. Due to the
            # fact that the ssm state between aligned and non-aligned are retrieved differently,
            # if 1) last pos and 2) is aligned, then retrieved from the last_recurrent_state,
            # otherwise retrieved from h (i.e. unaligned).
            # We need to pass the non-aligned seqlen to the calculation. Even though
            # we pass in mamba_track_seqlen, the actual tracked seqlen is mamba_last_track_seqlen.
            mamba_track_seqlen = len(req.prefix_indices) + req.extend_input_len

            # mamba_track_seqlen_aligned/mamba_last_track_seqlen is actual tracked seqlen. Used to pass to
            # mamba radix cache to track which seqlen this mamba state should store at.
            mamba_track_seqlen_aligned = (
                len(req.prefix_indices)
                + (req.extend_input_len // mamba_cache_chunk_size)
                * mamba_cache_chunk_size
            )

            # mamba_track_fla_chunk_aligned is the aligned seqlen based on FLA_CHUNK_SIZE
            # If mamba_track_fla_chunk_aligned != mamba_track_seqlen_aligned, which can be true when
            # page_size > FLA_CHUNK_SIZE, we need to force the math calculation to retrieve the correct mamba state from h
            # by _force_track_h()
            mamba_track_fla_chunk_aligned = (
                len(req.prefix_indices)
                + (req.extend_input_len // FLA_CHUNK_SIZE) * FLA_CHUNK_SIZE
            )
            if mamba_track_fla_chunk_aligned != mamba_track_seqlen_aligned:
                # We want to track mamba_track_seqlen_aligned, and it's not the last position,
                # so we need to add 1 to the seqlen to retrieve the correct mamba state from h.
                mamba_track_seqlen = _force_track_h(mamba_track_seqlen_aligned)

            req.mamba_next_track_idx = (
                self.req_to_token_pool.get_mamba_ping_pong_other_idx(
                    req.mamba_next_track_idx
                )
            )
            if req.mamba_branching_seqlen is not None:
                # track branching point in this forward if the branching point
                # is within the current extend batch.
                branching_seqlen_aligned_mask = (
                    req.mamba_branching_seqlen - len(req.prefix_indices)
                ) % mamba_cache_chunk_size == 0
                if (
                    req.mamba_branching_seqlen > len(req.prefix_indices)
                    and req.mamba_branching_seqlen < mamba_track_seqlen
                    and branching_seqlen_aligned_mask
                ):
                    # We want to track mamba_track_seqlen_aligned, and it's not the last position,
                    # so we need to add 1 to the seqlen to retrieve the correct mamba state from h.
                    # See _force_track_h() for more details.
                    mamba_track_seqlen = _force_track_h(req.mamba_branching_seqlen)
                    mamba_track_seqlen_aligned = req.mamba_branching_seqlen
            req.mamba_last_track_seqlen = mamba_track_seqlen_aligned
        mamba_track_seqlens_cpu.append(mamba_track_seqlen)

    def prepare_for_split_prefill(self):
        self.prepare_for_extend()
        # For split prefill, we need to set the forward mode to SPLIT_PREFILL
        self.forward_mode = ForwardMode.SPLIT_PREFILL

    def mix_with_running(self, running_batch: "ScheduleBatch"):
        self.forward_mode = ForwardMode.MIXED
        running_bs = running_batch.batch_size()

        for req in running_batch.reqs:
            req.fill_ids = req.origin_input_ids + req.output_ids
            req.set_extend_input_len(1)

        input_ids = torch.cat([self.input_ids, running_batch.input_ids])
        out_cache_loc = torch.cat([self.out_cache_loc, running_batch.out_cache_loc])

        self.merge_batch(running_batch)
        self.input_ids = input_ids
        self.out_cache_loc = out_cache_loc

        # For overlap scheduler, the output_ids has one step delay
        delta = 0 if self.enable_overlap else -1

        # NOTE: prefix_indices is what has been cached, but we don't cache each decode step
        self.prefix_lens.extend(
            [
                len(r.origin_input_ids) + len(r.output_ids) + delta
                for r in running_batch.reqs
            ]
        )
        self.extend_lens.extend([1] * running_bs)
        self.extend_num_tokens += running_bs
        # TODO (lianmin): Revisit this. It should be seq_len - 1
        self.extend_logprob_start_lens.extend([0] * running_bs)
        self.is_prefill_only = False

    def new_tokens_required_next_decode(
        self, selected_indices: Optional[List[int]] = None
    ):
        page_size = self.token_to_kv_pool_allocator.page_size
        requests = (
            self.reqs
            if selected_indices is None
            else [self.reqs[i] for i in selected_indices]
        )

        if self.spec_algorithm.is_none():
            new_pages = sum(1 for r in requests if r.kv_committed_len % page_size == 0)
            return new_pages * page_size

        if self.is_spec_v2:
            return self._new_tokens_required_next_decode_spec_v2(requests, page_size)

        server_args = get_global_server_args()
        len_per_topk = server_args.speculative_num_steps or 1
        spec_topk = server_args.speculative_eagle_topk or 1
        spec_tokens = server_args.speculative_num_draft_tokens

        if page_size > 1 and spec_topk > 1:
            # last partial page and ceil alignment
            len_per_topk = ceil_align(len_per_topk + page_size, page_size)
            spec_tokens = ceil_align(spec_tokens, page_size)
        elif page_size > 1:
            # only page alignment
            len_per_topk = ceil_align(len_per_topk, page_size)
            spec_tokens = ceil_align(spec_tokens, page_size)

        num_tokens = max(len_per_topk * spec_topk, spec_tokens) * len(requests)
        return num_tokens

    def _new_tokens_required_next_decode_spec_v2(self, requests, page_size):
        """Tight estimate matching eagle_info_v2.prepare_for_decode allocation."""
        from sglang.srt.managers.utils import get_alloc_len_per_decode

        alloc_len = get_alloc_len_per_decode()
        total = 0
        for r in requests:
            x = max(0, r.kv_committed_len + 2 * alloc_len - r.kv_allocated_len)
            cur = r.kv_allocated_len
            nxt = cur + x
            total += ceil_align(nxt, page_size) - ceil_align(cur, page_size)
        return total

    def check_decode_mem(self, selected_indices: Optional[List[int]] = None):
        num_tokens = self.new_tokens_required_next_decode(selected_indices)
        evict_from_tree_cache(self.tree_cache, num_tokens)
        return self.token_to_kv_pool_allocator.available_size() >= num_tokens

    def retract_all(self, server_args: ServerArgs):
        retracted_reqs = self.reqs
        for idx in range(len(self.reqs)):
            self.release_req(idx, len(self.reqs) - idx, server_args)

        self.filter_batch(retracted_reqs)
        return retracted_reqs

    def retract_decode(
        self, server_args: ServerArgs
    ) -> Tuple[List[Req], float, List[Req]]:
        """Retract the decoding requests when there is not enough memory."""
        sorted_indices = list(range(len(self.reqs)))

        # TODO(lsyin): improve retraction policy for radix cache
        # For spec decoding, filter_batch API can only filter
        # requests from the back, so we can only retract from the back.
        # TODO(sang): Clean up finish path and support better retract
        # policy.
        if not server_args.speculative_algorithm:
            sorted_indices.sort(
                key=lambda i: (
                    len(self.reqs[i].output_ids),
                    -len(self.reqs[i].origin_input_ids),
                ),
                reverse=True,
            )

        retracted_reqs = []
        first_iter = True
        while first_iter or (
            not self.check_decode_mem(selected_indices=sorted_indices)
        ):
            if len(sorted_indices) == 1:
                # Always keep at least one request
                break

            first_iter = False
            idx = sorted_indices.pop()
            req = self.reqs[idx]
            retracted_reqs.append(req)
            # release memory and don't insert into the tree because we need the space instantly
            self.release_req(idx, len(sorted_indices), server_args)

        reqs_to_abort: List[Req] = []
        if len(sorted_indices) <= 1 and not self.check_decode_mem(
            selected_indices=sorted_indices
        ):
            # Even the last remaining request cannot fit in memory.
            # Instead of crashing the scheduler, gracefully abort it.
            last_idx = sorted_indices.pop()
            last_req = self.reqs[last_idx]
            last_req.to_finish = FINISH_ABORT(
                "Out of memory even after retracting all other requests "
                "in the decode batch. Aborting the last request.",
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            reqs_to_abort.append(last_req)
            self.release_req(last_idx, 0, server_args)
            logger.warning(
                "retract_decode: aborted last request %s due to OOM", last_req.rid
            )

        self.filter_batch(keep_indices=sorted_indices)

        # Reqs in batch are filtered
        total_decoded_tokens = sum(len(r.output_ids) for r in self.reqs)
        total_max_new_tokens = sum(r.sampling_params.max_new_tokens for r in self.reqs)

        new_estimate_ratio = (
            total_decoded_tokens
            + envs.SGLANG_RETRACT_DECODE_STEPS.get() * len(self.reqs)
        ) / (
            total_max_new_tokens + 1
        )  # avoid zero division
        new_estimate_ratio = min(1.0, new_estimate_ratio)

        return retracted_reqs, new_estimate_ratio, reqs_to_abort

    def release_req(self, idx: int, remaing_req_count: int, server_args: ServerArgs):
        req = self.reqs[idx]

        if self.hisparse_coordinator is not None and not req.finished():
            self.hisparse_coordinator.retract_req(req)

        if server_args.disaggregation_mode == "decode":
            req.offload_kv_cache(
                self.req_to_token_pool, self.token_to_kv_pool_allocator
            )
        # TODO (csy): for preempted requests, we may want to insert into the tree
        release_kv_cache(req, self.tree_cache, is_insert=False)
        # NOTE(lsyin): we should use the newly evictable memory instantly.
        num_tokens = remaing_req_count * envs.SGLANG_RETRACT_DECODE_STEPS.get()
        evict_from_tree_cache(self.tree_cache, num_tokens)

        req.reset_for_retract()

    def prepare_encoder_info_decode(self):
        # Reset the encoder cached status
        self.encoder_cached = [True] * len(self.reqs)

    def prepare_for_idle(self):
        self.forward_mode = ForwardMode.IDLE
        self.input_ids = torch.empty(0, dtype=torch.int64, device=self.device)
        self.seq_lens = torch.empty(0, dtype=torch.int64, device=self.device)
        self.seq_lens_cpu = torch.empty(0, dtype=torch.int64)
        self.orig_seq_lens = torch.empty(0, dtype=torch.int32, device=self.device)
        self.out_cache_loc = torch.empty(0, dtype=torch.int64, device=self.device)
        self.req_pool_indices = torch.empty(0, dtype=torch.int64, device=self.device)
        self.seq_lens_sum = 0
        self.extend_num_tokens = 0
        self.sampling_info = SamplingBatchInfo.from_schedule_batch(
            self,
            self.model_config.vocab_size,
        )

    @property
    def is_spec_v2(self):
        # FIXME: finally deprecate is_spec_v2
        ret = self.enable_overlap and not self.spec_algorithm.is_none()
        assert not ret or self.spec_algorithm.supports_spec_v2()
        return ret

    def prepare_for_decode(self):
        self.forward_mode = ForwardMode.DECODE
        bs = len(self.reqs)
        # Decode embeds the last output token via embed_tokens; clear the stale
        # prefill-time tensor so it doesn't leak into ForwardBatch.
        self.input_embeds = None

        # Clear context parallel metadata - CP is only for prefill, not decode
        if hasattr(self, "attn_cp_metadata") and self.attn_cp_metadata is not None:
            self.attn_cp_metadata = None

        if self.is_spec_v2:
            # TODO(spec-v2): all spec v2 should go through this path
            draft_input: EagleDraftInput = self.spec_info
            draft_input.prepare_for_decode(self)

        if not self.spec_algorithm.is_none():
            # if spec decoding is used, the decode batch is prepared inside
            # `forward_batch_speculative_generation` after running draft models.
            return

        if self.sampling_info.penalizer_orchestrator.is_required:
            if self.enable_overlap:
                # TODO: this can be slow, optimize this.
                delayed_output_ids = torch.tensor(
                    [
                        (
                            req.output_ids[-1]
                            if len(req.output_ids)
                            else req.origin_input_ids[-1]
                        )
                        for req in self.reqs
                    ],
                    dtype=torch.int64,
                    device=self.device,
                )
                self.sampling_info.penalizer_orchestrator.cumulate_output_tokens(
                    delayed_output_ids
                )
            else:
                self.sampling_info.penalizer_orchestrator.cumulate_output_tokens(
                    self.output_ids.to(torch.int64)
                )

        # Update fields
        # Coerce to int64: torch sampling helpers (sampling_from_probs_torch /
        # top_k_top_p_min_p_sampling_from_probs_torch) return int32 token ids,
        # but downstream kernels enforce int64 (e.g. DeepSeek-V4 hash_topk).
        self.input_ids = self.output_ids.to(torch.int64)
        self.output_ids = None

        if self.model_config.is_encoder_decoder:
            self.prepare_encoder_info_decode()

        # Allocate memory
        self.out_cache_loc = alloc_for_decode(self, token_per_req=1)

        # Update req-level memory management fields
        for req in self.reqs:
            req.decode_batch_idx += 1
            req.kv_committed_len += 1
            req.kv_allocated_len += 1

        # Update seq_lens after allocation
        if self.enable_overlap:
            # Do not use in-place operations in the overlap mode
            self.seq_lens = self.seq_lens + 1
            self.seq_lens_cpu = self.seq_lens_cpu + 1
            self.orig_seq_lens = self.orig_seq_lens + 1
        else:
            # A faster in-place version
            self.seq_lens.add_(1)
            self.seq_lens_cpu.add_(1)
            self.orig_seq_lens.add_(1)
        self.seq_lens_sum += bs

        if self.hisparse_coordinator is not None:
            self.hisparse_coordinator.map_last_loc_to_buffer(
                self.seq_lens,
                self.out_cache_loc,
                self.req_pool_indices,
                self.seq_lens_cpu,
            )

        if get_global_server_args().enable_mamba_extra_buffer():
            if len(self.reqs) == 0:
                self.mamba_track_indices = torch.empty(
                    (0,), dtype=torch.int64, device=self.device
                )
            else:
                # already on device
                all_buffers = torch.stack(
                    [req.mamba_ping_pong_track_buffer for req in self.reqs]
                )
                idx = (
                    torch.tensor(
                        [req.mamba_next_track_idx for req in self.reqs],
                        dtype=torch.int64,
                        pin_memory=True,
                    )
                    .unsqueeze(1)
                    .to(device=all_buffers.device, non_blocking=True)
                )
                self.mamba_track_indices = (
                    torch.gather(all_buffers, 1, idx).squeeze(1).to(torch.int64)
                )

            # async H2D
            self.mamba_track_mask = (
                (self.seq_lens_cpu % get_global_server_args().mamba_track_interval == 0)
                .pin_memory()
                .to(device=self.device, non_blocking=True)
            )

    def maybe_wait_verify_done(self):
        if self.is_spec_v2:
            draft_input: EagleDraftInput = self.spec_info
            if draft_input.verify_done is not None:
                draft_input.verify_done.synchronize()

    def filter_batch(
        self,
        chunked_req_to_exclude: Optional[Union[Req, List[Req]]] = None,
        keep_indices: Optional[List[int]] = None,
        # FIXME(lsyin): deprecate this API after spec v1 is deprecated
        v1_spec_info_filtered: Optional[bool] = False,
    ):
        # FIXME(lsyin): used here to get the correct seq_lens
        # The batch has been launched but we need it verified to get correct next batch info
        self.maybe_wait_verify_done()

        if keep_indices is None:
            if isinstance(chunked_req_to_exclude, Req):
                chunked_req_to_exclude = [chunked_req_to_exclude]
            elif chunked_req_to_exclude is None:
                chunked_req_to_exclude = []
            keep_indices = [
                i
                for i in range(len(self.reqs))
                if not self.reqs[i].finished()
                and self.reqs[i] not in chunked_req_to_exclude
            ]

        if keep_indices is None or len(keep_indices) == 0:
            # Filter out all requests
            self.reqs = []
            return

        if len(keep_indices) == len(self.reqs):
            # No need to filter
            return

        keep_indices_device = torch.tensor(
            keep_indices,
            dtype=torch.int64,
            pin_memory=is_pin_memory_available(self.device),
        ).to(self.device, non_blocking=True)

        if self.model_config.is_encoder_decoder:
            self.encoder_lens = self.encoder_lens[keep_indices_device]
            self.encoder_lens_cpu = [self.encoder_lens_cpu[i] for i in keep_indices]

        self.reqs = [self.reqs[i] for i in keep_indices]
        if self.multimodal_inputs is not None:
            self.multimodal_inputs = [self.multimodal_inputs[i] for i in keep_indices]
        self.req_pool_indices = self.req_pool_indices[keep_indices_device]
        self.seq_lens = self.seq_lens[keep_indices_device]
        self.seq_lens_cpu = self.seq_lens_cpu[keep_indices]
        self.orig_seq_lens = self.orig_seq_lens[keep_indices_device]
        self.out_cache_loc = None
        self.seq_lens_sum = self.seq_lens.sum().item()

        if self.output_ids is not None:
            self.output_ids = self.output_ids[keep_indices_device]

        self.mamba_track_indices = None
        self.mamba_track_mask = None
        self.mamba_track_seqlens = None
        self.return_logprob = any(req.return_logprob for req in self.reqs)
        if self.return_logprob:
            self.top_logprobs_nums = [self.top_logprobs_nums[i] for i in keep_indices]
            self.token_ids_logprobs = [self.token_ids_logprobs[i] for i in keep_indices]
        else:
            self.top_logprobs_nums = None
            self.token_ids_logprobs = None

        self.has_stream = any(req.stream for req in self.reqs)
        self.has_grammar = any(req.grammar for req in self.reqs)

        self.sampling_info.filter_batch(keep_indices, keep_indices_device)
        # NOTE: spec_info filtered before batch filtering only happens in:
        # - Spec v1's verify phase
        # - Only for decode batch (running_batch)
        has_been_filtered = v1_spec_info_filtered and not self.is_spec_v2

        if self.spec_info:
            self.spec_info.filter_batch(
                new_indices=keep_indices_device,
                has_been_filtered=has_been_filtered,
            )

    def merge_batch(self, other: "ScheduleBatch"):
        # In the regular scheduler path:
        # 1) self is always prefill, whose seq_lens is not a future
        # 2) other is always decode, which is finished in previous step
        # so verify_done is already synced and this is a no-op.
        # In disagg decode + overlap, merge_batch can be called before
        # filter_batch, so running_batch.seq_lens may still be a forward_stream
        # future. Synchronize here to avoid a cross-stream data race.
        self.maybe_wait_verify_done()

        # Penalizer orchestrator must be merged before Batch.reqs is merged. This is because
        # orchestrator.merge() depends on Batch.reqs during preparation of each penalizers, so it
        # needs to be called with pre-merged Batch.reqs.
        self.sampling_info.merge_batch(other.sampling_info)

        # Encoder-decoder infos
        if self.model_config.is_encoder_decoder:
            self.encoder_lens = torch.cat([self.encoder_lens, other.encoder_lens])
            self.encoder_lens_cpu.extend(other.encoder_lens_cpu)
        self.req_pool_indices = torch.cat(
            [self.req_pool_indices, other.req_pool_indices]
        )
        self.seq_lens = torch.cat([self.seq_lens, other.seq_lens])
        self.seq_lens_cpu = torch.cat([self.seq_lens_cpu, other.seq_lens_cpu])
        self.orig_seq_lens = torch.cat([self.orig_seq_lens, other.orig_seq_lens])
        self.out_cache_loc = None
        self.seq_lens_sum += other.seq_lens_sum
        if self.output_ids is not None:
            self.output_ids = torch.cat([self.output_ids, other.output_ids])
        self.mamba_track_indices = None
        self.mamba_track_mask = None
        self.mamba_track_seqlens = None
        if self.return_logprob and other.return_logprob:
            self.top_logprobs_nums.extend(other.top_logprobs_nums)
            self.token_ids_logprobs.extend(other.token_ids_logprobs)
        elif self.return_logprob:
            self.top_logprobs_nums.extend([0] * len(other.reqs))
            self.token_ids_logprobs.extend([None] * len(other.reqs))
        elif other.return_logprob:
            self.top_logprobs_nums = [0] * len(self.reqs) + other.top_logprobs_nums
            self.token_ids_logprobs = [None] * len(self.reqs) + other.token_ids_logprobs
        self.reqs.extend(other.reqs)
        if self.multimodal_inputs is not None:
            self.multimodal_inputs.extend(other.multimodal_inputs)

        self.return_logprob |= other.return_logprob
        self.has_stream |= other.has_stream
        self.has_grammar |= other.has_grammar
        self.return_hidden_states |= other.return_hidden_states
        self.is_prefill_only = self.is_prefill_only and other.is_prefill_only

        if self.spec_info:
            self.spec_info.merge_batch(other.spec_info)

    def get_model_worker_batch(
        self, seq_lens_cpu_cache: Optional[torch.Tensor] = None
    ) -> ModelWorkerBatch:

        if self.forward_mode.is_decode_or_idle():
            extend_seq_lens = extend_prefix_lens = extend_logprob_start_lens = None
        else:
            extend_seq_lens = self.extend_lens
            extend_prefix_lens = self.prefix_lens
            extend_logprob_start_lens = self.extend_logprob_start_lens

        if self.sampling_info:
            if self.has_grammar:
                self.sampling_info.grammars = [req.grammar for req in self.reqs]
            else:
                self.sampling_info.grammars = None

        seq_lens_cpu = (
            seq_lens_cpu_cache if seq_lens_cpu_cache is not None else self.seq_lens_cpu
        )

        # Only a plain EXTEND batch built by prepare_for_extend carries gap
        # spans; the attribute outlives that round on a reused batch object.
        _gaps = getattr(self, "splice_gap_spans", None)
        if (self.forward_mode != ForwardMode.EXTEND or not _gaps
                or len(_gaps) != len(self.reqs) or not any(_gaps)):
            _gaps = None
        return ModelWorkerBatch(
            splice_gap_spans=_gaps,
            infix_donor_slots=getattr(self, "infix_donor_slots", None),
            infix_local_rows=getattr(self, "infix_local_rows", None),
            infix_recompute_mask=getattr(self, "infix_recompute_mask", None),
            forward_mode=self.forward_mode,
            input_ids=self.input_ids,
            req_pool_indices=self.req_pool_indices,
            seq_lens=self.seq_lens,
            orig_seq_lens=self.orig_seq_lens,
            out_cache_loc=self.out_cache_loc,
            seq_lens_cpu=seq_lens_cpu,
            seq_lens_sum=self.seq_lens_sum,
            return_logprob=self.return_logprob,
            top_logprobs_nums=self.top_logprobs_nums,
            token_ids_logprobs=self.token_ids_logprobs,
            global_num_tokens=self.global_num_tokens,
            global_num_tokens_for_logprob=self.global_num_tokens_for_logprob,
            is_extend_in_batch=self.is_extend_in_batch,
            all_extend_in_batch=self.all_extend_in_batch,
            can_run_dp_cuda_graph=self.can_run_dp_cuda_graph,
            tbo_split_seq_index=self.tbo_split_seq_index,
            global_forward_mode=self.global_forward_mode,
            extend_num_tokens=self.extend_num_tokens,
            extend_seq_lens=extend_seq_lens,
            extend_prefix_lens=extend_prefix_lens,
            extend_logprob_start_lens=extend_logprob_start_lens,
            multimodal_inputs=self.multimodal_inputs,
            encoder_cached=self.encoder_cached,
            encoder_lens=self.encoder_lens,
            encoder_lens_cpu=self.encoder_lens_cpu,
            encoder_out_cache_loc=self.encoder_out_cache_loc,
            lora_ids=[req.lora_id for req in self.reqs],
            sampling_info=self.sampling_info,
            input_embeds=self.input_embeds,

            # --- CPSR SCHEDULER PLUMBING PATCH ---
            # Attach your radix tree attributes from individual request objects to the worker batch
            #cpsr_normal_prefix_len=[getattr(req, "cpsr_normal_prefix_len", 0) for req in self.reqs],
            #cpsr_frozen_len=[getattr(req, "cpsr_frozen_len", 0) for req in self.reqs],
            # --------------------------------------

            replace_embeds=self.replace_embeds,
            replace_positions=self.replace_positions,
            ne_token_table=self.ne_token_table,
            token_type_ids=self.token_type_ids,
            spec_algorithm=self.spec_algorithm,
            spec_info=self.spec_info,
            hicache_consumer_index=self.hicache_consumer_index,
            capture_hidden_mode=(
                CaptureHiddenMode.FULL
                if self.return_hidden_states
                else (
                    getattr(
                        self.spec_info, "capture_hidden_mode", CaptureHiddenMode.NULL
                    )
                    if self.spec_info
                    else CaptureHiddenMode.NULL
                )
            ),
            extend_input_logprob_token_ids=self.extend_input_logprob_token_ids,
            is_prefill_only=self.is_prefill_only,
            multi_item_delimiter_indices=self.multi_item_delimiter_indices,
            dimensions=self.dimensions,
            return_pooled_hidden_states=self.return_pooled_hidden_states,
            dllm_block_offsets=[req.dllm_block_offset for req in self.reqs],
            dllm_config=self.dllm_config,
            reqs=self.reqs,
            has_grammar=self.has_grammar,
            mamba_track_indices=self.mamba_track_indices,
            mamba_track_mask=self.mamba_track_mask,
            mamba_track_seqlens=self.mamba_track_seqlens,
            infix_rotate=getattr(self, "infix_rotate", None),
            layer_repair=(getattr(self, "layer_repair", None)
                          if self.forward_mode.is_extend() else None),
        )

    def copy(self):
        # Only contain fields that will be used by process_batch_result.
        # Shallow-copy the reqs list so that in-place mutations (filter_batch,
        # merge_batch) on the original don't corrupt this snapshot.
        return ScheduleBatch(
            reqs=self.reqs[:],
            req_to_token_pool=self.req_to_token_pool,
            req_pool_indices=self.req_pool_indices,
            model_config=self.model_config,
            forward_mode=self.forward_mode,
            out_cache_loc=self.out_cache_loc,
            return_logprob=self.return_logprob,
            decoding_reqs=self.decoding_reqs,
            spec_algorithm=self.spec_algorithm,
            global_num_tokens=self.global_num_tokens,
            global_num_tokens_for_logprob=self.global_num_tokens_for_logprob,
            can_run_dp_cuda_graph=self.can_run_dp_cuda_graph,
            all_extend_in_batch=self.all_extend_in_batch,
            is_extend_in_batch=self.is_extend_in_batch,
            is_prefill_only=self.is_prefill_only,
            seq_lens_cpu=self.seq_lens_cpu,
            enable_overlap=self.enable_overlap,
            mamba_track_indices=self.mamba_track_indices,
            mamba_track_mask=self.mamba_track_mask,
            mamba_track_seqlens=self.mamba_track_seqlens,
            dp_cooperation_info=self.dp_cooperation_info,
            prefill_stats=self.prefill_stats,
            fpm_start_time=self.fpm_start_time,
            forward_iter=self.forward_iter,
        )

    def maybe_evict_swa(self):
        if self.tree_cache.supports_swa():
            sliding_window_size = self.tree_cache.sliding_window_size
            server_args = get_global_server_args()

            release_leaf_lock = (
                envs.SGLANG_OPT_SWA_RELEASE_LEAF_LOCK_AFTER_WINDOW.get()
                and hasattr(self.tree_cache, "dec_swa_lock_only")
            )

            # Eviction_interval: trade-off between SWA token waste and eviction overhead
            page_size = self.tree_cache.page_size
            eviction_interval = max(
                page_size,
                int(
                    sliding_window_size
                    * envs.SGLANG_SWA_EVICTION_INTERVAL_MULTIPLIER.get()
                ),
            )
            eviction_interval = (eviction_interval // page_size) * page_size
            for idx, req in enumerate(self.reqs):
                if self.forward_mode.is_decode():
                    # We set evict_swa condition here with two reasons:
                    # 1. In overlap scheduler, we cannot evict swa when req.decode_batch_idx == 0 since the prev extend batch is still running.
                    # 2. Evict swa every eviction_interval tokens to reduce the overhead.
                    if req.decode_batch_idx % eviction_interval == 1:
                        self._evict_swa(req, req.seqlen - 1)

                    # Once the decode position has moved past the sliding window,
                    # the SWA portion of the prefill-time tree lock is no longer
                    # needed by this request. Convert it from protected to
                    # evictable so SWA LRU can reclaim it under pressure.
                    if (
                        release_leaf_lock
                        and not req.swa_prefix_lock_released
                        and req.swa_uuid_for_lock is not None
                        and req.last_node is not None
                        and req.decode_batch_idx >= sliding_window_size
                    ):
                        self.tree_cache.dec_swa_lock_only(
                            req.last_node, req.swa_uuid_for_lock
                        )
                        req.swa_prefix_lock_released = True
                elif self.forward_mode.is_extend() and self.tree_cache.is_chunk_cache():
                    pre_len = self.prefix_lens[idx]
                    if self.enable_overlap:
                        # In chunked prefill case, when the second extend batch is scheduling, the first extend batch is still running, so we cannot evict swa tokens
                        if req.extend_batch_idx < 2:
                            continue
                        else:
                            pre_len = (
                                pre_len - server_args.chunked_prefill_size
                                if server_args.chunked_prefill_size > 0
                                else pre_len
                            )
                            self._evict_swa(req, pre_len)
                    else:
                        self._evict_swa(req, pre_len)

    def _evict_swa(self, req: Req, pre_len: int):
        assert self.tree_cache.supports_swa(), "prefix cache must support swa"
        sliding_window_size = self.tree_cache.sliding_window_size

        # For swa radix cache, we need to evict the tokens that are not in the tree cache and also not in the sliding window
        assert (
            req.cache_protected_len % self.tree_cache.page_size == 0
        ), "cache_protected_len must be page aligned"
        req.swa_evicted_seqlen = max(req.swa_evicted_seqlen, req.cache_protected_len)

        # Subtract an extra page_size so the eviction frontier never reaches the
        # radix tree insert boundary (page_floor(seq_len)). This keeps at least one
        # page of non-evicted SWA KV for the tree to store as a non-tombstone node,
        # preserving cache reuse in multi-turn scenarios. Without this, leaf nodes
        # may become tombstoned, causing SWA memory leak.
        # See also: _insert_helper case 3 in swa_radix_cache.py (defensive counterpart).
        new_swa_evicted_seqlen = max(
            req.swa_evicted_seqlen,
            pre_len - sliding_window_size - self.tree_cache.page_size,
        )

        if self.tree_cache.page_size > 1:
            new_swa_evicted_seqlen = (
                new_swa_evicted_seqlen // self.tree_cache.page_size
            ) * self.tree_cache.page_size

        if new_swa_evicted_seqlen > req.swa_evicted_seqlen:
            free_slots = self.req_to_token_pool.req_to_token[
                req.req_pool_idx, req.swa_evicted_seqlen : new_swa_evicted_seqlen
            ]
            self.token_to_kv_pool_allocator.free_swa(free_slots)
            req.swa_evicted_seqlen = new_swa_evicted_seqlen

    def __str__(self):
        return (
            f"ScheduleBatch(forward_mode={self.forward_mode.name if self.forward_mode else 'None'}, "
            f"#req={(len(self.reqs))})"
        )


@dataclasses.dataclass
class ModelWorkerBatch:
    # The forward mode
    forward_mode: ForwardMode
    # The input ids
    input_ids: torch.Tensor
    # The indices of requests in the req_to_token_pool
    req_pool_indices: torch.Tensor
    # The sequence length
    seq_lens: torch.Tensor
    # The indices of output tokens in the token_to_kv_pool_allocator
    out_cache_loc: torch.Tensor
    # The sequence length tensor on CPU
    seq_lens_cpu: Optional[torch.Tensor]
    seq_lens_sum: int

    # For logprob
    return_logprob: bool
    top_logprobs_nums: Optional[List[int]]
    token_ids_logprobs: Optional[List[List[int]]]

    # For DP attention
    global_num_tokens: Optional[List[int]]
    global_num_tokens_for_logprob: Optional[List[int]]
    is_extend_in_batch: bool
    all_extend_in_batch: bool
    can_run_dp_cuda_graph: bool


    tbo_split_seq_index: Optional[int]
    global_forward_mode: Optional[ForwardMode]

    # For extend
    extend_num_tokens: Optional[int]
    extend_seq_lens: Optional[List[int]]
    extend_prefix_lens: Optional[List[int]]
    extend_logprob_start_lens: Optional[List[int]]
    extend_input_logprob_token_ids: Optional[torch.Tensor]

    # For multimodal
    multimodal_inputs: Optional[List[MultimodalInputs]]

    # For encoder-decoder
    encoder_cached: Optional[List[bool]]
    encoder_lens: Optional[torch.Tensor]
    encoder_lens_cpu: Optional[List[int]]
    encoder_out_cache_loc: Optional[torch.Tensor]

    # For LoRA
    lora_ids: Optional[List[str]]

    # Sampling info
    sampling_info: SamplingBatchInfo
    

    # --- CPSR TYPE DECLARATIONS ---
    """cpsr_normal_prefix_len: Optional[List[int]] = None
    cpsr_frozen_len: Optional[List[int]] = None"""
    
    # The original sequence lengths, Qwen-1M related
    orig_seq_lens: Optional[torch.Tensor] = None

    # The input Embeds
    input_embeds: Optional[torch.Tensor] = None
    replace_embeds: Optional[torch.Tensor] = None
    replace_positions: Optional[torch.Tensor] = None

    # token table for ngram embedding
    ne_token_table: Optional[torch.Tensor] = None

    # For corss-encoder model
    token_type_ids: Optional[torch.Tensor] = None

    # Speculative decoding
    spec_algorithm: SpeculativeAlgorithm = None

    spec_info: Optional[SpecInput] = None

    # If set, the output of the batch contains the hidden states of the run.
    capture_hidden_mode: CaptureHiddenMode = None
    hicache_consumer_index: int = -1

    # For matryoshka embeddings
    dimensions: Optional[list[int]] = None

    # Whether to return pooled hidden states (pre-head transformer output)
    return_pooled_hidden_states: bool = False

    # Whether this batch is prefill-only (no token generation needed)
    is_prefill_only: bool = False

    # Pre-computed delimiter indices for multi-item scoring (CPU tensors, one per request)
    multi_item_delimiter_indices: Optional[List[torch.Tensor]] = None

    # Diffusion LLM
    dllm_block_offsets: Optional[List[int]] = None
    dllm_config: Optional[DllmConfig] = None

    # For constrained decoding
    # FIXME(lsyin): remove this after fully overlap grammar
    reqs: Optional[List[Req]] = None
    has_grammar: bool = False

    # For hidden states before normal
    return_hidden_states_before_norm: bool = False

    # For mamba state tracking
    mamba_track_indices: Optional[torch.Tensor] = None  # shape: [b], int64
    mamba_track_mask: Optional[torch.Tensor] = None  # shape: [b], bool
    mamba_track_seqlens: Optional[torch.Tensor] = None  # shape: [b], int64

    infix_rotate: Optional[list] = None
    # SGLANG_SPLICE_REPAIR_LAYERS: (extend rows, donor slots)
    layer_repair: Optional[tuple] = None
  
    infix_recompute_mask: Optional[torch.Tensor] = None
    infix_local_rows: Optional[torch.Tensor] = None
    infix_donor_slots: Optional[torch.Tensor] = None
    # per-request list of (offset, length, own_slots) gap spans
    # (dag_splice.find_gap_spans / materialize_front_repair_gaps), or None.
    # Read by ForwardBatch.init_new (RoPE positions) and the FlashInfer
    # prefill plan (attention over the gap's KV).
    splice_gap_spans: Optional[list] = None


