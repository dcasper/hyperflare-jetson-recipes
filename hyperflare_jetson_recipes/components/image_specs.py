# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Recipe-owned ImageProcessorSpec definitions for Jetson vision recipes."""

from ignition.preparation.frontend import ImageProcessorSpec


def _extract_qwen(_image, model):
    return {
        "min_pixels": 65536,
        "max_pixels": 16777216,
        "position_side": 48,
        "image_token_id": model["image_token_id"],
        "video_token_id": model["video_token_id"],
    }


QWEN35_IMAGE_SPEC = ImageProcessorSpec(
    profile="qwen",
    label="",
    image_processor_fields={
        "image_mean": [0.5] * 3,
        "image_std": [0.5] * 3,
        "processor_class": "Qwen3VLProcessor",
        "image_processor_type": "Qwen2VLImageProcessorFast",
        "patch_size": 16,
        "temporal_patch_size": 2,
        "merge_size": 2,
    },
    image_processor_optional_fields={
        "resample": 3,
        "rescale_factor": 1 / 255,
        "do_resize": True,
        "do_rescale": True,
        "do_normalize": True,
        "do_convert_rgb": True,
    },
    size_fields={"shortest_edge": 65536, "longest_edge": 16777216},
    model_fields={"model_type": "qwen3_5"},
    vision_fields={
        "patch_size": 16,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
        "in_channels": 3,
        "num_position_embeddings": 2304,
    },
    extract=_extract_qwen,
)

INKLING2_IMAGE_SPEC = ImageProcessorSpec(
    profile="padded_grid",
    label="padded-grid",
    processor_fields={"processor_class": "Inkling2Processor"},
    image_processor_key="image_processor",
    image_processor_fields={
        "image_processor_type": "Inkling2ImageProcessor",
        "size": {"height": 40, "width": 40},
        "image_mean": [0.5] * 3,
        "image_std": [0.5] * 3,
        "rescale_factor": 1 / 255,
        "do_rescale": True,
        "do_normalize": True,
        "do_convert_rgb": True,
    },
    image_processor_exact_keys=True,
    model_fields={"model_type": "inkling2"},
    vision_fields={
        "native_patch_size": 20,
        "adapter_merge_size": 2,
        "posemb_grid_size": 32,
        "temporal_patch_size": 2,
    },
    default_preprocessor="processor_config.json",
)

QWEN4_IMAGE_SPEC = ImageProcessorSpec(
    profile="qwen",
    label="",
    image_processor_fields={
        "image_mean": [0.5] * 3,
        "image_std": [0.5] * 3,
        "processor_class": "Qwen4VLProcessor",
        "image_processor_type": "Qwen2VLImageProcessorFast",
        "patch_size": 16,
        "temporal_patch_size": 2,
        "merge_size": 2,
    },
    image_processor_optional_fields={
        "resample": 3,
        "rescale_factor": 1 / 255,
        "do_resize": True,
        "do_rescale": True,
        "do_normalize": True,
        "do_convert_rgb": True,
    },
    size_fields={"shortest_edge": 65536, "longest_edge": 16777216},
    model_fields={"model_type": "qwen4_moe"},
    vision_fields={
        "patch_size": 16,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
        "in_channels": 3,
        "num_position_embeddings": 2304,
    },
    extract=_extract_qwen,
)
