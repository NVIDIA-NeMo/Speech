#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Registry retention can expire an image before its GitHub digest record.
set -euo pipefail
registry=$1
digest=$2
if [[ -z "$digest" ]]; then
    exit 0
fi
[[ "$digest" =~ ^sha256:[0-9a-f]{64}$ ]] || exit 1
image="$registry/nemo-speech@$digest"
if error=$(docker buildx imagetools inspect "$image" 2>&1); then
    echo "$image"
elif [[ "$error" == *"not found"* || "$error" == *"manifest unknown"* ]]; then
    echo "Wheel image expired: $image" >&2
else
    echo "$error" >&2
    exit 1
fi
