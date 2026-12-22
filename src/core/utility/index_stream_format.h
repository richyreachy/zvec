// Copyright 2025-present the zvec project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#pragma once

#include <cstdint>
#include <zvec/ailego/logger/logger.h>
#include <zvec/core/framework/index_storage.h>

namespace zvec::core {

// A single immutable marker per file, independent of the software build
// ("IndexVersion"). Never infer appendability from the requested configuration.
struct IndexStreamFormat {
  static constexpr const char *kSegment = "IndexStreamVersion";
  static constexpr uint32_t kVersion = 1;

  static int write(IndexStorage &storage) {
    int ret = storage.append(kSegment, sizeof(kVersion));
    if (ret != 0) return ret;
    auto seg = storage.get(kSegment);
    if (!seg ||
        seg->write(0, &kVersion, sizeof(kVersion)) != sizeof(kVersion) ||
        seg->resize(sizeof(kVersion)) != sizeof(kVersion))
      return IndexError_WriteData;
    return 0;
  }

  static int read(IndexStorage &storage, bool *streaming) {
    *streaming = false;
    if (!storage.has(kSegment)) {
      // An unmarked experimental file must never silently lose its tail
      // through the static reader. Inspect names only, not chunk contents.
      if (storage.has("diskann.stream.v1.graph.meta") ||
          storage.has("diskann.stream.v1.nodes.0") ||
          storage.has("diskann.stream.v1.codes.0") ||
          storage.has("ivf.stream.v1.counts") ||
          storage.has("ivf.stream.v1.published")) {
        LOG_ERROR("Unversioned streaming index: missing IndexStreamVersion");
        return IndexError_InvalidFormat;
      }
      for (const auto &entry : storage.get_all()) {
        if (entry.first.find("ivf.stream.") == 0 ||
            entry.first.find("diskann.stream.") == 0)
          return IndexError_InvalidFormat;
      }
      return 0;
    }
    auto seg = storage.get(kSegment);
    uint32_t version = 0;
    if (!seg || seg->data_size() != sizeof(version) ||
        seg->fetch(0, &version, sizeof(version)) != sizeof(version)) {
      LOG_ERROR("Invalid IndexStreamVersion segment");
      return IndexError_InvalidFormat;
    }
    if (version != kVersion) {
      LOG_ERROR("Unsupported IndexStreamVersion: %u", version);
      return IndexError_InvalidFormat;
    }
    *streaming = true;
    return 0;
  }
};

}  // namespace zvec::core
