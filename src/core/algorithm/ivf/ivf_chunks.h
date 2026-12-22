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

#include <atomic>
#include <shared_mutex>
#include <unordered_map>
#include <zvec/core/framework/index_storage.h>

namespace zvec::core {

// The trained postings stay immutable. A list's published row count determines
// both its chunk directory and the length of the last chunk. Local IDs are
// private to an open instance; only document keys need to survive a restart.
class IVFChunks {
 public:
  static constexpr const char *kPublished = "ivf.stream.v1.published";
  static constexpr uint32_t kCapacity = 128;

  explicit IVFChunks(uint32_t base_count, size_t code_size)
      : base_count_(base_count), stride_(sizeof(uint64_t) + code_size) {}

  int load(const IndexStorage::Pointer &storage, size_t lists);
  int append(uint32_t list, uint64_t key, const void *code);
  size_t count() const {
    return count_.load();
  }
  uint32_t find(uint64_t key) const;
  uint64_t key(uint32_t id) const;
  int read(uint32_t id, IndexStorage::MemoryBlock &block) const;

  template <typename Visit>
  int scan(size_t list, Visit visit) const {
    std::shared_lock lock(mutex_);
    if (list >= lists_.size()) return IndexError_OutOfRange;
    for (const auto &chunk : lists_[list]) {
      IndexStorage::MemoryBlock data;
      const size_t bytes = chunk.ids.size() * stride_;
      if (chunk.segment->read(0, data, bytes) != bytes)
        return IndexError_ReadData;
      auto *row = static_cast<const char *>(data.data());
      for (auto id : chunk.ids) {
        visit(id, rows_[id - base_count_].key, row + sizeof(uint64_t));
        row += stride_;
      }
    }
    return 0;
  }

 private:
  struct Chunk {
    IndexStorage::Segment::Pointer segment;
    std::vector<uint32_t> ids;
  };
  struct Row {
    uint64_t key;
    IndexStorage::Segment::Pointer segment;
    size_t offset;
  };
  const uint32_t base_count_;
  const size_t stride_;
  IndexStorage::Pointer storage_;
  IndexStorage::Segment::Pointer publication_;
  mutable std::shared_mutex mutex_;
  std::vector<std::vector<Chunk>> lists_;
  std::vector<Row> rows_;
  std::unordered_map<uint64_t, uint32_t> ids_;
  std::atomic<size_t> count_{0};
};

}  // namespace zvec::core
