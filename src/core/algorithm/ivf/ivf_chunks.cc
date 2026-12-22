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

#include "ivf_chunks.h"
#include <limits>
#include <mutex>

namespace zvec::core {
namespace {
std::string ChunkName(size_t list, size_t ordinal) {
  return "ivf.stream.v1." + std::to_string(list) + "." +
         std::to_string(ordinal);
}
}  // namespace

int IVFChunks::load(const IndexStorage::Pointer &storage, size_t lists) {
  storage_ = storage;
  publication_ = storage->get(kPublished);
  if (!publication_ || publication_->data_size() != lists * sizeof(uint32_t) ||
      stride_ <= sizeof(uint64_t) || stride_ > SIZE_MAX / kCapacity) {
    return IndexError_InvalidFormat;
  }
  lists_.resize(lists);
  for (size_t list = 0; list < lists; ++list) {
    uint32_t remaining;
    if (publication_->fetch(list * sizeof(remaining), &remaining,
                            sizeof(remaining)) != sizeof(remaining) ||
        remaining > UINT32_MAX - base_count_ - rows_.size())
      return IndexError_InvalidFormat;
    auto &chunks = lists_[list];
    while (remaining) {
      auto seg = storage->get(ChunkName(list, chunks.size()));
      const auto used = std::min(remaining, kCapacity);
      if (!seg || seg->data_size() != used * stride_ ||
          seg->capacity() < stride_ * kCapacity)
        return IndexError_InvalidFormat;
      auto &chunk = chunks.emplace_back();
      chunk.segment = seg;
      chunk.ids.reserve(kCapacity);
      for (size_t i = 0; i < used; ++i) {
        uint64_t key;
        const size_t off = i * stride_;
        const uint32_t id = base_count_ + rows_.size();
        if (seg->fetch(off, &key, sizeof(key)) != sizeof(key) ||
            key == UINT64_MAX || !ids_.emplace(key, id).second)
          return IndexError_InvalidFormat;
        rows_.push_back({key, seg, off + sizeof(key)});
        chunk.ids.push_back(id);
      }
      remaining -= used;
    }
    // A count truncated at a chunk boundary must not hide committed rows
    // or let the next writer overwrite a non-empty segment.
    const auto next = ChunkName(list, chunks.size());
    if (storage_->has(next)) {
      auto extra = storage_->get(next);
      if (!extra || extra->data_size() != 0) return IndexError_InvalidFormat;
    }
  }
  count_ = rows_.size();
  return 0;
}

int IVFChunks::append(uint32_t list, uint64_t key, const void *code) {
  std::unique_lock lock(mutex_);
  if (list >= lists_.size() || key == UINT64_MAX || !code)
    return IndexError_InvalidArgument;
  if (ids_.count(key)) return IndexError_Duplicate;
  if (rows_.size() >= UINT32_MAX - base_count_) return IndexError_OutOfRange;
  auto &chunks = lists_[list];
  if (chunks.empty() || chunks.back().ids.size() == kCapacity) {
    auto name = ChunkName(list, chunks.size());
    if (!storage_->has(name)) {
      int ret = storage_->append(name, stride_ * kCapacity);
      if (ret) return ret;
    }
    Chunk next;
    next.segment = storage_->get(name);
    if (!next.segment || next.segment->capacity() < stride_ * kCapacity)
      return IndexError_InvalidFormat;
    next.ids.reserve(kCapacity);
    chunks.emplace_back(std::move(next));
  }

  auto &chunk = chunks.back();
  const uint32_t id = base_count_ + rows_.size();
  const size_t off = chunk.ids.size() * stride_;
  const size_t len = stride_ - sizeof(key);
  const uint32_t published =
      (chunks.size() - 1) * kCapacity + chunk.ids.size() + 1;
  // Complete allocations before changing the published count. The new slot
  // can be overwritten by a retry if a segment write fails.
  if (rows_.size() == rows_.capacity())
    rows_.reserve(std::max<size_t>(kCapacity, rows_.size() * 2));
  ids_.emplace(key, id);
  if (chunk.segment->write(off, &key, sizeof(key)) != sizeof(key) ||
      chunk.segment->write(off + sizeof(key), code, len) != len ||
      publication_->write(list * sizeof(published), &published,
                          sizeof(published)) != sizeof(published)) {
    ids_.erase(key);
    // A failed data write may already have extended the segment. Restore
    // the committed length so reopen can still validate the previous tail.
    chunk.segment->resize(off);
    return IndexError_WriteData;
  }
  rows_.push_back({key, chunk.segment, off + sizeof(key)});
  chunk.ids.push_back(id);
  count_ = rows_.size();
  return 0;
}

uint32_t IVFChunks::find(uint64_t key) const {
  std::shared_lock lock(mutex_);
  auto it = ids_.find(key);
  return it == ids_.end() ? UINT32_MAX : it->second;
}

uint64_t IVFChunks::key(uint32_t id) const {
  std::shared_lock lock(mutex_);
  const size_t index = id - base_count_;
  return index < rows_.size() ? rows_[index].key : UINT64_MAX;
}

int IVFChunks::read(uint32_t id, IndexStorage::MemoryBlock &block) const {
  std::shared_lock lock(mutex_);
  const size_t index = id - base_count_;
  if (index >= rows_.size()) return IndexError_OutOfRange;
  const auto &row = rows_[index];
  const size_t len = stride_ - sizeof(uint64_t);
  return row.segment->read(row.offset, block, len) == len ? 0
                                                          : IndexError_ReadData;
}

}  // namespace zvec::core
