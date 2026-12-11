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
#include "diskann_chunk_store.h"
#include <limits>
#include <ailego/utility/memory_helper.h>
#include <zvec/ailego/utility/time_helper.h>
#include <zvec/core/framework/index_error.h>

namespace zvec {
namespace core {
namespace {
constexpr char kMeta[] = "diskann.stream.v2.graph.meta";
constexpr char kHeader[] = "diskann.stream.v2.graph.header";
constexpr char kOldMeta[] = "HnswT2S0";
constexpr char kOldHeader[] = "HnswT1S0";
}  // namespace

int DiskAnnChunkStore::detect_layout(const IndexStorage &storage,
                                     Layout *layout) {
  const bool v1 = storage.has("diskann.stream.v1.rabitq");
  const bool v2 = storage.has("diskann.stream.v2.rabitq");
  if ((v1 && v2) || v1 != storage.has(kOldMeta) ||
      v1 != storage.has(kOldHeader) || v2 != storage.has(kMeta) ||
      v2 != storage.has(kHeader) || (!v1 && !v2 && storage.has("IndexMeta"))) {
    return IndexError_InvalidFormat;
  }
  *layout = v1 ? Layout::kV1 : Layout::kV2;
  return 0;
}

std::string DiskAnnChunkStore::chunk_name(Kind kind, uint64_t seq) const {
  const bool old = layout_ == Layout::kV1;
  switch (kind) {
    case Kind::kHeader:
      return old ? kOldHeader : kHeader;
    case Kind::kNodes:
      return (old ? "HnswT3S" : "diskann.stream.v2.nodes.") +
             std::to_string(seq);
    case Kind::kEdgeDistances:
      return (old ? "HnswT7S" : "diskann.stream.v2.edge_distances.") +
             std::to_string(seq);
  }
  std::abort();
}

int DiskAnnChunkStore::load_meta(const Chunk::Pointer &segment) {
  if (layout_ == Layout::kV1) {
    if (segment->data_size() != sizeof(legacy_) ||
        segment->fetch(0, &legacy_, sizeof(legacy_)) != sizeof(legacy_))
      return IndexError_InvalidFormat;
    meta_ = {legacy_.chunk_size, legacy_.graph_bytes, legacy_.counts[3],
             legacy_.counts[7],  legacy_.revision,    legacy_.created,
             legacy_.updated};
  } else if (segment->data_size() != sizeof(meta_) ||
             segment->fetch(0, &meta_, sizeof(meta_)) != sizeof(meta_)) {
    return IndexError_InvalidFormat;
  }
  if (!meta_.chunk_size || meta_.chunk_size > UINT32_MAX ||
      meta_.graph_bytes < segment->capacity() ||
      meta_.node_chunks > UINT32_MAX || meta_.distance_chunks > UINT32_MAX)
    return IndexError_InvalidFormat;
  return 0;
}

int DiskAnnChunkStore::write_meta() {
  if (layout_ == Layout::kV1) {
    legacy_.counts[3] = meta_.node_chunks;
    legacy_.counts[7] = meta_.distance_chunks;
    legacy_.graph_bytes = meta_.graph_bytes;
    legacy_.revision = meta_.revision;
    legacy_.updated = meta_.updated;
    return meta_segment_->write(0, &legacy_, sizeof(legacy_)) == sizeof(legacy_)
               ? 0
               : IndexError_WriteData;
  }
  return meta_segment_->write(0, &meta_, sizeof(meta_)) == sizeof(meta_)
             ? 0
             : IndexError_WriteData;
}

int DiskAnnChunkStore::open(IndexStorage::Pointer storage, uint32_t &chunk_size,
                            bool /*check_crc*/) {
  if (!storage || storage_) return IndexError_NoReady;
  auto segment = storage->get(layout_ == Layout::kV1 ? kOldMeta : kMeta);
  if (segment) {
    int ret = load_meta(segment);
    if (ret != 0) return ret;
    chunk_size = static_cast<uint32_t>(meta_.chunk_size);
  } else {
    if (layout_ == Layout::kV1) return IndexError_InvalidFormat;
    int ret = storage->append(kMeta, sizeof(Meta));
    if (ret != 0) return ret;
    segment = storage->get(kMeta);
    if (!segment) return IndexError_WriteData;
    const auto now = static_cast<uint64_t>(ailego::Realtime::Seconds());
    meta_ = {chunk_size, segment->capacity(), 0, 0, 0, now, now};
    if (segment->write(0, &meta_, sizeof(meta_)) != sizeof(meta_))
      return IndexError_WriteData;
  }
  stats_.set_index_size(meta_.graph_bytes);
  stats_.set_check_point(storage->check_point());
  stats_.set_revision_id(meta_.revision);
  stats_.set_create_time(meta_.created);
  stats_.set_update_time(meta_.updated);
  page_size_ = storage->is_huge_page() ? ailego::MemoryHelper::HugePageSize()
                                       : ailego::MemoryHelper::PageSize();
  meta_segment_ = std::move(segment);
  storage_ = std::move(storage);
  return 0;
}

Chunk::Pointer DiskAnnChunkStore::get_chunk(Kind kind, uint64_t seq) const {
  return storage_->get(chunk_name(kind, seq));
}

size_t DiskAnnChunkStore::get_chunk_cnt(Kind kind) const {
  switch (kind) {
    case Kind::kHeader:
      return storage_->has(chunk_name(kind, 0)) ? 1 : 0;
    case Kind::kNodes:
      return meta_.node_chunks;
    case Kind::kEdgeDistances:
      return meta_.distance_chunks;
  }
  std::abort();
}

int DiskAnnChunkStore::allocate(const std::string &name, size_t bytes,
                                Chunk::Pointer *chunk) {
  const size_t mask = page_size_ - 1;
  if (bytes > std::numeric_limits<size_t>::max() - mask)
    return IndexError_IndexFull;
  const size_t capacity = (bytes + mask) & ~mask;
  const auto used = stats_.index_size();
  if (used >= limit_ || capacity >= limit_ - used) return IndexError_IndexFull;
  int ret = storage_->append(name, capacity);
  if (ret != 0) return ret;
  *chunk = storage_->get(name);
  if (!*chunk) return IndexError_WriteData;
  *stats_.mutable_index_size() += (*chunk)->capacity();
  return 0;
}

std::pair<int, Chunk::Pointer> DiskAnnChunkStore::alloc_chunk(Kind kind,
                                                              uint64_t seq,
                                                              size_t bytes) {
  const size_t count = get_chunk_cnt(kind);
  if (seq < count) {
    // A previous quota failure can leave an allocated distance chunk before
    // the first node is published. Reuse it without charging it twice.
    auto existing = get_chunk(kind, seq);
    if (!existing || existing->capacity() < bytes)
      return {IndexError_InvalidFormat, nullptr};
    return {0, std::move(existing)};
  }
  if (seq != count) return {IndexError_InvalidFormat, nullptr};
  Chunk::Pointer chunk;
  int ret = allocate(chunk_name(kind, seq), bytes, &chunk);
  if (ret != 0) return {ret, nullptr};
  if (kind == Kind::kNodes) ++meta_.node_chunks;
  if (kind == Kind::kEdgeDistances) ++meta_.distance_chunks;
  meta_.graph_bytes += chunk->capacity();
  ret = write_meta();
  return {ret, ret == 0 ? std::move(chunk) : nullptr};
}

void DiskAnnChunkStore::account_auxiliary_chunk(const Chunk::Pointer &chunk) {
  *stats_.mutable_index_size() += chunk->capacity();
}

int DiskAnnChunkStore::alloc_auxiliary_chunk(const std::string &name,
                                             size_t bytes,
                                             Chunk::Pointer *chunk) {
  return allocate(name, bytes, chunk);
}

void DiskAnnChunkStore::mark_dirty() {
  if (!dirty_) {
    dirty_ = true;
    stats_.set_revision_id(++meta_.revision);
  }
}

int DiskAnnChunkStore::flush(uint64_t checkpoint) {
  if (!storage_) return IndexError_NoReady;
  meta_.updated = ailego::Realtime::Seconds();
  int ret = write_meta();
  if (ret != 0) return ret;
  storage_->refresh(checkpoint);
  ret = storage_->flush();
  if (ret == 0) {
    stats_.set_update_time(meta_.updated);
    stats_.set_check_point(checkpoint);
  }
  return ret;
}

int DiskAnnChunkStore::close() {
  int ret = storage_ && (dirty_ || storage_->is_dirty()) ? flush(0) : 0;
  meta_segment_.reset();
  storage_.reset();
  dirty_ = false;
  return ret;
}

}  // namespace core
}  // namespace zvec
