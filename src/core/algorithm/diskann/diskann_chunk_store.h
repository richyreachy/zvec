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

#include "algorithm/vamana/vamana_chunk_store.h"

namespace zvec {
namespace core {

class DiskAnnChunkStore final : public VamanaChunkStore {
 public:
  enum class Layout { kV1, kV2 };
  DiskAnnChunkStore(IndexStreamer::Stats &stats, Layout layout)
      : stats_(stats), layout_(layout) {}

  static int detect_layout(const IndexStorage &storage, Layout *layout);
  static const char *prefix(Layout layout) {
    return layout == Layout::kV1 ? "diskann.stream.v1." : "diskann.stream.v2.";
  }

  int open(IndexStorage::Pointer storage, uint32_t &chunk_size, bool) override;
  int flush(uint64_t checkpoint) override;
  int close() override;
  IndexStorage::Pointer storage() const override {
    return storage_;
  }
  void set_max_chunks_size(size_t bytes) override {
    limit_ = bytes;
  }
  Chunk::Pointer get_chunk(Kind kind, uint64_t seq) const override;
  size_t get_chunk_cnt(Kind kind) const override;
  std::pair<int, Chunk::Pointer> alloc_chunk(Kind kind, uint64_t seq,
                                             size_t bytes) override;
  bool dirty() const override {
    return dirty_;
  }
  void mark_dirty() override;

  // Named navigation segments share the graph budget. Recount them on open.
  void account_auxiliary_chunk(const Chunk::Pointer &chunk);
  int alloc_auxiliary_chunk(const std::string &name, size_t bytes,
                            Chunk::Pointer *chunk);

 private:
  struct Meta {
    uint64_t chunk_size{};
    uint64_t graph_bytes{};
    uint64_t node_chunks{};
    uint64_t distance_chunks{};
    uint64_t revision{};
    uint64_t created{};
    uint64_t updated{};
  };
  static_assert(sizeof(Meta) == 56);

  // Original v1 graph metadata. Preserve unused slots during v1 appends.
  struct LegacyMeta {
    uint64_t counts[8]{};
    uint64_t chunk_size{};
    uint64_t graph_bytes{};
    uint64_t revision{};
    uint64_t created{};
    uint64_t updated{};
    uint64_t reserved[3]{};
  };
  static_assert(sizeof(LegacyMeta) == 128);

  std::string chunk_name(Kind kind, uint64_t seq) const;
  int load_meta(const Chunk::Pointer &segment);
  int write_meta();
  int allocate(const std::string &name, size_t bytes, Chunk::Pointer *chunk);

  IndexStreamer::Stats &stats_;
  Layout layout_;
  Meta meta_;
  LegacyMeta legacy_;
  IndexStorage::Pointer storage_;
  Chunk::Pointer meta_segment_;
  size_t limit_{};
  size_t page_size_{};
  bool dirty_{};
};

}  // namespace core
}  // namespace zvec
