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
#include "vamana_chunk_store.h"
#include "algorithm/hnsw/hnsw_chunk.h"

namespace zvec {
namespace core {
namespace {

// Preserve the storage used by the standalone Vamana streamer.
class DefaultVamanaChunks final : public VamanaChunkStore {
 public:
  explicit DefaultVamanaChunks(IndexStreamer::Stats &stats) : broker_(stats) {}
  int open(IndexStorage::Pointer stg, uint32_t &size, bool crc) override {
    return broker_.open(std::move(stg), size, crc);
  }
  int flush(uint64_t cp) override {
    return broker_.flush(cp);
  }
  int close() override {
    return broker_.close();
  }
  size_t align_size(size_t size) const override {
    return broker_.align_size(size);
  }
  IndexStorage::Pointer storage() const override {
    return broker_.storage();
  }
  void set_max_chunks_size(size_t size) override {
    broker_.set_max_chunks_size(size);
  }
  bool dirty() const override {
    return broker_.dirty();
  }
  void mark_dirty() override {
    broker_.mark_dirty();
  }
  Chunk::Pointer get_chunk(Kind kind, uint64_t seq) const override {
    return broker_.get_chunk(type(kind), seq);
  }
  size_t get_chunk_cnt(Kind kind) const override {
    return broker_.get_chunk_cnt(type(kind));
  }
  std::pair<int, Chunk::Pointer> alloc_chunk(Kind kind, uint64_t seq,
                                             size_t size) override {
    return broker_.alloc_chunk(type(kind), seq, size);
  }

 private:
  static int type(Kind kind) {
    switch (kind) {
      case Kind::kHeader:
        return ChunkBroker::CHUNK_TYPE_HEADER;
      case Kind::kNodes:
        return ChunkBroker::CHUNK_TYPE_NODE;
      case Kind::kEdgeDistances:
        return ChunkBroker::CHUNK_TYPE_NEIGHBOR_DIST;
    }
    std::abort();
  }
  ChunkBroker broker_;
};
}  // namespace

VamanaChunkStore::Pointer VamanaChunkStore::create_default(
    IndexStreamer::Stats &stats) {
  return std::make_shared<DefaultVamanaChunks>(stats);
}

}  // namespace core
}  // namespace zvec
