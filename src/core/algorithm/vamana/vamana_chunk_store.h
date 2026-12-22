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

#include <zvec/core/framework/index_storage.h>
#include <zvec/core/framework/index_streamer.h>

namespace zvec {
namespace core {

using Chunk = IndexStorage::Segment;

// Storage contract used by the single-layer graph. Each index supplies its
// own allocator and persistent layout.
class VamanaChunkStore {
 public:
  using Pointer = std::shared_ptr<VamanaChunkStore>;
  enum class Kind { kHeader, kNodes, kEdgeDistances };
  virtual ~VamanaChunkStore() = default;
  virtual int open(IndexStorage::Pointer storage, uint32_t &chunk_size,
                   bool check_crc) = 0;
  virtual int flush(uint64_t checkpoint) = 0;
  virtual int close() = 0;
  virtual size_t align_size(size_t size) const = 0;
  virtual IndexStorage::Pointer storage() const = 0;
  virtual void set_max_chunks_size(size_t size) = 0;
  virtual Chunk::Pointer get_chunk(Kind kind, uint64_t seq) const = 0;
  virtual size_t get_chunk_cnt(Kind kind) const = 0;
  virtual std::pair<int, Chunk::Pointer> alloc_chunk(Kind kind, uint64_t seq,
                                                     size_t size) = 0;
  virtual bool dirty() const = 0;
  virtual void mark_dirty() = 0;

  static Pointer create_default(IndexStreamer::Stats &stats);
};

}  // namespace core
}  // namespace zvec
