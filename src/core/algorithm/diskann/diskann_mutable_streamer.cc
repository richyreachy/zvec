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
#if RABITQ_SUPPORTED
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <set>
#include <shared_mutex>
#include <unordered_map>
#include <unordered_set>
#include <zvec/ailego/hash/crc32c.h>
#include <zvec/ailego/utility/float_helper.h>
#include "algorithm/hnsw_rabitq/rabitq_params.h"
#include "algorithm/vamana/vamana_streamer.h"
#include "turbo/quantizer/rabit_quantizer/rabit_quantizer.h"
#include "utility/index_stream_format.h"
#include "diskann_chunk_store.h"
#include "diskann_params.h"

namespace zvec {
namespace core {
namespace {
constexpr uint32_t kRowsPerPage = 4096;

struct IdOverride {
  uint32_t node;
  uint32_t id;
};
static_assert(sizeof(IdOverride) == 2 * sizeof(uint32_t));

struct StreamPage {
  Chunk::Pointer codes;
  Chunk::Pointer ids;
};
}  // namespace

// Distinct on-disk layout. The writable single-level Vamana graph owns the
// original records and reciprocal edges. Append-only code pages use the same
// dense internal ordinal as the graph; arbitrary external keys stay
// independent.
class DiskAnnMutableStreamer final : public VamanaStreamer {
 public:
  int init(const IndexMeta &meta, const ailego::Params &params) override {
    if (storage_) return IndexError_NoReady;
    dim_ = meta.dimension();
    params.get(PARAM_DISKANN_STREAM_DIMENSION, &dim_);
    if (meta.meta_type() != IndexMeta::MT_DENSE || dim_ < kMinRabitqDimSize ||
        dim_ > kMaxRabitqDimSize ||
        (meta.data_type() != IndexMeta::DataType::DT_FP16 &&
         meta.data_type() != IndexMeta::DataType::DT_FP32))
      return IndexError_Unsupported;
    cosine_ = meta.metric_name() == "Cosine";
    if (!cosine_ && meta.metric_name() != "SquaredEuclidean" &&
        meta.metric_name() != "InnerProduct")
      return IndexError_Unsupported;
    size_t raw = dim_ * meta.unit_size();
    if (meta.element_size() != raw &&
        !(cosine_ && meta.element_size() == raw + sizeof(float)))
      return IndexError_Mismatch;
    IndexMeta codec_meta(IndexMeta::DataType::DT_FP32, dim_);
    codec_meta.set_metric(cosine_ ? "InnerProduct" : meta.metric_name(), 0,
                          ailego::Params());
    ailego::Params options;
    options.set(PARAM_RABITQ_TOTAL_BITS, 2u);
    options.set(PARAM_RABITQ_FIXED_ZERO_CENTER, true);
    codec_ = std::make_unique<turbo::RabitQuantizer>();
    int ret = codec_->init(codec_meta, options);
    if (ret != 0) return ret;
    if (codec_->require_train()) return IndexError_Unsupported;
    code_size_ = codec_->quantized_datapoint_vector_length();
    auto graph_params = params;
    graph_params.set(PARAM_VAMANA_STREAMER_USE_ID_MAP, true);
    graph_params.set(PARAM_VAMANA_STREAMER_TWO_PASS_BUILD_ENABLE, false);
    return VamanaStreamer::init(meta, graph_params);
  }

  int open(IndexStorage::Pointer stg) override {
    return open(stg, false);
  }
  int open(IndexStorage::Pointer stg, bool read_only) override {
    if (!stg || storage_ || !codec_) return IndexError_NoReady;
    read_only = read_only || stg->name() == "MMapFileReadStorage" ||
                stg->name() == "FileReadStorage" ||
                stg->name() == "BufferReadStorage";
    const auto codec_name = DiskAnnChunkStore::segment_name("rabitq");
    const auto published_name = DiskAnnChunkStore::segment_name("published");
    auto metadata = stg->get(codec_name);
    const bool existing = metadata != nullptr;
    bool streaming = false;
    if (IndexStreamFormat::read(*stg, &streaming) != 0 ||
        streaming != existing ||
        existing != stg->has(DiskAnnChunkStore::segment_name("graph.meta")) ||
        existing != stg->has(DiskAnnChunkStore::segment_name("graph.header")) ||
        existing != stg->has(published_name))
      return IndexError_InvalidFormat;
    uint32_t published = 0;
    IndexStorage::Segment::Pointer publication;
    if (!metadata) {
      if (read_only || stg->has("IndexMeta") || !stg->get_all().empty())
        return IndexError_InvalidFormat;
      std::string blob;
      int ret = codec_->serialize(&blob);
      if (ret != 0) return ret;
      ret = IndexStreamFormat::write(*stg);
      if (ret != 0) return ret;
      if (stg->append(codec_name, blob.size()) != 0 ||
          !(metadata = stg->get(codec_name)) ||
          metadata->write(0, blob.data(), blob.size()) != blob.size() ||
          metadata->resize(blob.size()) != blob.size())
        return IndexError_WriteData;
      metadata->update_data_crc(
          ailego::Crc32c::Hash(blob.data(), blob.size(), 0));
      if (stg->append(published_name, sizeof(published)) != 0 ||
          !(publication = stg->get(published_name)) ||
          publication->write(0, &published, sizeof(published)) !=
              sizeof(published) ||
          publication->resize(sizeof(published)) != sizeof(published)) {
        return IndexError_WriteData;
      }
    } else {
      publication = stg->get(published_name);
      if (!publication || publication->data_size() != sizeof(published) ||
          publication->fetch(0, &published, sizeof(published)) !=
              sizeof(published)) {
        return IndexError_InvalidFormat;
      }
      // Only accept our fixed-center codec descriptor (bounded before
      // allocation).
      size_t n = metadata->data_size();
      if (!n || n > dim_ * 16 + 8192) return IndexError_InvalidFormat;
      std::string blob(n, '\0');
      if (metadata->fetch(0, blob.data(), n) != n ||
          ailego::Crc32c::Hash(blob.data(), n, 0) != metadata->data_crc() ||
          codec_->deserialize(blob.data(), blob.size()) != 0 ||
          codec_->require_train() ||
          codec_->quantized_datapoint_vector_length() != code_size_)
        return IndexError_InvalidFormat;
    }
    int ret = VamanaStreamer::open(stg);
    if (ret != 0) return ret;
    if (published != graph().doc_cnt()) {
      VamanaStreamer::close();
      return IndexError_InvalidFormat;
    }
    chunks_->account_auxiliary_chunk(stg->get(IndexStreamFormat::kSegment));
    chunks_->account_auxiliary_chunk(metadata);
    chunks_->account_auxiliary_chunk(publication);
    ret = load_pages(stg, published);
    if (ret != 0) {
      VamanaStreamer::close();
      return ret;
    }
    publication_ = std::move(publication);
    storage_ = std::move(stg);
    read_only_ = read_only;
    failed_ = false;
    return 0;
  }

  int flush(uint64_t cp) override {
    std::unique_lock<std::shared_mutex> lock(lock_);
    idle_.wait(lock, [this] { return pending_.empty(); });
    if (!storage_ || read_only_ || failed_) return IndexError_NoReady;
    return VamanaStreamer::flush(cp);
  }
  int close() override {
    std::unique_lock<std::shared_mutex> lock(lock_);
    idle_.wait(lock, [this] { return pending_.empty(); });
    if (!storage_) return IndexError_NoReady;
    int ret = VamanaStreamer::close();
    publication_.reset();
    pages_.clear();
    id_to_node_.clear();
    node_to_id_.clear();
    storage_.reset();
    chunks_.reset();
    return ret;
  }
  int cleanup() override {
    if (storage_) {
      int ret = close();
      if (ret != 0) return ret;
    }
    return VamanaStreamer::cleanup();
  }
  int dump(const IndexDumper::Pointer &) override {
    // A Vamana-only dump would silently omit the navigation codes.
    return IndexError_Unsupported;
  }

  int add_with_id_impl(uint32_t id, const void *v, const IndexQueryMeta &m,
                       ContextPointer &ctx) override {
    return append(id, v, m, ctx, &id);
  }
  int add_impl(uint64_t key, const void *v, const IndexQueryMeta &m,
               ContextPointer &ctx) override {
    return append(key, v, m, ctx, nullptr);
  }

  int search_impl(const void *q, const IndexQueryMeta &m,
                  ContextPointer &ctx) const override {
    return search_impl(q, m, 1, ctx);
  }
  int search_impl(const void *q, const IndexQueryMeta &m, uint32_t count,
                  ContextPointer &context) const override {
    std::shared_lock<std::shared_mutex> lock(lock_);
    auto *ctx = dynamic_cast<VamanaContext *>(context.get());
    if (!storage_ || failed_) return IndexError_NoReady;
    if (!ctx || ctx->magic() != graph_magic() || check_params(q, m) != 0)
      return IndexError_Mismatch;
    ctx->clear();
    ctx->resize_results(count);
    for (uint32_t i = 0; i < count; ++i) {
      int ret = search_one(
          static_cast<const char *>(q) + size_t(i) * m.element_size(), ctx, i);
      if (ret != 0) return ret;
    }
    return 0;
  }

  int search_candidates_impl(const void *q, const IndexQueryMeta &m,
                             std::vector<uint64_t> &keys, ContextPointer &ctx,
                             std::vector<float> *scores) const override {
    return IndexRunner::search_candidates_impl(q, m, keys, ctx, scores);
  }
  IndexProvider::Pointer create_provider() const override {
    std::shared_lock<std::shared_mutex> lock(lock_);
    idle_.wait(lock, [this] { return pending_.empty(); });
    if (!storage_ || failed_) return nullptr;
    if (id_to_node_.empty()) return VamanaStreamer::create_provider();

    // The reducer compacts surviving rows in iterator order. Concurrent
    // writers can allocate graph nodes in a different order from document IDs.
    const auto count = graph().doc_cnt();
    auto order = std::make_shared<std::vector<node_id_t>>();
    order->reserve(count);
    for (node_id_t id = 0; id < count; ++id) {
      const auto node = node_for_id(id);
      if (node != kInvalidNodeId) order->push_back(node);
    }
    if (order->size() < count) {
      const auto dense_size = order->size();
      for (const auto &[id, node] : id_to_node_) {
        if (id >= count) order->push_back(node);
      }
      std::sort(order->begin() + dense_size, order->end(),
                [this](node_id_t left, node_id_t right) {
                  return public_id(left) < public_id(right);
                });
    }
    return VamanaStreamer::create_provider(std::move(order));
  }
  int get_vector_by_id(uint32_t id,
                       IndexStorage::MemoryBlock &block) const override {
    std::shared_lock<std::shared_mutex> lock(lock_);
    if (!storage_ || failed_) return IndexError_NoReady;
    uint32_t node = node_for_id(id);
    return node == kInvalidNodeId || pending_.count(node)
               ? IndexError_NoExist
               : graph().get_vector(node, block);
  }
  const void *get_vector_by_id(uint32_t id) const override {
    std::shared_lock<std::shared_mutex> lock(lock_);
    if (!storage_ || failed_) return nullptr;
    uint32_t node = node_for_id(id);
    return node == kInvalidNodeId || pending_.count(node)
               ? nullptr
               : graph().get_vector(node);
  }
  int get_vector(uint64_t key,
                 IndexStorage::MemoryBlock &block) const override {
    std::shared_lock<std::shared_mutex> lock(lock_);
    if (!storage_ || failed_) return IndexError_NoReady;
    if (key == kInvalidKey || pending_.count(graph().get_id(key)))
      return IndexError_NoExist;
    return graph().get_vector_by_key(key, block);
  }
  int get_vector_by_key(uint64_t key,
                        IndexStorage::MemoryBlock &block) const override {
    return get_vector(key, block);
  }
  const void *get_vector(uint64_t key) const override {
    std::shared_lock<std::shared_mutex> lock(lock_);
    return storage_ && !failed_ && key != kInvalidKey &&
                   !pending_.count(graph().get_id(key))
               ? graph().get_vector_by_key(key)
               : nullptr;
  }
  ContextPointer create_context() const override {
    std::shared_lock<std::shared_mutex> lock(lock_);
    return storage_ && !failed_ ? VamanaStreamer::create_context() : nullptr;
  }
  int search_bf_impl(const void *q, const IndexQueryMeta &m, uint32_t count,
                     ContextPointer &ctx) const override {
    std::shared_lock<std::shared_mutex> lock(lock_);
    idle_.wait(lock, [this] { return pending_.empty(); });
    if (!storage_ || failed_) return IndexError_NoReady;
    return translate_results(VamanaStreamer::search_bf_impl(q, m, count, ctx),
                             count, ctx);
  }
  int search_bf_by_p_keys_impl(const void *q,
                               const std::vector<std::vector<uint64_t>> &keys,
                               const IndexQueryMeta &m, uint32_t count,
                               ContextPointer &ctx) const override {
    std::shared_lock<std::shared_mutex> lock(lock_);
    idle_.wait(lock, [this] { return pending_.empty(); });
    if (!storage_ || failed_) return IndexError_NoReady;
    return translate_results(
        VamanaStreamer::search_bf_by_p_keys_impl(q, keys, m, count, ctx), count,
        ctx);
  }

 private:
  VamanaChunkStore::Pointer create_chunk_store(
      IndexStreamer::Stats &stats) override {
    chunks_ = std::make_shared<DiskAnnChunkStore>(stats);
    return chunks_;
  }

  static std::string page_name(const char *kind, size_t page) {
    return DiskAnnChunkStore::segment_name(kind) + std::to_string(page);
  }

  // Graph edges and codes use dense ordinals. Only non-identity public IDs
  // need an on-disk entry. Old pages without an ID segment retain their IDs.
  int load_pages(const IndexStorage::Pointer &stg, uint32_t count) {
    pages_.clear();
    id_to_node_.clear();
    node_to_id_.clear();
    next_free_id_ = 0;
    for (size_t base = 0; base <= count; base += kRowsPerPage) {
      const size_t page = base / kRowsPerPage;
      StreamPage p{stg->get(page_name("codes.", page)),
                   stg->get(page_name("ids.", page))};
      // A quota failure can leave an empty page after the last published row.
      if (!p.codes && base == count && !p.ids) break;
      const size_t rows = std::min<size_t>(kRowsPerPage, count - base);
      if (!p.codes || p.codes->data_size() < rows * code_size_ ||
          p.codes->capacity() < kRowsPerPage * code_size_)
        return IndexError_InvalidFormat;
      chunks_->account_auxiliary_chunk(p.codes);
      if (p.ids) {
        chunks_->account_auxiliary_chunk(p.ids);
        const size_t bytes = p.ids->data_size();
        if (bytes % sizeof(IdOverride) || bytes > rows * sizeof(IdOverride))
          return IndexError_InvalidFormat;
        std::vector<IdOverride> entries(bytes / sizeof(IdOverride));
        if (bytes && p.ids->fetch(0, entries.data(), bytes) != bytes)
          return IndexError_ReadData;
        for (const auto &entry : entries) {
          if (entry.node < base || entry.node >= base + rows ||
              entry.id == entry.node ||
              !id_to_node_.emplace(entry.id, entry.node).second ||
              !node_to_id_.emplace(entry.node, entry.id).second)
            return IndexError_InvalidFormat;
        }
      }
      pages_.push_back(std::move(p));
    }
    for (const auto &entry : id_to_node_) {
      if (entry.first < count && !node_to_id_.count(entry.first))
        return IndexError_InvalidFormat;
    }
    return 0;
  }

  uint32_t node_for_id(uint32_t id) const {
    auto it = id_to_node_.find(id);
    if (it != id_to_node_.end()) return it->second;
    return id < graph().doc_cnt() && !node_to_id_.count(id) ? id
                                                            : kInvalidNodeId;
  }

  uint32_t public_id(uint32_t node) const {
    auto it = node_to_id_.find(node);
    return it == node_to_id_.end() ? node : it->second;
  }

  int translate_results(int ret, uint32_t count, ContextPointer &ctx) const {
    if (ret == 0 && !node_to_id_.empty()) {
      for (uint32_t i = 0; i < count; ++i)
        for (auto &doc : *ctx->mutable_result(i))
          doc.set_index(public_id(doc.index()));
    }
    return ret;
  }

  int append(uint64_t key, const void *v, const IndexQueryMeta &m,
             ContextPointer &ctx, const uint32_t *requested_id) {
    auto *context = dynamic_cast<VamanaContext *>(ctx.get());
    std::vector<char> code;
    {
      std::shared_lock<std::shared_mutex> read(lock_);
      if (!storage_ || read_only_ || failed_) return IndexError_NoReady;
      if (check_params(v, m) != 0 || !context ||
          context->magic() != graph_magic() || key == kInvalidKey)
        return IndexError_InvalidArgument;
      auto x = floats(v);
      if (x.empty()) return IndexError_InvalidArgument;
      code.resize(code_size_);
      codec_->quantize_data(x.data(), code.data());
    }

    // Reserve and initialize one row before any reverse edge can expose it.
    std::unique_lock<std::shared_mutex> lock(lock_);
    if (!storage_ || read_only_ || failed_ || context->magic() != graph_magic())
      return IndexError_NoReady;
    if (graph().get_id(key) != kInvalidNodeId) return IndexError_Exist;
    if (graph().doc_cnt() >= docs_hard_limit()) return IndexError_IndexFull;
    const uint32_t node = graph().doc_cnt();
    uint32_t id = requested_id ? *requested_id : node;
    if (node_for_id(id) != kInvalidNodeId) {
      if (requested_id) return IndexError_Exist;
      while (node_for_id(next_free_id_) != kInvalidNodeId) ++next_free_id_;
      id = next_free_id_;
    }
    const size_t page = node / kRowsPerPage;
    const size_t off = (node % kRowsPerPage) * code_size_;
    if (page == pages_.size()) pages_.emplace_back();
    auto &seg = pages_[page].codes;
    auto &ids = pages_[page].ids;
    if (!seg) {
      int ret = chunks_->alloc_auxiliary_chunk(page_name("codes.", page),
                                               kRowsPerPage * code_size_, &seg);
      if (ret != 0) return ret;
    }
    if (id != node && !ids) {
      int ret = chunks_->alloc_auxiliary_chunk(
          page_name("ids.", page), kRowsPerPage * sizeof(IdOverride), &ids);
      if (ret != 0) return ret;
    }
    int ret = graph().ensure_dist_storage();
    if (ret != 0) return ret;
    if (seg->write(off, code.data(), code_size_) != code_size_ ||
        seg->resize(off + code_size_) != off + code_size_)
      return IndexError_WriteData;
    node_id_t allocated;
    ret = graph().add_vector(key, v, &allocated);
    if (ret != 0) {
      failed_ = ret != IndexError_IndexFull || graph().doc_cnt() != node;
      return ret;
    }
    if (allocated != node) {
      failed_ = true;
      return IndexError_InvalidFormat;
    }
    if (node != id) {
      const IdOverride entry{node, id};
      const size_t offset = ids->data_size();
      if (ids->write(offset, &entry, sizeof(entry)) != sizeof(entry) ||
          ids->resize(offset + sizeof(entry)) != offset + sizeof(entry)) {
        failed_ = true;
        return IndexError_WriteData;
      }
      id_to_node_.emplace(id, node);
      node_to_id_.emplace(node, id);
    }
    // The entry point is installed under the directory lock. Later writers
    // can search and prune concurrently with each other and with graph reads.
    if (node == 0) {
      ret = link_node(node, context);
    } else {
      pending_.insert(node);
      lock.unlock();
      {
        std::shared_lock<std::shared_mutex> read(lock_);
        ret = failed_ ? IndexError_NoReady : link_node(node, context);
      }
      lock.lock();
      pending_.erase(node);
      if (pending_.empty()) idle_.notify_all();
    }
    if (ret != 0 || failed_) {
      failed_ = true;
      return ret != 0 ? ret : IndexError_NoReady;
    }
    record_insert();
    // A later writer can finish first. Never persist a count across a gap.
    const uint32_t count =
        pending_.empty() ? graph().doc_cnt() : *pending_.begin();
    if (publication_->write(0, &count, sizeof(count)) != sizeof(count)) {
      failed_ = true;
      return IndexError_WriteData;
    }
    return 0;
  }

  std::vector<float> floats(const void *data) const {
    std::vector<float> x(dim_);
    if (meta().data_type() == IndexMeta::DataType::DT_FP32)
      std::memcpy(x.data(), data, x.size() * sizeof(float));
    else
      std::copy_n(static_cast<const ailego::Float16 *>(data), dim_, x.begin());
    double norm = 0;
    for (float v : x) {
      if (!std::isfinite(v)) return {};
      norm += double(v) * v;
    }
    if (cosine_ && norm > 0) {
      double inv = 1 / std::sqrt(norm);
      for (auto &v : x) v = static_cast<float>(v * inv);
    }
    return x;
  }
  int search_one(const void *q, VamanaContext *ctx, uint32_t index) const {
    auto *out = ctx->mutable_result(index);
    out->clear();
    if (!graph().doc_cnt() || !ctx->topk()) return 0;
    // Keep the closest L navigation codes; rank expanded, eligible nodes by
    // their original vectors. A filtered node can still lead to a match.
    auto x = floats(q);
    if (x.empty()) return IndexError_InvalidArgument;
    std::vector<char> query(codec_->quantized_query_vector_length());
    codec_->quantize_query(x.data(), query.data());
    using Candidate = std::pair<float, uint32_t>;
    std::set<Candidate> best, frontier, results;
    std::unordered_set<uint32_t> seen;
    const size_t limit = std::max(ctx->topk(), ctx->ef());
    auto enqueue = [&](uint32_t id) -> int {
      if (id >= graph().doc_cnt()) return IndexError_InvalidFormat;
      if (!seen.insert(id).second) return 0;
      IndexStorage::MemoryBlock block;
      if (pages_[id / kRowsPerPage].codes->read(
              (id % kRowsPerPage) * code_size_, block, code_size_) !=
          code_size_)
        return IndexError_ReadData;
      float score = codec_->calc_distance_dp_query(block.data(), query.data());
      if (!std::isfinite(score)) return IndexError_InvalidFormat;
      Candidate candidate(score, id);
      if (best.size() == limit && candidate >= *best.rbegin()) return 0;
      best.insert(candidate);
      frontier.insert(candidate);
      if (best.size() > limit) {
        auto last = std::prev(best.end());
        frontier.erase(*last);
        best.erase(last);
      }
      return 0;
    };
    std::vector<node_id_t> neighbors;
    neighbors.reserve(graph().max_degree());
    int ret = enqueue(graph().entry_point());
    if (ret != 0) return ret;
    while (!frontier.empty()) {
      uint32_t id = frontier.begin()->second;
      frontier.erase(frontier.begin());
      auto key = graph().get_key(id);
      if (key == kInvalidKey) return IndexError_ReadData;
      if (!ctx->filter()(key)) {
        IndexStorage::MemoryBlock block;
        if (graph().get_vector(id, block) != 0) return IndexError_ReadData;
        float d = exact_graph_distance(q, block.data());
        if (d <= ctx->threshold()) {
          results.emplace(d, id);
          if (results.size() > ctx->topk())
            results.erase(std::prev(results.end()));
        }
      }
      {
        std::lock_guard<std::mutex> guard(neighbor_lock(id));
        auto row = graph().get_neighbors(id);
        if (!row.data || row.size() > graph().max_degree())
          return IndexError_ReadData;
        neighbors.clear();
        for (size_t i = 0; i < row.size(); ++i) neighbors.push_back(row[i]);
      }
      for (auto neighbor : neighbors) {
        ret = enqueue(neighbor);
        if (ret != 0) return ret;
      }
    }
    for (auto [d, id] : results) {
      auto key = graph().get_key(id);
      if (ctx->fetch_vector()) {
        IndexStorage::MemoryBlock b;
        if (graph().get_vector(id, b) != 0) return IndexError_ReadData;
        out->emplace_back(key, d, public_id(id), std::move(b));
      } else
        out->emplace_back(key, d, public_id(id));
    }
    return 0;
  }

  std::shared_ptr<DiskAnnChunkStore> chunks_;
  mutable std::shared_mutex lock_;
  // Direct lookups bypass graph traversal, so hide rows still being linked.
  std::set<node_id_t> pending_;
  mutable std::condition_variable_any idle_;
  IndexStorage::Pointer storage_;
  IndexStorage::Segment::Pointer publication_;
  std::unique_ptr<turbo::RabitQuantizer> codec_;
  std::vector<StreamPage> pages_;
  std::unordered_map<uint32_t, uint32_t> id_to_node_, node_to_id_;
  uint32_t next_free_id_{0};
  size_t code_size_{0};
  uint32_t dim_{0};
  bool cosine_{false}, read_only_{true}, failed_{false};
};
INDEX_FACTORY_REGISTER_STREAMER(DiskAnnMutableStreamer);
}  // namespace core
}  // namespace zvec
#endif
