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

#include <rocksdb/write_batch.h>
#include "db/common/constants.h"
#include "posting/bitpacked_posting_list.h"
#include "fts_column_indexer.h"
#include "fts_utils.h"

namespace zvec::fts {

namespace {

std::string checkpoint_marker(uint64_t end, uint32_t source_id) {
  auto marker = encode_uint64_value(end);
  encode_uint32_big_endian(source_id, &marker);
  return marker;
}

// TF keys are ordered by term then big-endian row ID. Each output value
// covers exactly one term in one fixed row range. Older readers use the
// authoritative Roaring postings and the original TF and length tables.
Status pack_score_runs(RocksdbContext *ctx, rocksdb::ColumnFamilyHandle *tf_cf,
                       rocksdb::ColumnFamilyHandle *length_cf,
                       rocksdb::ColumnFamilyHandle *runs_cf,
                       const BM25Scorer &scorer, uint64_t begin, uint64_t end) {
  auto options = ctx->read_opts_;
  options.fill_cache = false;
  std::vector<uint32_t> lengths(end - begin, 1);
  std::unique_ptr<rocksdb::Iterator> it(
      ctx->db_->NewIterator(options, length_cf));
  for (it->SeekToFirst(); it->Valid(); it->Next()) {
    if (it->key().size() != sizeof(uint32_t) ||
        it->value().size() != sizeof(uint32_t))
      return Status::InternalError("Invalid FTS document length");
    uint32_t id;
    std::memcpy(&id, it->key().data(), sizeof(id));
    if (id >= begin && id < end)
      std::memcpy(&lengths[id - begin], it->value().data(), sizeof(uint32_t));
  }
  if (!it->status().ok()) return Status::InternalError(it->status().ToString());

  std::string current_term;
  uint32_t run_start = 0;
  std::vector<uint32_t> ids, freqs, doc_lengths;
  rocksdb::WriteBatch batch;
  // UINT32_MAX lies strictly above the last aligned run start.
  batch.DeleteRange(
      runs_cf, make_score_run_key(begin, ""),
      make_score_run_key(std::min<uint64_t>(end, UINT32_MAX), ""));
  auto write_batch = [&]() -> Status {
    auto s = ctx->db_->Write(ctx->write_opts_, &batch);
    batch.Clear();
    return s.ok() ? Status::OK() : Status::InternalError(s.ToString());
  };
  auto finish_run = [&]() -> Status {
    // Infrequent terms are cheap to score directly and need no duplicate data.
    if (ids.size() >= kMinScoreRunPostings) {
      auto packed = BitPackedPostingList::encode(ids.data(), freqs.data(),
                                                 doc_lengths.data(), ids.size(),
                                                 ids.size(), scorer);
      batch.Put(runs_cf, make_score_run_key(run_start, current_term), packed);
    }
    ids.clear();
    freqs.clear();
    doc_lengths.clear();
    if (batch.GetDataSize() >= (1U << 20)) return write_batch();
    return Status::OK();
  };
  it.reset(ctx->db_->NewIterator(options, tf_cf));
  for (it->SeekToFirst(); it->Valid();) {
    std::string term;
    uint32_t id, tf;
    if (!parse_doc_term_key(it->key().ToString(), &term, &id) ||
        it->value().size() != sizeof(tf))
      return Status::InternalError("Invalid FTS term frequency");
    if (id < begin) {
      it->Seek(make_doc_term_key(term, static_cast<uint32_t>(begin)));
      continue;
    }
    if (id < end) {
      const uint32_t start = id - id % kScoreRunRows;
      if (term != current_term || start != run_start) {
        auto s = finish_run();
        if (!s.ok()) return s;
        current_term = std::move(term);
        run_start = start;
      }
      std::memcpy(&tf, it->value().data(), sizeof(tf));
      ids.push_back(id);
      freqs.push_back(tf);
      doc_lengths.push_back(lengths[id - begin]);
    }
    it->Next();
  }
  if (!it->status().ok()) return Status::InternalError(it->status().ToString());
  auto s = finish_run();
  if (!s.ok()) return s;
  // The empty key is never a term/run key. Keep the publication marker in the
  // same CF as the runs so it cannot recover ahead of their writes.
  batch.Put(runs_cf, "", checkpoint_marker(end, tf_cf->GetID()));
  s = write_batch();
  if (!s.ok()) return s;
  auto persisted = ctx->db_->Flush(rocksdb::FlushOptions(), runs_cf);
  return persisted.ok() ? Status::OK()
                        : Status::InternalError(persisted.ToString());
}

}  // namespace

Status FtsColumnIndexer::checkpoint_scores(uint64_t row_count) {
  const uint64_t target = row_count - row_count % kScoreRunRows;
  uint64_t begin = score_run_end_.load();
  if (target <= begin || !term_freq_cf_.load()) return Status::OK();
  if (target > uint64_t{UINT32_MAX} + 1)
    return Status::InvalidArgument("FTS row range exceeds 32-bit IDs");
  if (!score_runs_cf_) {
    const auto name = field_name_ + kFtsScoreRunsSuffix;
    auto s = ctx_->create_cf(name);
    if (!s.ok()) return s;
    score_runs_cf_ = ctx_->get_cf(name);
  }
  while (begin < target) {
    // Bound scratch length storage to 1 MiB, including during an upgrade
    // of an existing index. Ordinary flushes only process newly closed runs.
    const auto end = std::min<uint64_t>(target, begin + 32ULL * kScoreRunRows);
    auto s = pack_score_runs(ctx_, term_freq_cf_.load(), doc_len_cf_.load(),
                             score_runs_cf_, *scorer_, begin, end);
    if (!s.ok()) return s;
    score_run_end_.store(end);
    begin = end;
  }
  return Status::OK();
}

Status FtsColumnIndexer::invalidate_scores(uint32_t doc_id) {
  // A replay or out-of-order write can change the length for every term in
  // this row. Retire the affected suffix before changing authoritative data.
  const uint64_t end = doc_id - doc_id % kScoreRunRows;
  auto s =
      ctx_->db_->Put(ctx_->write_opts_, score_runs_cf_, "",
                     checkpoint_marker(end, term_freq_cf_.load()->GetID()));
  if (s.ok()) s = ctx_->db_->Flush(rocksdb::FlushOptions(), score_runs_cf_);
  if (!s.ok()) return Status::InternalError(s.ToString());
  score_run_end_.store(end);
  return Status::OK();
}

}  // namespace zvec::fts
