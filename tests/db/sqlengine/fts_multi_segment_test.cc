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
// limitations under the License

#include <algorithm>
#include <memory>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "db/common/file_helper.h"
#include "db/index/common/version_manager.h"
#include "db/index/segment/segment.h"
#include "db/sqlengine/sqlengine.h"
#include "zvec/db/doc.h"
#include "zvec/db/index_params.h"
#include "zvec/db/schema.h"
#include "zvec/db/type.h"

namespace zvec::sqlengine {

// The same corpus is queried as a single writable segment and as a sealed
// segment plus a writable tail. Per-document term frequencies and lengths
// vary, and the two segments have different document frequencies for "apple".
class FtsMultiSegmentTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    FileHelper::RemoveDirectory(root_path_);
    FileHelper::CreateDirectory(root_path_);

    build_schema();

    const std::vector<Entry> first{{"apple apple apple apple apple banana"},
                                   {"banana"},
                                   {"cherry"},
                                   {"date"},
                                   {"elderberry"}};
    const std::vector<Entry> tail{{"apple banana"},
                                  {"apple cherry banana banana"},
                                  {"apple date leaf"},
                                  {"apple elderberry tree grows here"}};

    auto seg0 = create_segment(root_path_ + "/seg0", "fts_ms_seg0");
    ASSERT_NE(seg0, nullptr);
    insert_docs(seg0, "s0_", first);
    ASSERT_TRUE(seg0->dump().ok());
    seg0->remove_writing_forward_block();

    auto seg1 = create_segment(root_path_ + "/seg1", "fts_ms_seg1");
    ASSERT_NE(seg1, nullptr);
    insert_docs(seg1, "s1_", tail);

    auto single = create_segment(root_path_ + "/single", "fts_ms_single");
    ASSERT_NE(single, nullptr);
    insert_docs(single, "s0_", first);
    insert_docs(single, "s1_", tail);
    single_segment_.push_back(single);
    segments_.push_back(seg0);
    segments_.push_back(seg1);

    engine_ = SQLEngine::create(std::make_shared<Profiler>());
  }

  static void TearDownTestSuite() {
    single_segment_.clear();
    segments_.clear();
    engine_.reset();
    schema_.reset();
    FileHelper::RemoveDirectory(root_path_);
  }

  Result<DocPtrList> fts_search(
      const std::string &query_string, int topk = 10,
      const std::vector<Segment::Ptr> &layout = segments_) {
    SearchQuery vq;
    vq.topk_ = topk;
    vq.target_.field_name_ = "content";
    FtsClause fts;
    fts.query_string_ = query_string;
    vq.target_.clause_ = fts;
    return engine_->execute(schema_, vq, layout);
  }

 private:
  static void build_schema() {
    auto fts_params = std::make_shared<FtsIndexParams>(
        "whitespace", std::vector<std::string>{"lowercase"}, "");
    schema_ = std::make_shared<CollectionSchema>(
        "fts_multi_segment_test",
        std::vector<FieldSchema::Ptr>{
            std::make_shared<FieldSchema>("content", DataType::STRING, false,
                                          fts_params),
            // Dummy vector field keeps the schema parity with the single-
            // segment FTS fixture so the analyzer/planner paths behave the
            // same.
            std::make_shared<FieldSchema>(
                "vec", DataType::VECTOR_FP32, 4, false,
                std::make_shared<FlatIndexParams>(MetricType::L2)),
        });
  }

 protected:
  static Segment::Ptr create_segment(const std::string &seg_path,
                                     const std::string &name) {
    FileHelper::CreateDirectory(seg_path);

    auto segment_meta = std::make_shared<SegmentMeta>();
    segment_meta->set_id(0);

    auto id_map = IDMap::CreateAndOpen(name, seg_path + "/id_map", true, false);
    auto delete_store = std::make_shared<DeleteStore>(name);

    Version v1;
    v1.set_schema(*schema_);
    std::string v_path = seg_path + "/manifest";
    FileHelper::CreateDirectory(v_path);
    auto vm = VersionManager::Create(v_path, v1);
    if (!vm.has_value()) {
      return nullptr;
    }

    BlockMeta mem_block;
    mem_block.id_ = 0;
    mem_block.type_ = BlockType::SCALAR;
    mem_block.min_doc_id_ = 0;
    mem_block.max_doc_id_ = 0;
    mem_block.doc_count_ = 0;
    segment_meta->set_writing_forward_block(mem_block);

    SegmentOptions options;
    options.read_only_ = false;
    options.enable_mmap_ = true;
    options.max_buffer_size_ = 256 * 1024;

    auto result = Segment::CreateAndOpen(seg_path, *schema_, 0, 0, id_map,
                                         delete_store, vm.value(), options);
    if (!result) {
      return nullptr;
    }
    return result.value();
  }

  struct Entry {
    std::string content;
  };

  static void insert_docs(const Segment::Ptr &segment,
                          const std::string &pk_prefix,
                          const std::vector<Entry> &entries) {
    for (size_t i = 0; i < entries.size(); ++i) {
      Doc doc;
      doc.set_pk(pk_prefix + std::to_string(i));
      doc.set_doc_id(i);
      doc.set<std::string>("content", entries[i].content);
      auto status = segment->insert(doc);
      ASSERT_TRUE(status.ok())
          << pk_prefix << i << " insert failed: " << status.c_str();
    }
  }

  static inline std::string root_path_ = "./fts_multi_segment_test_collection";
  static inline CollectionSchema::Ptr schema_;
  static inline std::vector<Segment::Ptr> segments_;
  static inline std::vector<Segment::Ptr> single_segment_;
  static inline SQLEngine::Ptr engine_;
};

// The merged stream from all segments must be strictly non-increasing in
// score. Without the global order_by, the writable tail's documents would
// appear before segments_[0]'s much higher-scoring s0_0, violating BM25 rank.
TEST_F(FtsMultiSegmentTest, ScoreDescendingAcrossSegments) {
  auto result = fts_search("apple");
  ASSERT_TRUE(result.has_value()) << result.error().c_str();

  // s0_0 + s1_0..s1_3 = 5 matches.
  ASSERT_EQ(result->size(), 5u);

  // With collection-wide IDF the five occurrences still rank s0_0 first.
  EXPECT_EQ((*result)[0]->pk(), "s0_0");
  EXPECT_GT((*result)[0]->score(), (*result)[1]->score());

  for (size_t i = 0; i + 1 < result->size(); ++i) {
    EXPECT_GE((*result)[i]->score(), (*result)[i + 1]->score())
        << "score not descending at rank " << i << ": " << (*result)[i]->pk()
        << "=" << (*result)[i]->score() << " vs " << (*result)[i + 1]->pk()
        << "=" << (*result)[i + 1]->score();
  }
}

// topk must cut against the globally-sorted stream. Without the fix the
// first batch surfaced from SegmentNode comes from segments_[1] (LIFO read),
// so topk=1 would silently drop the highest-scoring s0_0.
TEST_F(FtsMultiSegmentTest, TopkPicksGloballyHighestScore) {
  auto result = fts_search("apple", /*topk=*/1);
  ASSERT_TRUE(result.has_value()) << result.error().c_str();
  ASSERT_EQ(result->size(), 1u);
  EXPECT_EQ((*result)[0]->pk(), "s0_0");
}

// Sanity: a cross-segment OR query still returns the union of matches and
// stays descending across the segment boundary.
TEST_F(FtsMultiSegmentTest, CrossSegmentUnionDescending) {
  // All five apple documents match. The banana-only document also matches.
  auto result = fts_search("apple banana");
  ASSERT_TRUE(result.has_value()) << result.error().c_str();
  ASSERT_EQ(result->size(), 6u);
  for (size_t i = 0; i + 1 < result->size(); ++i) {
    EXPECT_GE((*result)[i]->score(), (*result)[i + 1]->score())
        << "score not descending at rank " << i;
  }
}

TEST_F(FtsMultiSegmentTest, ScoresAndTopkMatchSingleSegment) {
  for (const char *query :
       {"apple", "apple OR banana", "apple AND banana", "\"apple banana\"",
        "(apple AND banana) OR cherry"}) {
    SCOPED_TRACE(query);
    // Compare scores for every match and force competitive-score pruning
    // with small limits. The fixture has distinct scores at each cutoff.
    auto reference = fts_search(query, 10, single_segment_);
    ASSERT_TRUE(reference.has_value()) << reference.error().c_str();
    ASSERT_GE(reference->size(), 2u);
    for (int topk : {1, 2, 10}) {
      SCOPED_TRACE(topk);
      auto result = fts_search(query, topk);
      ASSERT_TRUE(result.has_value()) << result.error().c_str();
      ASSERT_EQ(result->size(), std::min<size_t>(topk, reference->size()));
      for (size_t i = 0; i < result->size(); ++i) {
        EXPECT_EQ((*result)[i]->pk(), (*reference)[i]->pk());
        EXPECT_FLOAT_EQ((*result)[i]->score(), (*reference)[i]->score())
            << (*reference)[i]->pk();
      }
    }
  }
}

TEST_F(FtsMultiSegmentTest, TopkKeepsBestDocumentInLaterPackedBlock) {
  auto sealed = create_segment(root_path_ + "/packed", "fts_ms_packed");
  auto tail = create_segment(root_path_ + "/tail", "fts_ms_tail");
  auto single = create_segment(root_path_ + "/whole", "fts_ms_whole");
  ASSERT_NE(sealed, nullptr);
  ASSERT_NE(tail, nullptr);
  ASSERT_NE(single, nullptr);

  // A packed posting block holds 128 documents. Both terms occur in the
  // entire sealed segment. The tail raises their collection-wide IDF, so
  // a block maximum calculated at seal time could prune the best document.
  std::vector<Entry> matches(128, {"red green"});
  matches.push_back({"red green red green red green"});
  const std::vector<Entry> others(64, {"blue"});
  insert_docs(sealed, "match_", matches);
  ASSERT_TRUE(sealed->dump().ok());
  sealed->remove_writing_forward_block();
  insert_docs(tail, "other_", others);
  insert_docs(single, "match_", matches);
  insert_docs(single, "other_", others);

  auto reference = fts_search("red OR green", 1, {single});
  auto split = fts_search("red OR green", 1, {sealed, tail});
  ASSERT_TRUE(reference.has_value()) << reference.error().c_str();
  ASSERT_TRUE(split.has_value()) << split.error().c_str();
  ASSERT_EQ(reference->size(), 1u);
  ASSERT_EQ(split->size(), 1u);
  ASSERT_EQ((*reference)[0]->pk(), "match_128");
  EXPECT_EQ((*split)[0]->pk(), (*reference)[0]->pk());
  EXPECT_FLOAT_EQ((*split)[0]->score(), (*reference)[0]->score());
}

}  // namespace zvec::sqlengine
