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

#include <algorithm>
#include <limits>
#include <random>
#include <gtest/gtest.h>
#include <zvec/core/interface/index_factory.h>
#include <zvec/core/interface/index_param_builders.h>
#include "algorithm/ivf/ivf_chunks.h"
#include "tests/test_util.h"

namespace zvec::core_interface {
namespace {
using Storage = StorageOptions::StorageType;
constexpr uint32_t kDim = 128;
constexpr uint32_t kBase = 128;

class IVFStreaming : public testing::Test {
 protected:
  std::string path = "ivf_streaming.index";
  std::vector<std::vector<float>> vectors;
  void SetUp() override {
    test_util::RemoveTestFiles(path);
    std::mt19937 gen(271);
    std::normal_distribution<float> normal;
    for (size_t i = 0; i < kBase + 2; ++i) {
      auto &v = vectors.emplace_back(kDim);
      for (auto &x : v) x = normal(gen);
    }
  }
  void TearDown() override {
    test_util::RemoveTestFiles(path);
  }

  IVFIndexParam::Pointer params(bool rabitq = false) const {
    auto builder = IVFIndexParamBuilder()
                       .with_dimension(kDim)
                       .with_metric_type(MetricType::kL2sq)
                       .with_data_type(DataType::DT_FP32)
                       .with_n_list(4)
                       .with_n_iters(3)
                       .with_streaming();
    if (rabitq) {
      RabitqQuantizerParam q(7);
      q.num_clusters = 4;
      q.niters = 3;
      builder.with_quantizer_param(q);
    }
    return builder.build();
  }

  VectorData row(size_t i) const {
    return VectorData{DenseVector{vectors[i].data()}};
  }
  void build(Index *index) {
    ASSERT_EQ(0, index->open(path, {Storage::kMMAP, true}));
    for (uint32_t i = 0; i < kBase; ++i) ASSERT_EQ(0, index->add(row(i), i));
    ASSERT_EQ(0, index->train());
    ASSERT_EQ(kBase, index->get_doc_count());
  }
  void check(Index *index, uint32_t key, size_t slot) const {
    auto query = IVFQueryParamBuilder().with_topk(3).with_nprobe(4).build();
    query->filter = std::make_shared<IndexFilter>();
    query->filter->set([key](uint64_t id) { return id != key; });
    SearchResult result;
    ASSERT_EQ(0, index->search(row(slot), query, &result));
    ASSERT_EQ(1u, result.doc_list_.size());
    EXPECT_EQ(key, result.doc_list_[0].key());
    EXPECT_TRUE(std::isfinite(result.doc_list_[0].score()));
  }
};

TEST_F(IVFStreaming, GrowReopenAndReuseContext) {
  auto param = params();
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_TRUE(index);
  build(index.get());
  check(index.get(), 1, 1);
  EXPECT_NE(0, index->add(row(1), 1));
  // Identical rows fill multiple chunks in one list and cross the BF cutoff.
  constexpr uint32_t n = 1025;
  for (uint32_t i = 0; i < n; ++i)
    ASSERT_EQ(0, index->add(row(kBase), kBase + n - i));
  check(index.get(), kBase + 1, kBase);
  EXPECT_EQ(kBase + n, index->get_doc_count());
  ASSERT_EQ(0, index->flush());
  ASSERT_EQ(0, index->close());
  for (bool read_only : {true, false}) {
    auto reader = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_EQ(0, reader->open(path, {Storage::kMMAP, false, read_only}));
    ASSERT_EQ(kBase + n, reader->get_doc_count());
    check(reader.get(), kBase + n, kBase);
    check(reader.get(), 2, 2);
    auto provider = reader->create_index_provider();
    auto it = provider->create_iterator();
    uint32_t rank = 0;
    while (it->is_valid()) {
      EXPECT_EQ(rank < kBase ? rank : rank + 1, it->key());
      ++rank;
      it->next();
    }
    EXPECT_EQ(kBase + n, rank);
    auto added = reader->add(row(kBase + 1), kBase);
    if (read_only)
      EXPECT_NE(0, added);
    else {
      ASSERT_EQ(0, added);
      check(reader.get(), kBase, kBase + 1);
      auto data = provider->get_vector(kBase);
      ASSERT_NE(nullptr, data);
      EXPECT_EQ(0,
                std::memcmp(data, vectors.back().data(), kDim * sizeof(float)));
    }
    ASSERT_EQ(0, reader->close());
  }
  auto buffered = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_EQ(0, buffered->open(path, {Storage::kBufferPool, false, true}));
  check(buffered.get(), kBase, kBase + 1);
  ASSERT_EQ(0, buffered->close());
}

#if RABITQ_SUPPORTED
TEST_F(IVFStreaming, RaBitQSinglePostingIsImmediatelyVisible) {
  auto param = params(true);
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_TRUE(index);
  build(index.get());
  ASSERT_EQ(0, index->add(row(kBase), kBase));
  check(index.get(), kBase, kBase);
  ASSERT_EQ(0, index->close());
  auto reader = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_EQ(0, reader->open(path, {Storage::kMMAP, false}));
  check(reader.get(), kBase, kBase);
  ASSERT_EQ(0, reader->add(row(kBase + 1), kBase + 1));
  check(reader.get(), kBase + 1, kBase + 1);
  ASSERT_EQ(0, reader->close());
}
#endif

TEST_F(IVFStreaming, QueryAndRejectCorruptDirectory) {
  auto param = params();
  auto restored = std::dynamic_pointer_cast<IVFIndexParam>(
      IndexFactory::DeserializeIndexParamFromJson(param->serialize_to_json()));
  ASSERT_TRUE(restored && restored->streaming);
  auto index = IndexFactory::CreateAndInitIndex(*restored);
  ASSERT_TRUE(index);
  build(index.get());
  ASSERT_EQ(0, index->add(row(kBase), kBase));
  EXPECT_NE(0, index->add(row(kBase), kBase));
  auto query = IVFQueryParamBuilder().with_topk(1).with_nprobe(4).build();
  SearchResult result;
  ASSERT_EQ(0, index->search(row(kBase), query, &result));
  ASSERT_EQ(1U, result.doc_list_.size());
  EXPECT_EQ(kBase, result.doc_list_.front().key());
  ASSERT_EQ(0, index->close());

  auto storage = core::IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_TRUE(storage);
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(path, false));
  auto counts = storage->get(core::IVFChunks::kDirectory);
  ASSERT_TRUE(counts);
  uint32_t bogus = core::IVFChunks::kCapacity + 1;
  ASSERT_EQ(sizeof(bogus), counts->write(0, &bogus, sizeof(bogus)));
  ASSERT_EQ(0, storage->flush());
  ASSERT_EQ(0, storage->close());
  auto reader = IndexFactory::CreateAndInitIndex(*param);
  EXPECT_NE(0, reader->open(path, {Storage::kMMAP, false, true}));
}

TEST_F(IVFStreaming, NonFiniteTailDoesNotChangePublishedCount) {
  auto index = IndexFactory::CreateAndInitIndex(*params());
  ASSERT_TRUE(index);
  build(index.get());
  vectors[kBase][0] = std::numeric_limits<float>::quiet_NaN();
  EXPECT_NE(0, index->add(row(kBase), kBase));
  EXPECT_EQ(kBase, index->get_doc_count());
  ASSERT_EQ(0, index->add(row(kBase + 1), kBase));
  check(index.get(), kBase, kBase + 1);
  ASSERT_EQ(0, index->close());
}

TEST_F(IVFStreaming, SealedFilesCannotBeAppended) {
  auto param = params();
  param->streaming = false;
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_TRUE(index);
  build(index.get());
  EXPECT_NE(0, index->add(row(kBase), kBase));
  ASSERT_EQ(0, index->close());
  auto writable = IndexFactory::CreateAndInitIndex(*params());
  EXPECT_NE(0, writable->open(path, {Storage::kMMAP, false}));
}
}  // namespace
}  // namespace zvec::core_interface
