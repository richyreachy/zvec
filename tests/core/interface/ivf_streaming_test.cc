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
#include <atomic>
#include <limits>
#include <random>
#include <thread>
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
  param->streaming = false;  // The file marker selects the reader.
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
  auto counts = storage->get(core::IVFChunks::kPublished);
  ASSERT_TRUE(counts);
  uint32_t bogus = core::IVFChunks::kCapacity + 1;
  ASSERT_EQ(sizeof(bogus), counts->write(0, &bogus, sizeof(bogus)));
  ASSERT_EQ(0, storage->flush());
  ASSERT_EQ(0, storage->close());
  auto reader = IndexFactory::CreateAndInitIndex(*param);
  EXPECT_NE(0, reader->open(path, {Storage::kMMAP, false, true}));
}

TEST_F(IVFStreaming, UnfilteredQueryReturnsTailKeyAcrossReopen) {
  auto index = IndexFactory::CreateAndInitIndex(*params());
  ASSERT_TRUE(index);
  build(index.get());
  // The document key differs from the posting's local ID.
  constexpr uint32_t key = kBase + 9000;
  ASSERT_EQ(0, index->add(row(kBase), key));
  auto query = IVFQueryParamBuilder().with_topk(1).with_nprobe(4).build();
  auto check_tail = [&] {
    SearchResult result;
    ASSERT_EQ(0, index->search(row(kBase), query, &result));
    ASSERT_EQ(1U, result.doc_list_.size());
    EXPECT_EQ(key, result.doc_list_.front().key());
  };
  check_tail();
  ASSERT_EQ(0, index->close());
  ASSERT_EQ(0, index->open(path, {Storage::kBufferPool, false, true}));
  check_tail();
  ASSERT_EQ(0, index->close());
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
  auto reader = IndexFactory::CreateAndInitIndex(*params());
  ASSERT_EQ(0, reader->open(path, {Storage::kMMAP, false, true}));
  EXPECT_FALSE(reader->has_streaming_format());
  check(reader.get(), 1, 1);
  ASSERT_EQ(0, reader->close());
  auto writable = IndexFactory::CreateAndInitIndex(*params());
  EXPECT_NE(0, writable->open(path, {Storage::kMMAP, false}));
}
TEST_F(IVFStreaming, ConcurrentAppendsAndFlushKeepPublishedRows) {
  auto index = IndexFactory::CreateAndInitIndex(*params());
  ASSERT_TRUE(index);
  build(index.get());
  constexpr uint32_t writers = 4, rows = 520;
  std::atomic<unsigned> ready{0};
  std::vector<std::thread> threads;
  for (uint32_t w = 0; w < writers; ++w) {
    threads.emplace_back([&, w] {
      ++ready;
      while (ready < writers) std::this_thread::yield();
      for (uint32_t i = w; i < rows; i += writers) {
        ASSERT_EQ(0, index->add(row(i % kBase), kBase + i));
        if (i % 64 == w) check(index.get(), kBase + i, i % kBase);
      }
    });
  }
  while (ready < writers) std::this_thread::yield();
  for (int i = 0; i < 4; ++i) EXPECT_EQ(0, index->flush());
  for (auto &thread : threads) thread.join();
  ASSERT_EQ(kBase + rows, index->get_doc_count());
  ASSERT_EQ(0, index->close());
  auto reader = IndexFactory::CreateAndInitIndex(*params());
  ASSERT_EQ(0, reader->open(path, {Storage::kMMAP, false, true}));
  ASSERT_EQ(kBase + rows, reader->get_doc_count());
  for (uint32_t i = 0; i < rows; i += 31)
    check(reader.get(), kBase + i, i % kBase);
  ASSERT_EQ(0, reader->close());
}

TEST_F(IVFStreaming, NeverDiscardAnUnversionedTail) {
  auto index = IndexFactory::CreateAndInitIndex(*params());
  ASSERT_TRUE(index);
  build(index.get());
  ASSERT_EQ(0, index->add(row(kBase), kBase));
  ASSERT_EQ(0, index->close());

  // Simulate a missing marker while preserving the complete base and tail.
  auto input = core::IndexFactory::CreateStorage("MMapFileReadStorage");
  auto output = core::IndexFactory::CreateStorage("MMapFileStorage");
  const std::string broken = path + ".unmarked";
  test_util::RemoveTestFiles(broken);
  ASSERT_EQ(0, input->init({}));
  ASSERT_EQ(0, output->init({}));
  ASSERT_EQ(0, input->open(path, false));
  ASSERT_EQ(0, output->open(broken, true));
  for (const auto &[name, segment] : input->get_all()) {
    if (name == "IndexStreamVersion" || output->has(name)) continue;
    ASSERT_EQ(0, output->append(name, segment->capacity()));
    std::string bytes(segment->data_size(), '\0');
    ASSERT_EQ(bytes.size(), segment->fetch(0, bytes.data(), bytes.size()));
    ASSERT_EQ(bytes.size(),
              output->get(name)->write(0, bytes.data(), bytes.size()));
  }
  ASSERT_EQ(0, input->close());
  ASSERT_EQ(0, output->close());
  auto param = params();
  param->streaming = false;
  auto reader = IndexFactory::CreateAndInitIndex(*param);
  EXPECT_NE(0, reader->open(broken, {Storage::kMMAP, false, true}));
  test_util::RemoveTestFiles(broken);
}

TEST_F(IVFStreaming, VersionIsRequiredBeforeFirstAppend) {
  auto param = params();
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_TRUE(index);
  build(index.get());
  EXPECT_TRUE(index->has_streaming_format());
  ASSERT_EQ(0, index->close());

  auto storage = core::IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(path, false));
  auto version = storage->get("IndexStreamVersion");
  ASSERT_TRUE(version);
  uint32_t value = 0;
  ASSERT_EQ(sizeof(value), version->data_size());
  ASSERT_EQ(sizeof(value), version->fetch(0, &value, sizeof(value)));
  EXPECT_EQ(1U, value);
  value = 99;
  ASSERT_EQ(sizeof(value), version->write(0, &value, sizeof(value)));
  version.reset();
  ASSERT_EQ(0, storage->flush());
  ASSERT_EQ(0, storage->close());
  for (bool streaming : {true, false}) {
    param->streaming = streaming;
    auto reader = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_TRUE(reader);
    EXPECT_NE(0, reader->open(
                     path, {StorageOptions::StorageType::kMMAP, false, true}));
  }
}

}  // namespace
}  // namespace zvec::core_interface
