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
#include <array>
#include <bitset>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <vector>
#include <ailego/internal/cpu_features.h>
#include <gtest/gtest.h>
#include <turbo/quantized_graph/quantized_graph_distance.h>
#include <turbo/quantized_graph/quantized_graph_kernels.h>

namespace zvec::turbo {

TEST(QuantizedGraphKernels, RouterDispatchMatchesScalar) {
  EXPECT_EQ(nullptr, QuantizedGraphKernels::select(0));
  EXPECT_EQ(nullptr, QuantizedGraphKernels::select(63));
  EXPECT_EQ(nullptr, QuantizedGraphKernels::select(16448));
  if (!quantized_graph_search_supported()) {
    EXPECT_EQ(nullptr, QuantizedGraphKernels::select(64));
    return;
  }

  std::mt19937 random(80);
  for (size_t stride : {64, 128, 384, 512, 768, 1024, 1088, 16384}) {
    SCOPED_TRACE(stride);
    const auto *kernels = QuantizedGraphKernels::select(stride);
    ASSERT_NE(nullptr, kernels);
    QuantizedGraphRouterCenters centers;
    centers.codes.resize(16 * stride);
    for (auto &code : centers.codes) code = static_cast<uint8_t>(random());
    std::vector<float> input(stride), mean(stride);
    for (size_t i = 0; i < stride; ++i) {
      mean[i] = int(random() % 32);
      input[i] = mean[i] + (int(random() % 255) - 127) * .5f;
    }
    input[0] = mean[0] + 63.5f;
    QuantizedGraphRouterQuery q;
    for (size_t projected : {stride, stride - 1, stride - 15}) {
      ASSERT_TRUE(kernels->prepare_router_query(input.data(), mean.data(),
                                                projected, stride, q));
      ASSERT_EQ(.5f, q.scale);
      ASSERT_EQ(stride, q.codes.size());
      int32_t sum = 0;
      for (size_t d = 0; d < stride; ++d) {
        int code = d < projected ? int((input[d] - mean[d]) * 2) : 0;
        ASSERT_EQ(code, q.codes[d]);
        sum += code;
      }
      ASSERT_EQ(sum, q.code_sum);
      for (size_t row = 0; row < 16; ++row) {
        centers.offset[row] = float(int(row) - 6) / 13;
        centers.scale[row] = float(row + 1) / 7;
        centers.mean_dot[row] = float(row) / 11;
      }
      for (const bool cosine : {false, true}) {
        for (size_t count : {1, 15, 16}) {
          std::array<float, 16> scores;
          kernels->score_router(centers, q, stride, count, 1.25f, cosine,
                                scores.data());
          for (size_t row = 0; row < 16; ++row) {
            if (row >= count) {
              ASSERT_EQ(std::numeric_limits<float>::infinity(), scores[row]);
              continue;
            }
            int32_t dot = 0;
            for (size_t d = 0; d < stride; ++d)
              dot += int32_t(centers.codes[row * stride + d]) * q.codes[d];
            const float residual = std::fma(centers.scale[row], float(dot),
                                            centers.offset[row] * sum);
            const float value =
                std::fma(q.scale * 1.25f * (cosine ? 1.f : -2.f), residual,
                         centers.mean_dot[row]);
            ASSERT_EQ(cosine ? -value : value, scores[row]);
          }
        }
      }
    }
    ASSERT_TRUE(kernels->prepare_router_query(mean.data(), mean.data(), stride,
                                              stride, q));
    EXPECT_EQ(0.f, q.scale);
    EXPECT_EQ(0, q.code_sum);
    for (size_t bad : {size_t{0}, stride - 2}) {
      input[bad] = std::numeric_limits<float>::quiet_NaN();
      EXPECT_FALSE(kernels->prepare_router_query(input.data(), mean.data(),
                                                 stride - 1, stride, q));
      input[bad] = mean[bad];
    }
  }
}


TEST(QuantizedGraphKernels, WideDotMatchesReferenceIncludingTails) {
  std::mt19937 random(72);
  std::vector<uint8_t> center(8193);
  std::vector<int16_t> query(8193);
  for (int trial = 0; trial < 3; ++trial) {
    for (size_t i = 0; i < center.size(); ++i) {
      center[i] = trial == 0 ? random() % 256 : 255;
      query[i] = trial == 0 ? int(random() % 65536) - 32768
                            : (trial == 1 ? 32767 : -32768);
    }
    int64_t reference = 0;
    for (size_t n = 0; n <= center.size(); ++n) {
      EXPECT_EQ(reference, QuantizedGraphKernels::center_dot(center.data(),
                                                             query.data(), n))
          << n;
      if (n < center.size()) reference += int64_t(center[n]) * query[n];
    }
  }
}

TEST(QuantizedGraphKernels, ScanWithoutAvx512LeavesOutputUntouched) {
  if (ailego::internal::CpuFeatures::static_flags_.AVX512F) GTEST_SKIP();

  constexpr size_t n = 128;
  std::array<uint8_t, n * 4> codes{}, lut{};
  std::array<float, 32> add{}, scale{}, distances;
  distances.fill(-1.f);
  EXPECT_FALSE(quantized_graph_scan(codes.data(), lut.data(), n, add.data(),
                                    scale.data(), 0, 1, 0, 0,
                                    distances.data()));
  for (float distance : distances) EXPECT_EQ(-1.f, distance);
}

#if RABITQ_SUPPORTED
TEST(QuantizedGraphKernels, FixedScanIntegerSumsAndUnalignedStorage) {
  if (!quantized_graph_search_supported()) GTEST_SKIP();
  std::mt19937 random(261109);
  std::array<float, 32> zero{}, one, expected, actual;
  one.fill(1);
  std::array<char, sizeof(one) + 3> packed;
  std::memcpy(packed.data() + 3, one.data(), sizeof(one));
  for (size_t n : {16, 64, 128, 256, 512, 768, 1024, 2048, 4096, 16384}) {
    std::vector<uint8_t> codes(n * 4 + 1), lut(n * 4 + 3);
    for (size_t trial = 0; trial < 64; ++trial) {
      SCOPED_TRACE(testing::Message() << n << ':' << trial);
      for (auto &x : codes) x = random();
      for (auto &x : lut) x = trial == 0 ? 255 : random();
      ASSERT_TRUE(quantized_graph_scan(codes.data() + 1, lut.data() + 3, n,
                                       zero.data(), one.data(), 0, 1, 0, 0,
                                       expected.data()));
      ASSERT_TRUE(QuantizedGraphFixedScanDispatch(
          codes.data() + 1, lut.data() + 3, n, zero.data(), packed.data() + 3,
          0, 1, 0, 0, actual.data()));
      EXPECT_EQ(0, std::memcmp(expected.data(), actual.data(), sizeof(actual)));
    }
  }
}

TEST(QuantizedGraphKernels, FixedScanScoresMatchScalarReference) {
  if (!quantized_graph_search_supported()) GTEST_SKIP();
  std::mt19937 random(261110);
  std::uniform_real_distribution<float> value(-10, 10);
  std::array<float, 32> zero{}, one, add, scale, sums, actual;
  one.fill(1);
  for (size_t n : {64, 128, 256, 512, 1024}) {
    std::vector<uint8_t> codes(n * 4), lut(n * 4);
    for (size_t trial = 0; trial < 128; ++trial) {
      SCOPED_TRACE(testing::Message() << n << ':' << trial);
      for (auto &x : codes) x = random();
      for (auto &x : lut) x = random();
      for (auto &x : add) x = value(random);
      for (auto &x : scale) x = value(random);
      ASSERT_TRUE(quantized_graph_scan(codes.data(), lut.data(), n, zero.data(),
                                       one.data(), 0, 1, 0, 0, sums.data()));
      ASSERT_TRUE(QuantizedGraphFixedScanDispatch(
          codes.data(), lut.data(), n, add.data(), scale.data(), .25f, .03f,
          -.75f, .125f, actual.data()));
      for (size_t j = 0; j < 32; ++j) {
        const double term = double(.03f) * sums[j];
        const double expected =
            double(scale[j]) * (term - .75 + .125) + double(add[j]) + .25;
        // Allow either fused or separate rounding, including cancellation.
        const double magnitude =
            std::abs(scale[j]) * (term + .75 + .125) + std::abs(add[j]) + .25;
        EXPECT_NEAR(expected, actual[j],
                    8 * std::numeric_limits<float>::epsilon() * magnitude);
      }
    }
  }
}
#endif

TEST(QuantizedGraphKernels, ScanAcceptsUnalignedPackedFactors) {
  std::mt19937 random(77);
  std::uniform_real_distribution<float> value(-10.f, 10.f);
  std::array<float, 32> add, scale, expected, actual;
  std::array<char, 32 * sizeof(float) + 3> packed_add, packed_scale;
  for (size_t n : {16, 64, 768, 1024, 2048, 4096}) {
    std::vector<uint8_t> codes(n * 4), lut(n * 4);
    for (int trial = 0; trial < 16; ++trial) {
      for (auto &x : codes) x = random();
      for (auto &x : lut) x = random();
      for (size_t j = 0; j < 32; ++j) {
        add[j] = value(random);
        scale[j] = value(random);
      }
      std::memcpy(packed_add.data() + 1, add.data(), sizeof(add));
      std::memcpy(packed_scale.data() + 3, scale.data(), sizeof(scale));
      if (!quantized_graph_scan(codes.data(), lut.data(), n, add.data(),
                                scale.data(), .25f, .03f, -.75f, .125f,
                                expected.data()))
        GTEST_SKIP();
      ASSERT_TRUE(quantized_graph_scan(
          codes.data(), lut.data(), n, packed_add.data() + 1,
          packed_scale.data() + 3, .25f, .03f, -.75f, .125f, actual.data()));
      EXPECT_EQ(0, std::memcmp(expected.data(), actual.data(), sizeof(actual)));
    }
  }
  actual.fill(17.f);
  for (size_t n : {0, 1, 15, 17}) {
    EXPECT_FALSE(quantized_graph_scan(nullptr, nullptr, n, nullptr, nullptr, 0,
                                      0, 0, 0, actual.data()));
    for (float x : actual) EXPECT_EQ(17.f, x);
  }
}

TEST(QuantizedGraphKernels, HadamardMatchesScalarRounding) {
  std::array<float, 64> probe{};
  if (!quantized_graph_hadamard(probe.data(), probe.size())) GTEST_SKIP();
  std::mt19937 random(75);
  std::uniform_real_distribution<float> value(-100, 100);
  for (size_t n = 16; n <= 4096; n *= 2) {
    for (int trial = 0; trial < 32; ++trial) {
      SCOPED_TRACE(testing::Message() << n << ":" << trial);
      std::vector<float> actual(n);
      for (float &x : actual) x = trial == 0 ? 0 : value(random);
      auto expected = actual;
      for (size_t stride = 1; stride < n; stride *= 2)
        for (size_t offset = 0; offset < n; offset += 2 * stride)
          for (size_t j = 0; j < stride; ++j) {
            const float a = expected[offset + j],
                        b = expected[offset + j + stride];
            expected[offset + j] = a + b;
            expected[offset + j + stride] = a - b;
          }
      ASSERT_TRUE(quantized_graph_hadamard(actual.data(), n));
      EXPECT_EQ(0,
                std::memcmp(actual.data(), expected.data(), n * sizeof(float)));
    }
  }
  std::array<float, 128> untouched;
  untouched.fill(17);
  for (size_t n : {0, 15, 48, 80}) {
    EXPECT_FALSE(quantized_graph_hadamard(untouched.data(), n));
    for (float x : untouched) EXPECT_EQ(17, x);
  }
}

TEST(QuantizedGraphKernels, PaleyTensorMatchesIndependentMatrix) {
  std::array<float, 768> probe{};
  if (!quantized_graph_hadamard768(probe.data())) GTEST_SKIP();
  // Independent tensor matrix: H12[i/64,j/64] * (-1)^popcount((i%64)&(j%64)).
  static constexpr int h[12][12] = {{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
                                    {1, -1, -1, 1, -1, -1, -1, 1, 1, 1, -1, 1},
                                    {1, 1, -1, -1, 1, -1, -1, -1, 1, 1, 1, -1},
                                    {1, -1, 1, -1, -1, 1, -1, -1, -1, 1, 1, 1},
                                    {1, 1, -1, 1, -1, -1, 1, -1, -1, -1, 1, 1},
                                    {1, 1, 1, -1, 1, -1, -1, 1, -1, -1, -1, 1},
                                    {1, 1, 1, 1, -1, 1, -1, -1, 1, -1, -1, -1},
                                    {1, -1, 1, 1, 1, -1, 1, -1, -1, 1, -1, -1},
                                    {1, -1, -1, 1, 1, 1, -1, 1, -1, -1, 1, -1},
                                    {1, -1, -1, -1, 1, 1, 1, -1, 1, -1, -1, 1},
                                    {1, 1, -1, -1, -1, 1, 1, 1, -1, 1, -1, -1},
                                    {1, -1, 1, -1, -1, -1, 1, 1, 1, -1, 1, -1}};
  for (size_t column = 0; column < 768; ++column) {
    probe.fill(0);
    probe[column] = 1;
    ASSERT_TRUE(quantized_graph_hadamard768(probe.data()));
    for (size_t row = 0; row < 768; ++row) {
      const int sign =
          std::bitset<6>((row % 64) & (column % 64)).count() % 2 ? -1 : 1;
      ASSERT_EQ(h[row / 64][column / 64] * sign, probe[row])
          << row << ":" << column;
    }
  }
  std::mt19937 random(76);
  std::uniform_real_distribution<float> value(-1, 1);
  for (int trial = 0; trial < 16; ++trial) {
    double magnitude = 0;
    for (float &x : probe) {
      x = value(random);
      magnitude += std::abs(double(x));
    }
    const auto input = probe;
    ASSERT_TRUE(quantized_graph_hadamard768(probe.data()));
    for (size_t row = 0; row < 768; ++row) {
      double expected = 0;
      for (size_t column = 0; column < 768; ++column) {
        const int sign =
            std::bitset<6>((row % 64) & (column % 64)).count() % 2 ? -1 : 1;
        expected += double(input[column]) * h[row / 64][column / 64] * sign;
      }
      EXPECT_NEAR(expected, probe[row],
                  64. * std::numeric_limits<float>::epsilon() * magnitude);
    }
  }
}
}  // namespace zvec::turbo
