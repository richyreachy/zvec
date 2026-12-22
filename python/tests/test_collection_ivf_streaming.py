# Copyright 2025-present the zvec project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np
import pytest
import zvec


@pytest.mark.parametrize("rabitq", [False, True])
def test_streaming_ivf_optimize_and_reopen(tmp_path, rabitq):
    path = str(tmp_path / "streaming_ivf")
    options = zvec.CollectionOption(read_only=False, enable_mmap=True)
    quantization = {}
    if rabitq:
        quantization = dict(
            quantize_type=zvec.QuantizeType.RABITQ,
            quantizer_param=zvec.QuantizerParam(total_bits=7, num_clusters=4),
        )
    param = zvec.IVFIndexParam(
        metric_type=zvec.MetricType.L2,
        n_list=8,
        n_iters=3,
        streaming=True,
        **quantization,
    )
    schema = zvec.CollectionSchema(
        name="streaming_ivf",
        vectors=[
            zvec.VectorSchema("v", zvec.DataType.VECTOR_FP32, dimension=128, index_param=param)
        ],
    )
    coll = zvec.create_and_open(path=path, schema=schema, option=options)
    vectors = np.random.default_rng(123).normal(size=(1500, 128)).astype("float32")
    try:
        for start, end in [(0, 1200), (1200, 1500)]:
            docs = [
                zvec.Doc(id=str(i), vectors={"v": vectors[i].tolist()})
                for i in range(start, end)
            ]
            for offset in range(0, len(docs), 512):
                assert all(s.ok() for s in coll.insert(docs[offset : offset + 512]))
            coll.optimize()
            coll.close()
            coll = zvec.open(path=path, option=options)
            assert coll.schema.vector("v").index_param.streaming
            assert coll.stats.doc_count == end
            assert coll.stats.index_completeness["v"] == 1
            for i in (0, end - 1):
                query = zvec.Query(
                    field_name="v",
                    vector=vectors[i].tolist(),
                    param=zvec.IVFQueryParam(nprobe=8),
                )
                assert coll.query(queries=query, topk=1)[0].id == str(i)
        # A deletion renumbers rows, so the next optimize must rebuild.
        coll.delete(ids=["0"])
        coll.optimize()
        coll.close()
        coll = zvec.open(path=path, option=options)
        assert coll.stats.doc_count == 1499
        assert not coll.fetch(ids=["0"])
        assert coll.query(queries=query, topk=1)[0].id == "1499"
    finally:
        coll.destroy()
