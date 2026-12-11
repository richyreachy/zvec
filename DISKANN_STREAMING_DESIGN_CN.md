# 可写 DiskANN 索引设计

本文保留 v1 文件布局与功能总览。当前新建索引采用 v2 布局，分块、量化器与追加协议见[《可写 DiskANN 的存储、量化与流式写入》](DISKANN_STREAMING_STORAGE_DESIGN_CN.md)。

本文对应 `feat/diskann-streamer` 分支的 `9b04d8af`。启用 `streaming` 后，可从空图开始写入向量，第一条写入成功就能搜索，关闭重开后还能接着写。每条向量在索引中有两份表示：单层 Vamana 图中的 FP16/FP32 向量用于构图和最终打分，2-bit RaBitQ 导航码用于判断搜索时先走向哪个邻居。量化器使用固定零中心，因此第一条向量就能独立编码。

下文用两条文档行贯穿设计：**A 的行号是 0，B 的行号是 1，但 B 先写入**。从写入到查询，再到两个段合并，这个例子可以看出哪些编号会变化、哪些对应关系必须保留。

## 使用入口与生效范围

沿用 `DISKANN` 索引类型，通过字段参数选择格式。例如在 Python 中，`zvec.DiskAnnIndexParam(streaming=True, max_degree=32, list_size=64)` 可用作向量字段的索引参数。C++ Collection 使用 `DiskAnnIndexParams::set_streaming(true)`，Core 使用 `DiskAnnIndexParamBuilder::with_streaming()`，C API 提供 `zvec_index_params_set_diskann_streaming`。开关默认为假；Core 参数 JSON 和 Collection manifest 只在启用时写入该字段，因此历史配置继续选择静态 DiskANN。

| 配置 | 流式路径的行为 |
| --- | --- |
| 构建能力 | 需要同时启用 `DISKANN_SUPPORTED` 和 `RABITQ_SUPPORTED`，以便工厂创建 `DiskAnnMutableStreamer`。 |
| 字段与度量 | 稠密 FP32 或 FP16，维度 64–4095。支持平方 L2、内积和余弦。Collection 的 `quantize_type` 可选 `UNDEFINED` 或 `FP16`，图内的 RaBitQ 导航码由实现单独生成。 |
| 构图 | `max_degree` 取 1–256，控制节点最大出度。构建参数 `list_size` 取 1–2048，控制插入时的候选列表。越界会导致流式索引初始化失败。静态索引的 `pq_chunk_num` 不参与流式编码。 |
| 查询 | 查询参数另有 `list_size`，有效候选宽度为 `max(topk, list_size)`。支持过滤、距离阈值和随结果取回向量。DiskANN 查询接口拒绝 `group_by`。 |

**图 1　同一条向量从哪里进入流式图**

```mermaid
flowchart LR
    core["Core · Index::add"] -->|直接追加| diskann["可写 DiskANN 图"]
    collection["Collection · insert"] --> flat["活动内存块的 Flat 索引"]
    flat -->|optimize 合并时读取| merge["按目标字段构建或复用"]
    merge --> diskann
```

直接调用 Core 时，`DiskAnnIndex::open` 成功后空索引就能响应查询，`add` 写入 B 后即可在同一索引中搜到 B，`train()` 在已打开的索引上直接返回成功。通过 Collection 插入时，B 先进入活动内存块的 Flat 索引。配置中的 `streaming=True` 决定了优化合并时生成的目标图可以继续追加。[索引入口](src/core/interface/indexes/diskann_index.cc) · [Collection 写入段](src/db/index/segment/segment.cc)

## 图节点、文档行号与持久化布局

图边和导航码都按从 0 递增的内部节点号 `node` 寻址。调用者看到的是公开 ID 和 key。Core 底层的 `add_with_id_impl` 用传入的 32 位 ID 同时作为 key 和公开 ID；`add_impl` 接受独立的 64 位 key，并分配公开 ID。默认取 `id = node`，若该 ID 已被显式写入占用，则选择空闲 ID。在 Collection 中，这里的索引行号与用户传入的文档主键属于不同层次。

| 存储内容 | 用途与布局 |
| --- | --- |
| Vamana 图数据 | 保存图入口、邻接表、图中向量和 key 映射。图中向量用于构图、精确打分和按 key 或 ID 取回。 |
| `diskann.stream.v1.rabitq` | 序列化的量化器描述及其 CRC32C。重开时恢复编码配置，使新查询和新数据能与已有导航码配合使用。 |
| `diskann.stream.v1.codes.<页号>` | 每页预留 4096 条定长导航码。页号为 `node / 4096`，页内字节偏移为 `(node % 4096) * code_size`。实际码长取自量化器，包含编码所需的辅助数据。 |
| `diskann.stream.v1.ids.<页号>` | 仅在该页出现 `id != node` 时分配，记录两个 `uint32_t` 组成的 `(node, id)`。重开时据此恢复双向映射；没有覆盖记录的节点沿用自身编号。 |
| `diskann.stream.v1.published` | 一个 `uint32_t`，记录已完成追加的行数。重开时必须与图的文档数相等。 |

**图 2　按节点号读码，按文档行号返回结果**

```mermaid
flowchart LR
    b["先到的 B · 行 1"] --> n0["节点 0 · 保存 B 的向量"]
    a["后到的 A · 行 0"] --> n1["节点 1 · 保存 A 的向量"]
    n0 -->|按节点寻址| c0["codes.0 槽 0 · B 的导航码"]
    n1 -->|按节点寻址| c1["codes.0 槽 1 · A 的导航码"]
    n0 -.->|ID 页映射| r1["返回 B · 行 1"]
    n1 -.->|ID 页映射| r0["返回 A · 行 0"]
```

沿 B 所在的一行读图：B 先到，占据节点 0，因此它的向量和第 0 槽导航码配对。右边的虚线表示另一次查找：命中节点 0 时，ID 页中的 `(0, 1)` 把结果还原为文档行 1。另一条记录 `(1, 0)` 对 A 做同样的事。如果 A、B 按行号顺序到达，两条映射都可以省掉。[持久化、ID 映射与查询实现](src/core/algorithm/diskann/diskann_mutable_streamer.cc)

## 追加写入与失败边界

**图 3　追加 A 时，查询何时能看到第二个节点**

```mermaid
sequenceDiagram
    participant W as 写线程
    participant S as 可写 DiskANN
    participant P as 导航码与元数据
    participant G as Vamana 图
    W->>S: 追加 A（行 0），取得独占锁
    S->>P: 写入 A 的导航码（第 1 槽）
    S->>G: 插入节点 1，保存向量并维护邻接表
    S->>P: 记录节点 1 对应行 0
    S->>P: 已发布行数从 1 更新为 2
    S-->>W: 释放独占锁，追加成功
```

图中从上往下是同一次追加。即使 A 的导航码已经写好，另一个查询线程也要等写线程释放独占锁，才能读到 A 对应的向量、邻居和公开行号。下次打开文件时，系统再用发布行数核对图有几个节点。

1. 写线程取得该 streamer 的独占锁，校验打开状态、上下文、向量元数据、key 唯一性和文档数上限。编码前将输入转成 FP32 并检查所有分量是否有限；余弦导航对非零向量归一化，再用内积编码。
2. 生成导航码，确定节点号和公开 ID。按需向图的 chunk broker 申请编码页和 ID 页，准备图的距离存储，然后写入编码。辅助段与图共用容量记账，预算耗尽可返回 `IndexError_IndexFull`。
3. 调用 Vamana 的单条插入逻辑保存图中向量和 key，连接新节点并维护邻接表。随后写入需要的 ID 覆盖记录，最后更新 `published`。查询持共享锁，因而可以并发读，但需等本次写入释放独占锁后才能遍历图。

达到容量上限且图行数尚未增长时，已有行仍可查询，已分配的空尾页也允许在重开时保留。若图插入返回其他错误、图行数已在失败的插入中增长，或图写入后保存 ID、更新发布计数失败，streamer 会设置 `failed_`，拒绝后续追加、查询和刷盘。

`flush` 使用 Vamana 的 checkpoint 路径。重新打开时会校验量化器描述的大小与 CRC、编码长度、发布行数、编码页范围，以及 ID 映射的范围与唯一性。图行数和发布行数不符时返回 `IndexError_InvalidFormat`。发布计数用于发现不一致；这一层没有跨存储段的事务回滚。只读打开允许查询和取向量，拒绝追加；独立的 `dump` 接口返回 `IndexError_Unsupported`，以免导出缺少导航码的图。[流式写入与重开校验](src/core/algorithm/diskann/diskann_mutable_streamer.cc) · [Vamana 插入与刷盘](src/core/algorithm/vamana/vamana_streamer.cc)

## 查询如何得到最终分数

**图 4　一次带过滤条件的搜索，如何经过 B 找到 A**

```mermaid
flowchart TD
    q["查询向量编码一次"] --> b["从入口 B 开始 · 读取 B 的导航码"]
    b --> filter["过滤条件排除 B"]
    filter -->|继续读 B 的邻接表| a["发现邻居 A · 读取 A 的导航码"]
    a -->|近似距离进入候选集，随后展开| exact["A 通过过滤 · 读取 A 的图中向量"]
    exact -->|按字段度量计算，满足阈值| result["A 进入 top-k · 返回行 0 和精确分数"]
```

图中假设入口是 B，B 与 A 相邻，查询只允许返回 A。若在过滤 B 时就停止读它的邻接表，这条到达 A 的路会被截断。实现只跳过 B 的精确打分，仍沿边访问 A：导航码决定是否值得展开 A，A 的图中向量决定它最终以什么分数返回。

从图入口开始，对查询向量编码一次。每遇到一个新节点，先按节点号读取其 2-bit 导航码，计算近似距离。搜索保留至多 `max(topk, list_size)` 个最佳导航候选，优先展开其中尚未访问邻接表、近似距离最小的节点。这个宽度限制候选集合，实际访问节点数可以更大。

对每个展开的节点，先按 key 检查过滤条件。符合条件时读取图中保存的 FP16 或 FP32 向量，按字段度量计算距离，应用阈值并保留距离最小的 top-k。被过滤的节点仍会展开邻居，使搜索可以穿过它到达合格结果。返回分数来自图中向量的精确计算；召回仍取决于近似导航访问了哪些节点。普通搜索与暴力搜索都会把结果中的内部节点号转回公开 ID。[搜索与结果映射](src/core/algorithm/diskann/diskann_mutable_streamer.cc)

## 段合并与首图复用

给例子加一个尾段，其中只有文档 C（尾段内行号 0）。首段的物理节点依次存着 B、A，逻辑行顺序却是 A、B。重建时，合并器按 provider 的迭代顺序给保留行重新编号。流式 provider 在存在 ID 覆盖记录时按公开 ID 升序提供向量，保证对应的向量和其他列一起移动。

**图 5　相同的两个输入段，三种合并结果**

```mermaid
flowchart TD
    src["首段：行 0 为 A，行 1 为 B<br/>尾段：行 0 为 C"] --> choice{"对这两个段执行哪种合并？"}
    choice -->|无过滤，首段字段匹配| copy["复制首图，追加 C"]
    choice -->|过滤掉首段行 0| purge["新建图，按行序保留 B、C"]
    choice -->|修改最大出度| rebuild["按新出度重建 A、B、C"]
    copy --> kept["输出行 0、1、2 为 A、B、C<br/>保留首图中 B 对应节点 0 的映射"]
    purge --> compact["输出行 0、1 为 B、C"]
    rebuild --> fresh["输出行 0、1、2 为 A、B、C<br/>重新构建邻接关系"]
```

对照左右两条分支，用户按行取回的都是 A、B、C，只有左边省去了首段的重新连边。中间分支删掉 A 后，B 从行 1 移到输出行 0，C 接在行 1。段合并测试既逐行核对向量，也检查复制后的文件是否保留了首图的 ID 页。[段合并用例](tests/db/index/segment/segment_helper_test.cc)

| 段合并条件 | 处理方式 |
| --- | --- |
| 有输入、无过滤器、输出为流式 DiskANN，且首段的完整字段定义与输出相等 | 将首段索引文件复制到目标，以可写方式打开，保留其图、编码页和 ID 映射。其余段通过 reducer 逐行追加；尾段可以来自 Flat。 |
| 有过滤器，或首段字段定义不匹配（例如修改了 `max_degree`） | 新建目标，从所有输入段按逻辑行序读取向量，应用过滤并重新构图。过滤后保留的行获得连续的新行号。 |
| 首段满足条件但文件复制失败 | 回退到从全部输入重建。复制成功后，若打开或追加失败，则向调用方返回错误。 |

两条成功路径都在合并结束时刷盘。首图复用节省首段逐行编码与连边的工作，仍需复制首段文件，并为尾段逐行建边。[合并分支](src/db/index/segment/segment_helper.cc) · [provider 迭代实现](src/core/algorithm/vamana/vamana_index_provider.h)

## 已有测试与验证范围

| 测试入口 | 核对的行为 |
| --- | --- |
| [Core 流式索引测试](tests/core/interface/diskann_streaming_test.cc) | 覆盖 MMAP 与 BufferPool、FP16/FP32、追加即查、可写及只读重开、乱序与稀疏 ID、并发读写、容量不足和发布计数损坏。跨页用例先写 4128 行，重开并追加后，用 32 条独立查询对照暴力平方 L2 的 top-10，断言 Recall@10 ≥ 0.80。该数值是此用例的门槛。 |
| [段合并测试](tests/db/index/segment/segment_helper_test.cc) | 用乱序写入的首段和一个 Flat 尾段验证复用、删除过滤、修改出度三条路径。通过 ID 页是否保留区分复制与重建，再逐行取回向量检查对齐。 |
| [Collection 生命周期测试](tests/db/diskann_mobile_collection_test.cc) | `StreamingSchemaSurvivesOptimizeAndReopen` 连续两轮插入、刷盘、优化和重开，验证字段配置保留，并查询到该轮最后写入的文档。 |
