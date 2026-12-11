# 可写 DiskANN 的存储、量化与流式写入

本文描述 `streaming=true` 的 DiskANN。新建索引采用 v2 文件布局。用一个例子贯穿三章：**B 是文档行 1，却比行 0 的 A 先写入**。第一章看 B 占用哪些字节，第二章看同一条向量为什么要存两种表示，第三章跟踪 A 追加时谁在写、查询何时能看到它。

## 第一章　一个索引文件里的 chunk

Collection 将一个向量索引块放在一个 `.proxima` 文件里。文件内部的段目录记录段名、数据位置、有效长度和剩余空间。DiskANN 在这个容器里分配 chunk：一个节点块容纳多条节点记录，一个导航码页容纳多条编码。段名中的编号从 0 开始。[文件命名](src/db/common/file_helper.h) · [段目录与扩容](src/core/framework/index_mapping.cc)

```mermaid
flowchart TD
    file["一个 .proxima 文件"] --> dir["段目录"]
    dir --> graphMeta["图头和分块元数据"]
    dir --> nodes["节点块 · 向量、key、邻居"]
    dir --> dist["边距离块 · 构图剪枝"]
    dir --> pages["导航码页和按需创建的 ID 页"]
    dir --> state["量化器描述和已发布行数"]
```

**图 1** 展示逻辑分组。Vamana 决定新节点应与谁连边，通过 `VamanaChunkStore` 请求图头、节点块和边距离块。流式 DiskANN 注入自己的 `DiskAnnChunkStore`，负责这些块的命名、分配、记账与刷盘，并为导航码和 ID 页提供相同的容量预算。独立 Vamana 使用原有存储后端。HNSW 有自己的分块实现。[图存储接口](src/core/algorithm/vamana/vamana_chunk_store.h) · [DiskANN 分块实现](src/core/algorithm/diskann/diskann_chunk_store.cc)

### v2 段目录

下表各名称均以 `diskann.stream.v2.` 开头。通用的 `IndexVersion` 和 `IndexMeta` 也保存在文件中。

| 段名后缀 | 保存的内容 | 何时使用 |
| --- | --- | --- |
| `graph.meta` | 56 字节，7 个 64 位字段依次为逻辑块大小、图块总容量、节点块数、边距离块数、修订号、创建时间、更新时间 | 重开时还原块大小、计数和预算。 |
| `graph.header` | Vamana 图头，含图入口、行数、节点记录大小、最大出度等 | 查询从入口开始；打开时检查向量记录大小与出度。 |
| `nodes.N` | 定长节点记录，每条保存图中向量、64 位 key、邻居数和邻居节点号槽位 | 插入时写向量、更新边，查询时遍历邻居并精确打分。 |
| `edge_distances.N` | 与节点块对应的邻居距离槽位 | 增量构图和维护邻接表时使用。 |
| `rabitq` | 带 CRC32C 的量化器描述 | 打开文件时恢复同一个编码器。 |
| `codes.P` | 最多 4096 条定长导航码 | 按内部节点号读取候选的近似距离计算所需数据。 |
| `ids.P` | 当页中 `node != id` 的记录，每条为两个 `uint32_t` | 乱序写入时保存公开 ID。按节点顺序写入时可以省掉整页。 |
| `published` | 一个 `uint32_t`，记录完成追加的行数 | 与重新打开的图行数核对。 |

以 **128 维 FP32、平方 L2、最大出度 32** 为例，一条节点记录占 **652 字节**。如果 B 目前只有 5 个邻居，遍历时读前 5 个槽位。以后修改 B 的邻居，仍可以在原记录内更新。

```text
nodes.0 中的节点 0（B）
| 向量 128 × 4 B | key 8 B | 邻居数 4 B | 32 个邻居节点号 × 4 B |
|      512 B     |   8 B   |    4 B     |         128 B         |
```

节点块按节点记录大小计算每块可容纳的节点数。导航码独立按 4096 行分页。节点 4097 的导航码在 `codes.1` 的第 1 槽，页内字节偏移等于一条码的长度。普通页和大页存储按各自的页大小分配容量，空间预算按预留容量计算。重开时先从 `graph.meta` 恢复图块容量，再计入量化器、发布计数和实际存在的编码页、ID 页。[节点布局与寻址](src/core/algorithm/vamana/vamana_streamer_entity.h) · [导航码页与 ID 页](src/core/algorithm/diskann/diskann_mutable_streamer.cc)

### 旧文件如何续写

打开文件时先检查量化器描述、图头和分块元数据是否属于同一版布局。v1 使用 `HnswT2S0` 存放 128 字节的旧分块元数据，`HnswT1S0` 是图头，`HnswT3S<N>` 和 `HnswT7S<N>` 是节点块和距离块。这些历史名称仅用于定位旧数据。DiskANN 自己解析 v1 计数，续写时沿用旧名称和元数据格式。新建文件直接使用 v2。识别到两种布局的图头或分块元数据混用时，打开返回格式错误。[格式识别与兼容读写](src/core/algorithm/diskann/diskann_chunk_store.cc)

## 第二章　同一条向量的两种表示

B 的图记录保存 FP32 或 FP16 向量，另有一条 2-bit RaBitQ 导航码。搜索要在多个邻居中挑选下一步走向谁时，先读导航码。某个节点真正展开、且通过过滤条件后，才读取图中向量计算最终分数。由此，**近似导航影响能找到谁，图中向量决定已找到候选的最终距离**。

```mermaid
flowchart LR
    b["输入 B"] --> raw["图中向量"]
    b --> fp["转成 FP32"]
    fp --> rotate["按度量预处理并旋转"]
    rotate --> code["生成 B 的 2-bit 导航码"]
    code --> walk["选择要展开的候选"]
    raw --> score["计算最终距离"]
    walk -->|展开且通过过滤| score
```

**图 2** 中编码分支使用固定零中心。只有一个中心，数据点不需要等待采样或聚类，第一条向量即可编码。余弦导航先将非零向量归一化，再用内积计算近似距离；平方 L2 和内积按各自的度量编码。零向量有专门的全零编码，非有限输入在写图前被拒绝。[流式索引初始化与输入转换](src/core/algorithm/diskann/diskann_mutable_streamer.cc) · [RaBitQ 编码实现](src/turbo/quantizer/rabit_quantizer/rabit_quantizer.cc)

**2 bit 指每个补齐维度上的编码位数。** 数据点先补齐维度到 64 的倍数，保存 1 位基础码和 1 位扩展码，两部分还带有距离计算需要的浮点系数。以 128 维为例，一条码共 **56 字节**：中心编号 4 字节，基础部分为 16 字节位码加 12 字节系数，扩展部分为 16 字节位码加 8 字节系数。因此一页 4096 条码的有效载荷上限是 **224 KiB**。实现向量化器取得实际码长，再计算页内偏移。[码长与数据点布局](src/turbo/quantizer/rabit_quantizer/rabit_quantizer.cc)

查询向量每次查询只编码一次，临时保存旋转后的查询和距离计算所需系数。在搜索途中，许多节点的持久化导航码都能与这份查询数据比较。量化器描述保存原始维度、补齐维度、扩展位数、中心与旋转器状态；重开后恢复同一套变换，新插入的 A 与已有 B 可以使用同一份查询编码。[编码器序列化与查询打分](src/turbo/quantizer/rabit_quantizer/rabit_quantizer.cc)

## 第三章　一次流式追加如何完成

B 先到，获得内部节点号 0，公开行号为 1。接下来写 A，输入行号为 0，图分配节点号 1。两条边、两个导航码槽都由**内部节点号**寻址。对外取回文档时，再把节点号还原成公开行号。

```mermaid
sequenceDiagram
    participant W as 写线程
    participant S as DiskANN streamer
    participant P as 编码页与 ID 页
    participant G as Vamana 图
    W->>S: 追加 A（行 0），取得独占锁
    S->>S: 校验输入并生成导航码，分配节点号 1
    S->>P: 写 codes.0 的第 1 槽
    S->>G: 写节点 1，连接邻居并更新相关旧节点的边
    S->>P: 保存映射（节点 1，行 0）
    S->>S: published 从 1 更新为 2
    S-->>W: 释放独占锁，返回成功
```

**图 3** 将“追加一行”拆成几次真实的写入。写线程先检查重复 key、文档数上限与容量，按需分配缺少的页和图块。图插入会维护已有节点的反向连接，所以一次追加也可能修改 B 的邻接表。读线程使用共享锁，可以彼此并发，但要等写线程释放独占锁后才能遍历这张图。Core 的 `add()` 成功返回后，新节点已可参与查询。[追加、发布与搜索锁](src/core/algorithm/diskann/diskann_mutable_streamer.cc) · [Vamana 连边流程](src/core/algorithm/vamana/vamana_streamer.cc)

| 所处阶段 | 结果与后续行为 |
| --- | --- |
| 写图前发现 key 重复、输入非法或文档数达到上限 | 追加失败，已有行继续可查。 |
| 申请新块超预算，图行数尚未增加 | 返回容量错误。已预留的尾页或边距离块可以保留，下次写入仍按原容量记账。 |
| 图已改变，但 ID 映射或发布计数写入失败 | 当前 streamer 进入失败状态，后续查询、追加和显式刷盘都会被拒绝。 |
| 关闭后重新打开 | 还原分块和编码器，检查发布行数、编码页与 ID 映射。检测到不一致时返回错误。 |

查询可见性和刷盘是两个时点。独占锁保证同一进程内的查询看不到一次追加的中间状态；`flush(checkpoint)` 刷新图头、分块元数据及底层存储。发布行数用于重开时发现不一致，当前实现没有跨段事务回滚。[刷盘路径](src/core/algorithm/diskann/diskann_chunk_store.cc) · [重开校验](src/core/algorithm/diskann/diskann_mutable_streamer.cc)

在 Collection 层，新写入的文档先进入活动段的 Flat 索引。执行 `optimize` 时，若无过滤且首段字段配置与输出相同，可复制首段的流式图并追加尾段。首段是 v1 时，复制件沿用 v1；需要过滤或修改出度等配置时，新建 v2 目标图，按公开行号迭代、过滤并重新编号。[段合并与复用条件](src/db/index/segment/segment_helper.cc)

## 验证入口

| 想验证什么 | 对应测试 |
| --- | --- |
| v2 实际段名、56 字节分块元数据、v1 追加后只读重开、混合布局被拒绝 | [NativeAndLegacyGraphLayouts](tests/core/interface/diskann_streaming_test.cc) |
| 编码页与图块共用配额、跨页与跨图块查询、读写并发、发布行数不匹配 | [DiskAnnStreaming](tests/core/interface/diskann_streaming_test.cc) |
| 固定中心编码、零向量及序列化 | [RaBitQ 量化器测试](tests/turbo/turbo_rabit_quantizer_test.cc) |
| 乱序 ID 下的首段复用、过滤重建、配置变更重建，以及 Collection 优化后重开 | [段合并测试](tests/db/index/segment/segment_helper_test.cc) · [Collection 生命周期测试](tests/db/diskann_mobile_collection_test.cc) |

在 macOS arm64 上，重构提交 `5c30acf1` 通过上述相关测试共 67 项。另用两个版本的二进制交叉打开同一文件：先用 `9b04d8af` 按相邻行号互换的顺序写入 4096 行，再用新版本追加 8 行，跨入第二个导航码页。最后用旧版本只读重开，核对总数为 4104，并对新旧节点抽样检查取回的向量字节和线性搜索结果。
