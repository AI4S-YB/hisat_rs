# HISAT-RS

[English](README.md) · [Release 下载](https://github.com/AI4S-YB/hisat_rs/releases) · [验证与性能详情](docs/VALIDATION.md) · [GPL-3.0-or-later](LICENSE)

HISAT-RS 用 Rust 重写 HISAT2 的剪接比对和索引构建核心。从 FASTA 建立 HISAT2 格式索引，处理单端或双端 reads 并输出 SAM。比对和建库算法由 Rust 实现，命令包装和读数统计沿用 Perl 与 Python，原生依赖包括 zlib 和 mimalloc。

HISAT-RS 的 Rust 重写贡献者包括 [CJ-Chen](https://github.com/CJ-Chen)。 [作者名单](AUTHORS) · [GitHub 贡献者](https://github.com/AI4S-YB/hisat_rs/graphs/contributors)

**12 月 6 日冻结的 Linux x86-64 候选已完成全量样本复验和同机计时。** 39 个菠萝样本的输出全部与 pristine C++ 一致。按 1% 门槛，八项计时中有七项支持相对原生 R1 不退化。11 月 24 日 R1 仍为已验收的阶段性交付版本。 [验收结果与构建身份](docs/VALIDATION.md#linux-qualification-2026-12-06)

## 工作流程

```mermaid
flowchart LR
    Ref[参考 FASTA 与可选注释] --> Build[Rust 索引构建]
    Build --> Index[HISAT2 索引家族]
    Index --> Align[Rust 比对核心]
    Reads[单端或双端 FASTQ / FASTA] --> Wrapper[Perl 包装与解压]
    Wrapper --> Align
    Align --> SAM[可选保持输入顺序的 SAM]
    Align --> Summary[比对统计]
```

建库支持经过验证的线性、带注释图和 repeat 索引组合、小索引和大索引、大小端格式，先生成临时家族再安装。比对支持已知剪接位点、动态剪接位点和跨输入源有序输出。完整的参数和比对范围见[验证报告](docs/VALIDATION.md#support-boundaries)。

## 预编译预览

已发布的 `v0.1.0-preview.2` 覆盖 Linux x86-64／ARM64、macOS Intel／Apple Silicon 和 Windows x64。各平台压缩包包含可直接运行的 Rust 比对和建库程序，比对程序可直接读取 gzip FASTQ。这批程序采用 PGO 优化。五个平台均完成原生烟测，验证了自建索引和双端 gzip 比对的 SAM 文件及 stdout。 [预览版下载](https://github.com/AI4S-YB/hisat_rs/releases/tag/v0.1.0-preview.2) · [五平台验证](https://github.com/AI4S-YB/hisat_rs/actions/runs/47803941421)

Linux 或 macOS 解压后，以下命令从包目录中运行。

```sh
./bin/hisat2-build-rs --quiet -p 8 reference.fa reference
./bin/hisat2-rs -x reference -1 reads_1.fq.gz -2 reads_2.fq.gz \
  -p 8 --seed 0 --reorder -S aligned.sam
```

Windows 在包目录下打开 PowerShell 运行以下命令。

```powershell
.\bin\hisat2-build-rs.exe --quiet -p 8 reference.fa reference
.\bin\hisat2-rs.exe -x reference -1 reads_1.fq.gz -2 reads_2.fq.gz -p 8 --seed 0 --reorder -S aligned.sam
```

## Linux 构建与烟测

需要 Rust **1.94.1**、C 编译器、`pkg-config` 和 zlib 开发头文件。正常包装入口还需要具有 `FindBin` 和标准模块的 Perl、Python 3、gzip。使用 bzip2 输入时需安装 bzip2。当前预览实测于 Rocky Linux 9.6、x86-64、glibc 2.34。

```sh
git clone https://github.com/AI4S-YB/hisat_rs.git
cd hisat_rs
rustup toolchain install 1.94.1
cargo +1.94.1 build --locked --release -p hisat2-cli \
  --bin hisat2-rs --bin hisat2-build-rs
perl -MFindBin -e 1
python3 scripts/smoke.py
```

烟测生成一条 1,024 bp 的合成参考和两对 gzip FASTQ，验证八件 `.ht2` 及四条符合预期坐标和 CIGAR 的 SAM 记录。默认写入新建的 `demo/`，也可用 `--output` 指定新目录。

已有参考与双端 reads 时，直接调用 Rust 建库程序，通过正常包装入口处理压缩 reads。

```sh
./target/release/hisat2-build-rs --quiet -p 8 reference.fa reference
./hisat2-rs-wrapper -x reference -1 reads_1.fq.gz -2 reads_2.fq.gz \
  -p 8 --seed 0 --reorder -S aligned.sam
```

已知剪接位点可通过 `--known-splicesite-infile sites.ss` 提供。比较 SAM 正文原样字节时可加 `--no-head`。自定义 `CARGO_TARGET_DIR` 时，通过 `HISAT2_RS_CORE` 指定编出的核心程序绝对路径。烟测也可通过 `--build-dir` 指定。包装器的读写参数请使用可安全传入 shell 的文件路径，按示例预先建好索引。

## 数据核验结果

| 版本 | 数据或场景 | 核验结果 |
| --- | --- | --- |
| **12 月 6 日 Linux 冻结候选** | 39 个完整菠萝样本 | 996,706,501 对 reads、1,993,413,002 条主记录。39 份有序无头 SAM 共 1,028,438,301,634 字节，SAM、stdout 和 stderr 均匹配同机 C++。 |
| **12 月 6 日源码预览** | 整菠萝线性与注释图 | 两组各八件索引均与 pristine C++ 原样一致。 |
| 12 月 6 日源码预览 | 线性双端 gzip，200 万对 | 400 万条主记录，完整无头 SAM、stdout 和 stderr 一致。 |
| 12 月 6 日源码预览 | 图索引比对，三个样本各 5 万对 | 三组完整无头 SAM、stdout 和 stderr 一致。 |
| 12 月 6 日源码预览 | repeat、回滚、有序多源 | 13 组共 182 件索引匹配，两项故障注入保留旧索引。定向试验核对了跨源有序性及临时剪接输出。 |
| 12 月 6 日安装预览 | 新解包路径的 100 对 FASTA 与 100 对 gzip FASTQ | 每组 13 件输出与 C++ 一致。随包源码与锁定依赖离线重建可逐字节复现两份 Rust ELF。 |
| **12 月 5 日冻结版** | 39 个完整菠萝样本 | 996,706,501 对 reads、1,993,413,002 条主记录、1,028,438,301,634 字节 SAM。39 份完整有序无头 SAM 和两路日志均匹配同机 C++。 |

## 同机性能

### 12 月 6 日 Linux 正式计时

八项工作负载共 **180 次成功运行、144 次计分**。整菠萝线性建库的耗时中位数，候选、原生 R1 和 C++ 分别为 **200.015／253.635／113.135 秒**。三项直接调用比对核心的耗时比 C++ 多 **20.36%–28.46%**，两项 gzip 包装器用例的耗时比 C++ 少 **5.17%–5.78%**。整参考注释图建库在 1% 不退化门槛下证据不足。这些成绩归属本轮冻结的 Linux 验收程序。 [八项计时、方法与构建哈希](docs/VALIDATION.md#linux-qualification-2026-12-06)

### 12 月 5 日历史计时

![12 月 5 日冻结版和原生 R1 相对同机 C++ 的八项耗时倍率](docs/linux-benchmark-2026-12-05.png)

12 月 5 日冻结版的整菠萝线性建库耗时中位数为 **194.480 秒**，原生 R1 为 **254.685 秒**，pristine C++ 为 **112.270 秒**。三项直入 core 的比对耗时比 C++ 多 **20.69%–28.87%**。正常 gzip 包装器写实际 XFS SAM 时，Rust 冻结版／原生 R1／C++ 分别为 **32.875／32.835／34.555 秒**。两种比对入口的输入输出边界不同，应按配置阅读。

八项在同一台 Linux 主机各做六轮交错计时，XFS 用例计入写入与关闭。这些成绩属于 **12 月 5 日冻结程序**，可在 CSV 中查阅 wall、CPU、RSS 和配对区间。9 月 PGO 的芒果双参考 40/40 结果按当时版本归档。 [12 月 5 日 CSV](docs/linux-benchmark-2026-12-05.csv) · [历史核验](docs/VALIDATION.md#historical-records)

本轮完整 Cargo 工作区退出码为 101，记录 2,018 通过、2 失败、1 忽略。线性建库差分有四组同参数 C++ p8/DCV4 超时，另一条源码断言经测试修订后已独立通过。整豌豆注释图容量和完整参数覆盖仍待验证，默认建库诊断和带头 SAM 命令路径存在已知差异。R1 的批准例外限定于 R1。 [验证范围与门禁](docs/VALIDATION.md#linux-qualification-2026-12-06)

## 许可证

按 GPL v3 或更高版本发布。[NOTICE](NOTICE.md) 保留 HISAT2、Bowtie 2 和 Larsson–Sadakane 后缀排序的来源及版权，[依赖清单](docs/DEPENDENCIES.md) 列出 23 个锁定 crate 的许可。引用 HISAT2 请使用 Kim、Paggi、Park 等发表于 *Nature Biotechnology* 37, 907–915（2019）的论文。[DOI](https://doi.org/10.1038/s41587-019-0201-4)
