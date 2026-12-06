# HISAT-RS

[English](README.md) · [Release 下载](https://github.com/AI4S-YB/hisat_rs/releases) · [验证与性能详情](docs/VALIDATION.md) · [GPL-3.0-or-later](LICENSE)

HISAT-RS 用 Rust 重写 HISAT2 的剪接比对和索引构建核心。从 FASTA 建立 HISAT2 格式索引，处理单端或双端 reads 并输出 SAM。比对和建库算法由 Rust 实现，命令包装和读数统计沿用 Perl 与 Python，原生依赖包括 zlib 和 mimalloc。

HISAT-RS 的 Rust 重写贡献者包括 [CJ-Chen](https://github.com/CJ-Chen)。 [作者名单](AUTHORS) · [GitHub 贡献者](https://github.com/AI4S-YB/hisat_rs/graphs/contributors)

**本仓库提供 2026 年 12 月 6 日的源码预览。** 已完成聚焦验证和独立安装验证。该版本的完整样本复验与正式性能结果将另行更新。已验收的阶段性交付版本为 11 月 24 日 R1。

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

发布工作流覆盖 Linux x86-64／ARM64、macOS Intel／Apple Silicon 和 Windows x64。各平台压缩包包含 Rust 比对和建库程序。它们可直接运行，Rust 比对程序直接读取 gzip FASTQ。每个平台分别检查自建索引、双端 gzip 比对的 SAM，以及输出到文件和 stdout 的两条路径。 [Release 下载](https://github.com/AI4S-YB/hisat_rs/releases) · [构建与验证矩阵](docs/RELEASING.md)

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
| **12 月 6 日源码预览** | 整菠萝线性与注释图 | 两组各八件索引均与 pristine C++ 原样一致。 |
| 12 月 6 日源码预览 | 线性双端 gzip，200 万对 | 400 万条主记录，完整无头 SAM、stdout 和 stderr 一致。 |
| 12 月 6 日源码预览 | 图索引比对，三个样本各 5 万对 | 三组完整无头 SAM、stdout 和 stderr 一致。 |
| 12 月 6 日源码预览 | repeat、回滚、有序多源 | 13 组共 182 件索引匹配，两项故障注入保留旧索引。定向试验核对了跨源有序性及临时剪接输出。 |
| 12 月 6 日安装预览 | 新解包路径的 100 对 FASTA 与 100 对 gzip FASTQ | 每组 13 件输出与 C++ 一致。随包源码与锁定依赖离线重建可逐字节复现两份 Rust ELF。 |
| **12 月 5 日冻结版** | 39 个完整菠萝样本 | 996,706,501 对 reads、1,993,413,002 条主记录、1,028,438,301,634 字节 SAM。39 份完整有序无头 SAM 和两路日志均匹配同机 C++。 |

## 同机性能

![12 月 5 日冻结版和原生 R1 相对同机 C++ 的八项耗时倍率](docs/linux-benchmark-2026-12-05.png)

12 月 5 日冻结版的整菠萝线性建库耗时中位数为 **194.480 秒**，原生 R1 为 **254.685 秒**，pristine C++ 为 **112.270 秒**。三项直入 core 的比对耗时比 C++ 多 **20.69%–28.87%**。正常 gzip 包装器写实际 XFS SAM 时，Rust 冻结版／原生 R1／C++ 分别为 **32.875／32.835／34.555 秒**。两种比对入口的输入输出边界不同，应按配置阅读。

八项在同一台 Linux 主机各做六轮交错计时，XFS 用例计入写入与关闭。目录中的 [CSV](docs/linux-benchmark-2026-12-05.csv) 提供 wall、CPU、RSS 和配对区间。这些成绩属于 **12 月 5 日冻结程序**。9 月 PGO 的芒果双参考 40/40 结果也单列于[历史核验](docs/VALIDATION.md#historical-records)，本次源码预览的正式计时另立结果。

已知边界包括原版四项 p8/DCV4 超时、默认建库诊断和带头 SAM 命令路径的差异、整豌豆注释图容量，以及原版比对和建库的完整参数覆盖。R1 的批准例外限定于 R1。

## 许可证

按 GPL v3 或更高版本发布。[NOTICE](NOTICE.md) 保留 HISAT2、Bowtie 2 和 Larsson–Sadakane 后缀排序的来源及版权，[依赖清单](docs/DEPENDENCIES.md) 列出 23 个锁定 crate 的许可。引用 HISAT2 请使用 Kim、Paggi、Park 等发表于 *Nature Biotechnology* 37, 907–915（2019）的论文。[DOI](https://doi.org/10.1038/s41587-019-0201-4)
