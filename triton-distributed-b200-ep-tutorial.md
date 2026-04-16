# Triton-distributed B200 / NCCL EP 接入教程

本文是一份面向后续工程开发的架构教程，配套图文件是：

```text
triton-distributed-architecture-b200-ep.drawio
```

阅读顺序建议按 draw.io 页面编号推进（共 14 页，其中第 14 页为本节点真实硬件拓扑详图）。本文不只是复述模块，而是把 Triton-distributed 的源码、论文中的重叠通信模型、B200/NVLink/NVSwitch 拓扑、NCCL Device API、Hybrid-EP 与 NCCL EP 风格的 dispatch/combine 接入路线串成一条可落地的开发路径。

## 0. 资料和源码地图

外部资料：

- Triton-distributed paper: <https://arxiv.org/pdf/2504.19442>
- Triton-distributed Low Latency All-to-All tutorial: <https://triton-distributed.readthedocs.io/en/latest/getting-started/tutorials/04-deepseek-infer-all2all.html>
- NVIDIA NVLink specifications: <https://www.nvidia.com/en-us/data-center/nvlink/>
- NVIDIA GB200 NVL72 overview: <https://www.nvidia.com/en-us/data-center/gb200-nvl72/>
- NCCL Device-Initiated Communication docs: <https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2292/user-guide/docs/usage/deviceapi.html>
- NCCL 2.28 Device API and CE collectives blog: <https://developer.nvidia.com/blog/fusing-communication-and-compute-with-new-device-api-and-copy-engine-collectives-in-nvidia-nccl-2-28/>
- Hybrid-EP NVIDIA technical blog: <https://developer.nvidia.com/blog/optimizing-communication-for-mixture-of-experts-training-with-hybrid-expert-parallel/>
- Wide Expert Parallelism on NVL72: <https://developer.nvidia.com/blog/scaling-large-moe-models-with-wide-expert-parallelism-on-nvl72-rack-scale-systems/>
- NCCL EP paper: <https://arxiv.org/abs/2603.13606>

本仓库核心入口：

- `python/triton_dist/jit.py`: `triton_dist.jit`、extern lib 注入、SHMEM module init。
- `python/triton_dist/language/distributed_ops.py`: `wait`、`consume_token`、`rank`、`num_ranks`、`symm_at`、`notify`。
- `python/triton_dist/language/simt_ops.py`: SIMT region、vector、extract/insert。
- `python/src/ir.cc`: Python C++ binding，`DistributedOpBuilder`。
- `include/TritonDistributed/Dialect/Distributed/IR/DistributedOps.td`: distributed dialect op 定义。
- `include/TritonDistributed/Dialect/SIMT/IR/SIMTOps.td`: SIMT dialect op 定义。
- `lib/Conversion/TritonDistributedToTritonGPU/TritonDistributedToTritonGPU.cpp`: TTIR 到 TTGIR 的扩展转换。
- `lib/Conversion/TritonDistributedToLLVM/NVIDIA/DistributedOpToLLVM.cpp`: NVIDIA/NVSHMEM lowering。
- `lib/Conversion/TritonDistributedToLLVM/AMD/DistributedOpToLLVM.cpp`: AMD/ROCSHMEM/MORI lowering。
- `python/triton_dist/utils.py`: distributed runtime、rank/world 初始化、SHMEM 初始化、symmetric tensor。
- `python/triton_dist/kernels/nvidia/allgather_gemm.py`: AG+GEMM。
- `python/triton_dist/kernels/nvidia/gemm_reduce_scatter.py`: GEMM+RS。
- `python/triton_dist/layers/nvidia/ep_a2a_layer.py`: EP all-to-all layer。
- `python/triton_dist/layers/nvidia/ep_a2a_fused_layer.py`: fused EP all-to-all。
- `python/triton_dist/function/nvidia/ep_moe_fused.py`: fused EP MoE autograd path。
- `python/triton_dist/mega_triton_kernel`: MegaKernel graph/task/scheduler/codegen。
- `python/triton_dist/tools/compile_aot.py`: AOT compile/link path。
- `python/little_kernel`: Python DSL 到 CUDA C++/inline PTX 的旁路系统。

## 0.5 硬件拓扑实战：HGX B200 x8 节点解剖

配套详细拓扑图见 draw.io 第 14 页 "HGX B200 x8 硬件拓扑详图"。

### 0.5.1 拓扑总览

本节点是一台搭载 HGX B200 x8 的 OEM 服务器：

- **CPU**: 2x Intel Xeon 6767P (Granite Rapids), 64C/128T per socket, 2.4GHz/3.6GHz
- **内存**: ~4 TiB DDR5, ~2 TiB/socket
- **GPU**: 8x NVIDIA B200 (Blackwell), 180GB HBM3e/card, 1000W TDP
- **GPU 互联**: NVLink 5 NV18 全互联 (NVSwitch on baseboard)
- **PCIe**: Gen5 x16 (32GT/s, ~64GB/s 双向)
- **RDMA NIC**: 8x ConnectX-7 400GbE (每 GPU 一个, PIX 直连)
- **IB NIC**: 1x ConnectX-7 4端口 InfiniBand HDR 100Gb
- **管理 NIC**: 1x ConnectX-6 Dx 双端口 100GbE (LACP bond)
- **Driver**: NVIDIA 580.105.08 / CUDA 13.0

架构特点是 **Rail-Optimized** 设计：每个 GPU 通过同一 PCIe Switch (PIX) 直连一个专属 400GbE NIC，保证 GPUDirect RDMA 走最短路径。

### 0.5.2 CPU 与 NUMA

```text
NUMA 0 (Socket 0)                          NUMA 1 (Socket 1)
├─ Xeon 6767P                               ├─ Xeon 6767P
├─ 64 Cores, 128 Threads                    ├─ 64 Cores, 128 Threads
├─ Cores: 0-63, 128-191                     ├─ Cores: 64-127, 192-255
├─ L3 Cache: 336 MB                         ├─ L3 Cache: 336 MB
├─ DDR5 ~2 TiB                              ├─ DDR5 ~2 TiB
├─ GPU0, GPU1, GPU2, GPU3                   ├─ GPU4, GPU5, GPU6, GPU7
├─ NIC0-3 (400GbE)                          ├─ NIC4-7 (400GbE)
├─ IB NIC (4端口)                            │
└─ 管理 NIC (CX-6 Dx)                       │
                                              │
          ←───── UPI Inter-Socket ─────→
```

NUMA 亲和性对通信性能的影响：

- **PIX** (同 PCIe Switch): GPU 和对应 NIC 之间, 最优路径
- **NODE** (同 NUMA, 不同 PCIe Bridge): 如 GPU0 和 IB NIC
- **SYS** (跨 NUMA): 如 GPU0 访问 NIC4, 需跨 UPI, 延迟最高

对 Triton-distributed 的影响：如果 rank 绑定在 NUMA 1 的 GPU 上，但 NVSHMEM bootstrap 走的是 NUMA 0 的管理网卡，host 侧初始化会有轻微跨 NUMA 开销（通常不影响 device 侧通信性能）。

### 0.5.3 GPU 与 NVLink/NVSwitch

8 张 B200 GPU 通过 NVSwitch 实现 NV18 全互联：

```text
        GPU0  GPU1  GPU2  GPU3  GPU4  GPU5  GPU6  GPU7
GPU0     X    NV18  NV18  NV18  NV18  NV18  NV18  NV18
GPU1   NV18    X    NV18  NV18  NV18  NV18  NV18  NV18
GPU2   NV18  NV18    X    NV18  NV18  NV18  NV18  NV18
...    (每对 GPU 间均为 NV18, 全互联)
```

关键数据点：

- NV18 = 每对 GPU 间 18 条 NVLink 5 链路
- 单向带宽估算: ~900 GB/s per GPU pair
- NVSwitch 集成在 HGX baseboard 上, `lspci | grep -i nvswitch` 不可见
- 所有 8 GPU 等距访问, 无需区分 "近端" 和 "远端"

验证命令：

```bash
nvidia-smi topo -m                    # 查看完整拓扑矩阵
nvidia-smi nvlink --status            # 查看 NVLink 链路状态
# P2P 可用性验证 (在 Python 中)
import torch
for i in range(8):
    for j in range(8):
        if i != j:
            assert torch.cuda.can_access_peer(i, j)
```

### 0.5.4 前向网卡与后向网卡：为什么 GPU 服务器需要多套网络

#### 前向/后向的由来

GPU 集群的网络架构与传统服务器有本质区别。传统服务器通常只有一套网络，而 GPU 训练/推理集群采用 **多平面分离** 设计，原因是不同类型的网络流量有完全不同的特性需求：

```text
┌─────────────────────────────────────────────────────────────┐
│                      GPU 集群网络分层                          │
├──────────────┬──────────────┬──────────────┬────────────────┤
│  后向网卡      │  后向网卡      │  前向网卡      │  带外管理        │
│  (Backend)   │  (Backend)   │  (Frontend)  │  (OOB/BMC)     │
│  GPU 互联     │  IB Fabric   │  管理/存储     │  硬件管理        │
├──────────────┼──────────────┼──────────────┼────────────────┤
│ 方向: 东西向   │ 方向: 东西向   │ 方向: 南北向   │ 方向: 独立       │
│ 协议: RoCEv2  │ 协议: IB NDR  │ 协议: TCP/IP  │ 协议: IPMI/     │
│      /IB     │              │              │  Redfish       │
│ 带宽: 400Gb   │ 带宽: 100Gb   │ 带宽: 100Gb   │ 带宽: 1Gb       │
│ 延迟: <5μs   │ 延迟: <5μs   │ 延迟: ~ms     │ 延迟: 不敏感     │
│ 流控: PFC+ECN │ 流控: 信用    │ 流控: TCP     │ 流控: 无         │
│ MTU: 9000    │ MTU: 4096    │ MTU: 9000    │ MTU: 1500      │
│ 用途: 梯度同步 │ 用途: 多节点   │ 用途: SSH/    │ 用途: 远程开关机  │
│  AllReduce   │  跨机通信     │  checkpoint  │  固件升级        │
│  AllToAll    │              │  推理服务     │  健康监控        │
│  GPUDirect   │              │  数据加载     │                │
└──────────────┴──────────────┴──────────────┴────────────────┘
```

**"前向"和"后向"不是指物理面板位置，而是指网络流量方向：**

- **后向网卡 (Backend NIC)** — 东西向 (East-West) 流量：GPU 节点之间的高速数据交换。流量特征是"大象流"（AllReduce 梯度同步可达数百 MB/次）和"微突发"（MoE AllToAll 是 KB 级小包高频）。需要 RDMA 无损网络、微秒级延迟、GPUDirect 零拷贝。
- **前向网卡 (Frontend NIC)** — 南北向 (North-South) 流量：集群与外部世界的交互。包括管理 SSH、checkpoint 存储读写、推理服务请求接入、数据集加载等。对延迟要求相对宽松，走标准 TCP/IP 协议栈。

#### 为什么必须分离

| 维度 | 后向网卡 | 前向网卡 |
|------|---------|---------|
| 流量模式 | 突发、高密度、多对多 | 稳定、请求-响应 |
| 丢包容忍 | 零容忍 (RDMA 要求无损) | 可容忍 (TCP 重传) |
| CPU 开销 | 极低 (<2%, GPUDirect RDMA bypass) | 正常 (内核协议栈) |
| 延迟要求 | 微秒级 (3-5 μs) | 毫秒级可接受 |
| 网络配置 | PFC + ECN 无损、DSCP 优先级 | 标准以太网 |
| 安全域 | 集群内部、信任域 | 可能暴露外部 |

如果混用同一网络：AllReduce 的大象流会阻塞管理 SSH；PFC 反压可能导致管理流量饿死；GPUDirect RDMA 的无损要求与普通 TCP 流量冲突。

#### 在大模型训练中的作用

**训练阶段：**
```text
后向网卡承载:
  1. 数据并行 (DP): AllReduce 梯度同步, 数百 MB/step
  2. 张量并行 (TP): AllReduce/AllGather, 节点内 NVLink 优先, 跨节点走后向 NIC
  3. 流水线并行 (PP): 跨阶段激活值传输, 点对点
  4. 专家并行 (EP): AllToAll dispatch/combine, 动态路由, 微突发

前向网卡承载:
  1. 训练数据加载: 从分布式存储读取数据集
  2. Checkpoint 保存/恢复: 定期写入模型权重到远端存储
  3. 指标上报: 训练 loss/throughput 发送到监控系统
  4. 集群调度: 与 Slurm/Kubernetes 控制面通信
```

**推理阶段：**
```text
后向网卡承载:
  1. TP 推理: 跨 GPU AllReduce (如果模型跨多卡)
  2. EP 推理: MoE token dispatch/combine (低延迟 LL 模式)
  3. Prefill 阶段: 大 batch AllToAll (高吞吐 HT 模式)
  4. KV Cache 传输: disaggregated serving 中 prefill->decode 传递

前向网卡承载:
  1. 推理请求接入: 接收用户 prompt, 返回生成结果
  2. 模型加载: 从存储加载模型权重
  3. 健康检查: 负载均衡器的 health probe
```

#### GPUDirect RDMA：后向网卡的核心优势

传统路径 (无 GPUDirect):
```text
GPU HBM -> PCIe -> CPU 内存 -> 内核协议栈 -> NIC -> 网络
延迟: ~25 μs, CPU 占用: 15-25%, 带宽利用率: ~38%
```

GPUDirect RDMA 路径 (后向网卡 PIX 直连):
```text
GPU HBM -> PCIe Switch -> NIC -> 网络 (bypass CPU 和内核)
延迟: ~3 μs, CPU 占用: <2%, 带宽利用率: ~92%
```

这就是为什么本节点每个 GPU 都有一个 PIX 直连的专属 NIC——保证 RDMA 数据不经过 CPU，走最短 PCIe 路径。

#### NVIDIA DGX B200 官方参考设计

NVIDIA DGX B200 的官方网卡配置（与本节点 OEM 设计对比）：

| 位置 | DGX B200 官方 | 本节点 (OEM HGX B200) |
|------|-------------|----------------------|
| 计算网卡 (后向) | 4x OSFP -> 8x CX-7 单口 (IB/ETH 400Gb) | 8x CX-7 单口 (ETH 400Gb) |
| 存储/管理网卡 (前向) | 2x BlueField-3 DPU 双口 (ETH+IB 400Gb) | 1x CX-6 Dx 双口 (ETH 100Gb) LACP bond |
| IB 互联 (后向) | 含在计算网卡中 | 1x CX-7 四端口 (IB HDR 100Gb) |
| BMC (带外) | 1x 1GbE RJ45 | (未确认) |

DGX B200 使用 NVSwitch (2x 5th gen, 14.4 TB/s 聚合带宽) 实现节点内 GPU 互联，与本节点一致。

#### 谁决定使用前向还是后向网卡？——四层选路决策链

用户并不直接"选择"使用前向还是后向网卡。选路由四个层级逐级决定：

**第 1 层：硬件 / OEM 设计 (出厂固定)**

PCIe 拓扑决定了哪些 NIC 能做 GPUDirect RDMA。GPU_i 和 NIC_i 被设计在同一 PCIe Switch 下 (PIX 直连)——这些 NIC 天然就是后向网卡。管理 NIC (CX-6 Dx) 接在 CPU 直连 PCIe 上，不在任何 GPU 的 PCIe Switch 下——天然就是前向网卡。

```text
PCIe Switch 0            CPU Root Complex
┌──────────────┐         ┌──────────────────┐
│ GPU0 ←PIX→ NIC0 │       │ CX-6 Dx (eth2/eth3) │
│ (17:00) (18:00) │       │ (4C:00.0 / 4C:00.1)  │
└──────────────┘         └──────────────────┘
      ↓                           ↓
 后向: GPUDirect RDMA         前向: TCP/IP 协议栈
```

**第 2 层：操作系统 / 驱动 (自动识别)**

Linux 内核的 mlx5_core 驱动枚举所有 Mellanox 设备，nvidia-peermem 模块自动注册 GPU 页面到 NIC RDMA。`nvidia-smi topo -m` 输出的 PIX/NODE/SYS 关系就体现了这个层级的判断：

| 关系 | 含义 | 适合 |
|------|------|------|
| PIX | GPU 和 NIC 在同一 PCIe Switch | 后向首选 |
| NODE | 同一 NUMA, 不同 PCIe Switch | 可用但非最优 |
| SYS | 跨 NUMA, 需走 UPI | 避免用于 RDMA |

**第 3 层：通信库 (自动选路 + 环境变量微调)**

| 通信类型 | 走哪个网卡 | 谁决定 |
|----------|-----------|--------|
| AllReduce 梯度同步 | 后向 NIC | NCCL 自动 |
| AllToAll (EP) | 后向 NIC | NCCL 自动 |
| NVSHMEM put/get | 后向 NIC | NVSHMEM 自动 |
| `dl.symm_at()` (节点内) | NVLink | 硬件自动 |
| NVSHMEM bootstrap | **前向 bond0** | **用户 ENV** |
| torchrun rdzv | **前向 bond0** | **用户 ENV** |
| SSH / 监控 / API | 前向 bond0 | OS 路由表 |
| Checkpoint I/O | 前向 bond0 | OS 路由表 |

NCCL 内置拓扑感知引擎，会自动解析 PCIe 拓扑、识别 GPU-NIC PIX 对、构建最优通信拓扑。用户通常不需要干预后向 NIC 的选择。

**第 4 层：用户 / 环境变量**

用户唯一需要做的是：告诉 bootstrap/管理层用哪个**前向网卡**的 IP：

```bash
# ✅ 必须设置 (因为默认 eth0 不存在):
export NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=bond0   # NVSHMEM bootstrap 走前向
export NVSHMEM_BOOTSTRAP_UID_SOCK_FAMILY=AF_INET
export NCCL_SOCKET_IFNAME=bond0                   # NCCL bootstrap 走前向
export MASTER_ADDR=10.77.188.34                   # torchrun 用前向 IP

# ⚙️ 可选微调 (通常不需要):
# export NCCL_NET_GDR_LEVEL=PIX                  # 强制 GPUDirect PIX
# export NCCL_IB_HCA=mlx5_0,mlx5_5,...           # 指定 RDMA 设备
```

> **核心结论**：后向 NIC 的选择完全自动（NCCL/NVSHMEM 遍历 PCIe 拓扑，找到每个 GPU 最近的 RDMA NIC）。用户设置的环境变量（`NCCL_SOCKET_IFNAME`、`NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME`）都是在指定**前向 NIC**——因为 RDMA NIC 的 IP 通常在独立子网，外部不可路由。

### 0.5.5 网卡架构详图

#### A. 后向网卡 — RDMA 数据平面 (8x ConnectX-7 MT4129, 400GbE)

位于服务器后面板，用于跨节点高速数据传输 (GPUDirect RDMA)。每个 GPU 有一个专属 NIC, 通过同一 PCIe Switch (PIX) 直连。所有 NIC 的 MTU 均为 9000 (Jumbo Frames)。

| GPU | Bus-ID | NIC (topo) | mlx5 | Interface | PCI | IP | NUMA |
|-----|--------|------------|------|-----------|-----|-----|------|
| GPU0 | 17:00.0 | NIC0 | mlx5_0 | ens123np0 | 18:00.0 | 10.52.107.34 | 0 |
| GPU1 | 3D:00.0 | NIC1 | mlx5_5 | ens122np0 | 3E:00.0 | 10.52.106.34 | 0 |
| GPU2 | 60:00.0 | NIC2 | mlx5_8 | ens121np0 | 5F:00.0 | 10.52.105.34 | 0 |
| GPU3 | 70:00.0 | NIC3 | mlx5_9 | ens120np0 | 71:00.0 | 10.52.104.34 | 0 |
| GPU4 | 98:00.0 | NIC4 | mlx5_10 | ens116np0 | 97:00.0 | 10.52.100.34 | 1 |
| GPU5 | BB:00.0 | NIC5 | mlx5_11 | ens117np0 | BA:00.0 | 10.52.101.34 | 1 |
| GPU6 | DD:00.0 | NIC6 | mlx5_12 | ens118np0 | DC:00.0 | 10.52.102.34 | 1 |
| GPU7 | ED:00.0 | NIC7 | mlx5_13 | ens119np0 | EE:00.0 | 10.52.103.34 | 1 |

FW: 28.43.2026, Rate: 400 Gb/s, Link Layer: Ethernet

#### B. 后向网卡 — InfiniBand 多节点互联 (1x ConnectX-7, 4端口, Rear Panel)

位于服务器后面板，用于多节点 IB fabric 互联。单张 ConnectX-7 的 4 个 SR-IOV function, 位于 NUMA 0, PCI 2D:00.0-3:

| 端口 | mlx5 | Interface | Rate | Link Layer |
|------|------|-----------|------|------------|
| 0 | mlx5_1 | ibs20f0 | 100Gb | InfiniBand |
| 1 | mlx5_2 | ibs20f1 | 100Gb | InfiniBand |
| 2 | mlx5_3 | ibs20f2 | 100Gb | InfiniBand |
| 3 | mlx5_4 | ibs20f3 | 100Gb | InfiniBand |
| bond | mlx5_bond_0 (NIC8) | - | ~400Gb | IB Bond |

FW: 28.45.1020。在 nvidia-smi topo 中为 NIC8, NODE 距离到 GPU0-3, SYS 距离到 GPU4-7。

#### C. 前向网卡 — 管理/控制平面 (1x ConnectX-6 Dx MT2892, 双端口, Front Panel)

位于服务器前面板，用于 SSH、监控、API、集群管理等控制平面流量。单张 ConnectX-6 Dx 的 2 个端口, 位于 NUMA 0, PCI 4C:00.0-1:

```text
eth2 (mlx5_6, 4C:00.0, 100GbE) ─┐
                                   ├─→ bond0
eth3 (mlx5_7, 4C:00.1, 100GbE) ─┘

bond0 配置:
  模式: IEEE 802.3ad (LACP Dynamic link aggregation)
  Hash: layer3+4
  聚合带宽: 2 x 100GbE = 200 Gbps
  IP: 10.77.188.34/23
  MAC: 7e:cc:b5:07:d8:fc
  MTU: 9000
  LACP partner: 7c:33:f9:c5:02:d1 (ToR 交换机)
```

#### D. 虚拟/容器网络

| Interface | IP | MTU | 用途 |
|-----------|-----|-----|------|
| docker0 | 172.17.0.1/16 | 1500 | Docker 默认网桥 |
| br-bcf5bb4bf679 | 172.19.0.1/16 | 1500 | Docker 自定义网桥 |
| br-c91ac1feeac8 | 172.18.0.1/16 | 1500 | Docker 自定义网桥 |
| veth* (6个) | - | 1500 | Docker 容器 veth pairs |
| lo | 127.0.0.1 | 65536 | Loopback |

### 0.5.6 网卡接口命名详解

理解网卡接口名称是配置 NVSHMEM/NCCL 环境变量的前提。本节详细解释 Linux 网卡命名规范、各类接口类型的区别，以及 NVSHMEM bootstrap 相关环境变量的完整用法。

#### A. Linux 网卡命名规范的演变

**传统命名（Legacy Naming）**

早期 Linux 内核按驱动枚举顺序给网卡编号：`eth0`、`eth1`、`wlan0`……这种方式有一个严重问题：**重启后编号可能变化**（取决于驱动加载顺序和 PCI 枚举顺序），导致防火墙规则、网络配置引用的接口名失效。在 Docker 容器中仍然常见 `eth0`，因为容器内的虚拟网卡由容器运行时分配。

**可预测命名（Predictable Network Interface Names, systemd v197+）**

从 systemd v197 开始，Linux 根据**硬件拓扑信息**（固件、PCI 总线位置、热插拔槽位等）自动生成稳定的接口名。这些名称在重启、硬件变更后保持一致，消除了传统命名的不确定性。

参考文档：https://systemd.io/PREDICTABLE_INTERFACE_NAMES

#### B. 接口名称的构成规则

可预测命名由**两字符前缀 + 位置后缀**组成。

**两字符前缀——标识接口类型：**

| 前缀 | 含义 | 典型硬件 |
|------|------|---------|
| `en` | Ethernet（以太网） | Mellanox ConnectX, Intel I350, Broadcom |
| `ib` | InfiniBand | Mellanox ConnectX (IB 模式), HDR/NDR HCA |
| `wl` | Wireless LAN（无线局域网） | Intel AX200, Qualcomm Atheros |
| `ww` | Wireless WAN（无线广域网） | Sierra Wireless, Quectel 5G modem |
| `sl` | Serial Line IP (SLIP) | 串口网络（罕见） |

**位置后缀——标识硬件物理位置：**

| 后缀格式 | 含义 | 命名策略 | 示例 |
|----------|------|---------|------|
| `o<index>` | 板载设备索引（firmware/BIOS 提供） | 板载编号 | `eno1` = 板载第 1 个以太网口 |
| `s<slot>` | PCIe 热插拔槽位号 | 槽位编号 | `ens123` = PCIe 槽位 123 |
| `p<bus>s<slot>` | PCI 总线号 + 槽位号 | 物理位置 | `enp1s0` = 总线 1 槽位 0 |
| `x<MAC>` | MAC 地址（最后手段） | MAC 编码 | `enx78e7d1e22222` |
| `f<function>` | PCI function 编号（多 function 设备） | function 区分 | `enp1s0f0` = function 0 |
| `np<port>` | 网卡物理端口号（多端口网卡） | 端口区分 | `ens123np0` = 端口 0 |
| `d<devport>` | 设备端口号（SR-IOV VF 等场景） | dev-port 区分 | `enp3s0f0d1` |

**命名优先级（systemd 按顺序尝试，第一个成功的生效）：**

1. `o<index>` — 板载设备编号（需 firmware 提供索引）
2. `s<slot>` 或 `s<slot>f<function>` — PCIe 热插拔槽位
3. `p<bus>s<slot>` 或 `p<bus>s<slot>f<function>` — PCI 物理位置
4. `x<MAC>` — MAC 地址编码（仅在以上均不可用时使用）

**本节点实际示例解析：**

```text
ens123np0
│││   │││
││└───┘│└── np0 = 网卡物理端口 0（ConnectX-7 单端口，所以是 np0）
││  │  │
││  └──┘── 123 = PCIe 热插拔槽位号 123
││
│└── s = 按 PCIe 热插拔槽位编号
│
└── en = Ethernet 以太网接口

ibs20f1
│││  ││
││└──┘│── s20 = PCIe 槽位 20
││   │
││   └── f1 = PCI function 1（ConnectX-7 四端口 IB 卡的第 2 个 function）
││
│└── b = 不是前缀的一部分；ib = InfiniBand 接口
│
└── ib = InfiniBand 接口
```

#### C. 接口类型详解：每种接口为什么存在

Linux 中能看到的网卡接口可以分为三大类：**物理接口**（对应真实硬件）、**聚合接口**（把多个物理接口合并）、**虚拟接口**（纯软件构造）。下面逐一解释每种接口**解决什么问题**、**为什么 GPU 集群需要它**、**与其他接口的本质区别**。

---

**C.1 以太网接口（Ethernet）— 最基础的网络通信**

| 属性 | 说明 |
|------|------|
| 接口前缀 | `en`（如 `ens123np0`、`enp1s0f0`）；传统命名为 `eth0` |
| 协议栈 | TCP/IP（标准）、RoCEv2（RDMA over Ethernet） |
| 本节点 | 8x CX-7 400GbE（后向）、1x CX-6 Dx 双口 100GbE（前向） |

**解决的问题：** 这是最通用的网络接口——IP 寻址、TCP/UDP 传输、HTTP/SSH 等应用层协议全部基于以太网。没有以太网接口，机器就无法联网。

**为什么 GPU 集群要有它：**

- **前向网卡**（如本节点 `eth2`/`eth3` → `bond0`）：SSH 管理、checkpoint 存储读写、推理 API 服务、集群调度通信、监控上报。这些都是标准 TCP/IP 流量，以太网天然支持。
- **后向网卡**（如本节点 `ens123np0`）：虽然这些网卡是以太网接口，但实际承载的是 **RoCEv2** 协议（详见 C.3），用于 GPU 间 RDMA 数据传输。以太网在这里只是物理层载体。

**与 InfiniBand 的核心差异：**

| 维度 | 以太网 | InfiniBand |
|------|--------|-----------|
| 设计目标 | 通用网络互联 | 高性能计算专用互联 |
| 协议栈 | TCP/IP 为主 | IB Verbs 为主 |
| 交换机 | 标准以太网交换机（廉价、通用） | 专用 IB 交换机（昂贵、专用） |
| 流控 | 无（需额外配 PFC/ECN 才能无损） | 内置信用流控（天然无损） |
| RDMA 支持 | 需要 RoCEv2 协议封装 | 原生支持 |
| 运维复杂度 | 低（网络工程师熟悉） | 高（需要专门的 IB 运维知识） |
| 部署趋势 | 越来越多的 AI 集群选择 RoCE | 传统 HPC 集群为主，但仍是高端选择 |

**简单理解：** 以太网 = 公路系统（通用、覆盖广、谁都能上），InfiniBand = 高铁专线（快、贵、只跑特定列车）。

---

**C.2 InfiniBand 接口 — 为高性能计算而生的专用互联**

| 属性 | 说明 |
|------|------|
| 接口前缀 | `ib`（如 `ibs20f0`、`ib0`） |
| 协议栈 | IB Verbs（原生 RDMA）、IPoIB（在 IB 上跑 IP） |
| 本节点 | 1x CX-7 四端口 IB HDR 100Gb（`ibs20f0`~`ibs20f3`） |

**解决的问题：** 以太网的 TCP/IP 协议栈设计目标是"可靠传输"，代价是高延迟（每个包要经过内核协议栈、中断处理、内存拷贝）。对 HPC/AI 训练来说，AllReduce 一次涉及数百 MB 数据在数千 GPU 间同步，TCP/IP 的延迟和 CPU 开销完全不可接受。InfiniBand 从硬件层面重新设计了整个通信栈：

- **内核旁路（Kernel Bypass）**：应用直接和网卡通信，不经过操作系统内核
- **零拷贝（Zero Copy）**：数据从 GPU HBM 直接搬到网卡，不经过 CPU 内存
- **硬件流控**：基于信用（credit-based），发送端只在接收端有空间时才发送，天然无丢包
- **亚微秒级延迟**：端到端 ~1-2 μs（以太网 TCP 通常 >50 μs）

**为什么 GPU 集群要有它：**

InfiniBand 是历史上 GPU 集群的主力互联技术。NVIDIA DGX A100/H100 的标准配置就是 IB 互联。本节点的 IB 网卡（4 端口 HDR 100Gb，bond 后 ~400Gb）可以用于：

- 多节点间的 NCCL AllReduce/AllToAll（如果部署在 IB fabric 中）
- 跨机架 GPU 通信的备选路径

**与 RoCE 的本质差异：**

| 维度 | InfiniBand | RoCE (RDMA over Converged Ethernet) |
|------|-----------|-------------------------------------|
| 物理层 | 专用 IB 链路和交换机 | 标准以太网链路和交换机 |
| 无损保证 | 硬件级信用流控，天然无损 | 需要网络管理员配置 PFC + ECN，运维负担重 |
| 拥塞处理 | 硬件信用机制，不会过载 | 依赖 ECN 反馈 + PFC 暂停帧，极端情况下可能死锁 |
| 多租户隔离 | VL（Virtual Lane）硬件隔离 | DSCP/VLAN 软件隔离 |
| 网卡兼容 | 同一张 CX-7 可切换模式 | 同一张 CX-7 可切换模式 |
| 成本 | IB 交换机贵 2-5x | 利用现有以太网基础设施 |

**行业趋势：** 近年来 RoCE 在 AI 集群中的占比快速增长。原因是大规模部署时以太网交换机的成本优势巨大，且 400GbE/800GbE 以太网交换机的性能已接近 IB。但在对延迟极度敏感的场景（如高频交易 HPC），IB 仍是首选。

**同一张网卡的双模式切换：**

Mellanox ConnectX-7 是双模式网卡，可以在 IB 和 Ethernet 之间切换：
```bash
# 查看当前模式
mlxconfig -d /dev/mst/mt4129_pciconf0 q | grep LINK_TYPE

# 切换到 Ethernet 模式（需要重启）
mlxconfig -d /dev/mst/mt4129_pciconf0 set LINK_TYPE_P1=2

# 切换到 InfiniBand 模式（需要重启）
mlxconfig -d /dev/mst/mt4129_pciconf0 set LINK_TYPE_P1=1
```

---

**C.3 RoCE 接口 — 在以太网上获得 RDMA 能力**

| 属性 | 说明 |
|------|------|
| 接口名 | 与以太网相同（如 `ens123np0`），因为物理层就是以太网 |
| 协议栈 | ibverbs API 封装在 UDP/Ethernet 帧中 |
| 本节点 | 后向 8x CX-7 400GbE 实际走 RoCEv2 |

**解决的问题：** "想要 InfiniBand 的 RDMA 性能，但不想买 IB 交换机"。RoCE 把 RDMA 协议封装在以太网帧中传输，让标准以太网交换机也能承载 RDMA 流量。

**为什么它不是一种独立的"接口类型"：**

RoCE 在 Linux 中没有独立的接口前缀。它复用以太网接口（`en*`），只是在以太网帧之上封装了 IB 协议。从 `ip link show` 看到的是以太网接口；从 `ibv_devinfo` 看到的是 RDMA 设备。两者实际是同一张物理网卡的两种视角：

```text
用户空间
┌──────────────┬──────────────┐
│ TCP/IP 应用   │  RDMA 应用    │
│ (SSH, HTTP)  │  (NCCL, NVSHMEM) │
├──────────────┼──────────────┤
│ socket API   │  ibverbs API  │
├──────────────┼──────────────┤
│ 内核 TCP/IP   │  内核旁路!     │
│ 协议栈        │  (直接到网卡)  │
├──────────────┴──────────────┤
│       以太网驱动 (mlx5_core)   │
├─────────────────────────────┤
│       物理以太网链路            │
└─────────────────────────────┘
```

**RoCE v1 vs RoCEv2：**

| 版本 | 封装方式 | 路由能力 | 现状 |
|------|---------|---------|------|
| RoCE v1 | 直接在以太网帧中 | 不可路由（仅限同一 L2 广播域） | 已淘汰 |
| **RoCE v2** | **封装在 UDP/IP 中** | **可路由（支持 L3 跨子网）** | **当前标准** |

本节点的后向网卡（`ens123np0` 等）走的就是 RoCEv2。NCCL 和 NVSHMEM 的数据通道通过 ibverbs API 直接操作这些网卡的 RDMA 功能，完全绕过内核 TCP/IP 协议栈。

**RoCE 对网络环境的要求（为什么"不是插上就能用"）：**

RoCE 要求网络是**无损的**（任何丢包都会导致 RDMA 重传，性能断崖式下降）。以太网默认是"尽力而为"的有损网络，因此需要额外配置：

| 机制 | 作用 | 配置位置 |
|------|------|---------|
| PFC（Priority Flow Control） | 当交换机缓冲区快满时，向发送端发暂停帧 | 交换机 + 网卡 |
| ECN（Explicit Congestion Notification） | 在 IP 头中标记拥塞，让发送端主动降速 | 交换机 + 网卡 |
| DSCP（Differentiated Services） | 区分 RDMA 流量和普通 TCP 流量的优先级 | 交换机 + 网卡 |

这些配置通常由网络管理员在部署集群时完成，应用开发者不需要直接操作，但需要了解——如果 RoCE 性能不佳，很可能是网络无损配置不正确。

---

**C.4 Bond 接口 — 把多张物理网卡合并为一张**

| 属性 | 说明 |
|------|------|
| 接口名 | `bond0`、`bond1`…（用户自定义） |
| 实现 | Linux 内核 bonding 驱动 |
| 本节点 | `bond0` = `eth2` (mlx5_6) + `eth3` (mlx5_7)，LACP 模式 |

**解决的问题：** 单张网卡有两个风险——**单点故障**（网卡/线缆坏了就断网）和**带宽上限**（单口 100GbE 不够用）。Bond 通过把多张物理网卡绑定为一个逻辑接口，同时解决这两个问题：

```text
没有 Bond 的情况:                    有 Bond 的情况:
                                    
eth2 (100GbE) ─── IP: 10.77.188.34   eth2 (100GbE) ─┐
eth3 (100GbE) ─── IP: ???            eth3 (100GbE) ─┤
                                                     └─→ bond0 (200Gbps)
问题:                                                     IP: 10.77.188.34
• 两个 IP，应用要选哪个？              优势:
• eth2 挂了，服务中断                 • 单一 IP，应用无感知
• 100GbE 带宽上限                    • eth2 挂了，eth3 自动接管
                                    • 聚合 200Gbps 带宽
```

**为什么 GPU 集群要有它：**

GPU 集群的管理网络（前向）承载 SSH、checkpoint 读写、推理 API、监控等关键流量。如果管理网卡故障，整个节点就失联了。Bond 的冗余和带宽聚合对生产环境至关重要：

- **冗余**：checkpoint 写入过程中管理网卡故障 → 训练丢失数小时进度。Bond 可以在 <1 秒内自动切换到备用链路。
- **带宽**：大模型 checkpoint 可达数百 GB，200Gbps 聚合带宽比单口 100GbE 减半存储耗时。

**Bond 7 种模式的区别：**

| 模式 | 名称 | 工作原理 | 需要交换机配合 | 聚合带宽 | 容错 | 适用场景 |
|------|------|---------|--------------|---------|------|---------|
| 0 | balance-rr | 按包轮询发送到各 slave | 推荐 EtherChannel | 聚合 | 有 | 测试场景；可能导致同一 TCP 流的包乱序 |
| 1 | active-backup | 只有一个 slave 活跃，其余待命 | 否 | 单链路 | 最佳 | 交换机不支持任何绑定协议时；只需冗余不需带宽 |
| 2 | balance-xor | 按 (源MAC XOR 目标MAC) % slave数 选路 | 推荐 EtherChannel | 聚合 | 有 | 需要确定性路径（同一连接始终走同一链路） |
| 3 | broadcast | 所有包发送到所有 slave | 否 | 单链路 | 最佳 | 极端冗余需求（如金融） |
| **4** | **802.3ad (LACP)** | **交换机和主机协商链路聚合** | **是（LACP）** | **聚合** | **有** | **生产环境首选；交换机主动感知链路状态** |
| 5 | balance-tlb | 根据 slave 负载动态分配发送流量 | 否 | 聚合(仅TX) | 有 | 交换机不支持 LACP 时的替代方案 |
| 6 | balance-alb | 在 mode 5 基础上增加接收负载均衡 | 否 | 聚合(TX+RX) | 有 | 交换机不支持 LACP 且需双向均衡 |

**为什么本节点选 Mode 4（LACP）：**

LACP（Link Aggregation Control Protocol）是 IEEE 802.3ad 标准，交换机和主机通过协议报文持续握手、协商链路状态。相比其他模式：

- 比 Mode 0 好：LACP 不会导致包乱序
- 比 Mode 1 好：LACP 能聚合带宽，不只是冗余
- 比 Mode 5/6 好：LACP 有标准协议保证，交换机和主机双方都感知链路健康

代价是需要交换机支持 LACP（现代数据中心交换机都支持）。

本节点的 bond0 配置：
```text
bond0 = eth2 (mlx5_6) + eth3 (mlx5_7)
模式: 802.3ad (LACP, IEEE Dynamic link aggregation)
Hash: layer3+4 (按 源IP+目标IP+源端口+目标端口 哈希选路)
聚合带宽: 2 × 100GbE = 200 Gbps
IP: 10.77.188.34/23
LACP partner: 7c:33:f9:c5:02:d1 (ToR 交换机)
```

验证命令：
```bash
cat /proc/net/bonding/bond0          # 查看 bond 详细状态（模式、slave、速率、LACP）
ip link show bond0                    # 查看 bond 接口信息
ip link show master bond0             # 查看 bond 的 slave 接口
```

---

**C.5 VLAN 接口 — 在同一物理链路上隔离网段**

| 属性 | 说明 |
|------|------|
| 接口名 | `<parent>.<vlan_id>`（如 `bond0.100`、`eth0.200`） |
| 实现 | Linux 内核 802.1Q VLAN 驱动 |
| 本节点 | 未使用 |

**解决的问题：** 一台服务器只有一根网线连到交换机，但需要同时接入多个逻辑网段（如管理网 10.0.1.0/24 和存储网 10.0.2.0/24）。VLAN 通过在以太网帧中插入 4 字节标签（VLAN tag），让一条物理链路承载多个隔离的虚拟 LAN。

```text
物理链路 (Trunk):          逻辑视图:
                           
bond0 ──── ToR Switch       bond0.100 (管理网) ── 10.0.1.0/24
     一条线                  bond0.200 (存储网) ── 10.0.2.0/24
     多个 VLAN tag           bond0.300 (RDMA网) ── 10.0.3.0/24
```

**为什么 GPU 集群可能用到它：**

- 大型集群中，管理网、存储网、RDMA 网可能共享同一物理连接但需要 L2 隔离
- 不同租户的 GPU 节点可能通过 VLAN 实现网络隔离
- 本节点不需要 VLAN，因为前向和后向已经是物理隔离的不同网卡

---

**C.6 Bridge 接口 — 虚拟交换机（容器和虚拟机的网络基础）**

| 属性 | 说明 |
|------|------|
| 接口名 | `br0`、`docker0`、`br-<hash>`… |
| 实现 | Linux 内核 bridge 模块 |
| 本节点 | `docker0`、`br-bcf5bb4bf679`、`br-c91ac1feeac8` |

**解决的问题：** 容器和虚拟机需要联网，但它们没有物理网卡。Linux bridge 在宿主机内核中创建一个**虚拟以太网交换机**：容器的虚拟网卡连接到 bridge 的端口上，bridge 负责在容器之间以及容器和外部网络之间转发 L2 帧。

```text
外部网络
    │
    ├── bond0 (物理网卡, 10.77.188.34)
    │
    ├── docker0 (bridge, 172.17.0.1) ← Docker 默认网桥
    │   ├── veth1 ←→ container_1 (172.17.0.2)
    │   └── veth2 ←→ container_2 (172.17.0.3)
    │
    └── br-bcf5bb4bf679 (bridge, 172.19.0.1) ← Docker 自定义网络
        ├── veth3 ←→ container_3 (172.19.0.2)
        └── veth4 ←→ container_4 (172.19.0.3)
```

**为什么 GPU 集群要有它：**

- 很多 AI 训练框架通过 Docker 容器部署（环境一致性、依赖隔离）
- 推理服务通常跑在容器中（Kubernetes 编排）
- Bridge 是容器获得网络连接的基础设施

**与 Bond 的本质区别：**

- **Bond** 是把多个物理接口合并成一个（聚合）
- **Bridge** 是把多个接口连接成一个 L2 广播域（交换）
- Bond 关注的是冗余/带宽；Bridge 关注的是连通性

---

**C.7 veth pair — 连接容器和宿主机的"虚拟网线"**

| 属性 | 说明 |
|------|------|
| 接口名 | `veth<hash>`（宿主机侧，如 `veth7e3f1a2`） |
| 实现 | Linux 内核 veth 驱动 |
| 本节点 | 6 个 veth pairs（对应 6 个运行中的容器） |

**解决的问题：** 容器运行在独立的 network namespace（网络命名空间）中，与宿主机的网络完全隔离。veth pair 是一对虚拟以太网接口，像一根**虚拟网线**，一端插在容器内（容器看到的是 `eth0`），另一端插在宿主机的 bridge 上。从一端发送的包会从另一端出来。

```text
宿主机 namespace                    容器 namespace
┌─────────────────┐                ┌─────────────────┐
│ docker0 (bridge) │                │                 │
│   │              │                │   eth0          │
│   └── veth7e3f ──┼── 虚拟网线 ──→ ┼── (veth pair    │
│                  │                │    的另一端)     │
└─────────────────┘                └─────────────────┘
```

**为什么 GPU 集群要有它：**

每个 Docker 容器看到的 `eth0` 实际上就是 veth pair 的一端。当你在容器里运行 `launch.sh` 时，如果默认 `NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=eth0`，它指向的是容器内的 veth `eth0`——这在容器内能工作（容器内的 `eth0` 有 bridge 分配的 IP），但在宿主机上直接运行时不存在 `eth0`，所以报错。

---

**C.8 Loopback 接口 — 本机自己和自己通信**

| 属性 | 说明 |
|------|------|
| 接口名 | `lo` |
| 地址 | IPv4: `127.0.0.1/8`，IPv6: `::1/128` |
| MTU | 65536（没有物理限制） |
| 本节点 | 存在（所有 Linux 系统都有） |

**解决的问题：** 进程间通信有时需要走网络栈（如 Redis 监听 `127.0.0.1:6379`），但目标就在本机。Loopback 提供一个完全在内核内部的网络路径——数据不会到达任何物理网卡，不会产生任何网络流量，延迟极低。

**为什么 GPU 集群要有它：**

- 单机多 GPU 开发调试时，`torchrun --rdzv_endpoint=127.0.0.1:23456` 使用 loopback 做 rendezvous
- 本地数据库、缓存服务（Redis/etcd）监听在 `127.0.0.1`
- 健康检查探针访问本机服务

**为什么不能用 `lo` 做 NVSHMEM bootstrap：**

`lo` 只能本机到本机。多节点场景下，节点 B 无法通过 `127.0.0.1` 连到节点 A。NVSHMEM 的自动选择算法也默认排除 `lo`。

---

**C.9 TUN/TAP 接口 — 用户态网络程序的入口**

| 属性 | 说明 |
|------|------|
| 接口名 | `tun0`（L3）、`tap0`（L2） |
| 实现 | Linux 内核 tun 驱动 + 用户态程序 |
| 本节点 | 未使用 |

**解决的问题：** 有些应用需要自己处理网络包（如 VPN 客户端需要加密/解密所有流量）。TUN/TAP 创建一个虚拟网络接口，所有发到该接口的包会被转交给用户态程序处理，而不是由内核协议栈处理。

- **TUN**（tunnel）：工作在 L3（IP 层），处理 IP 包。常见用途：VPN（如 OpenVPN、WireGuard）
- **TAP**（network tap）：工作在 L2（以太网帧层），处理完整的以太网帧。常见用途：虚拟机网卡（如 QEMU/KVM）

**GPU 集群中的存在场景：** 如果集群网络通过 VPN 互联（如跨云/跨地域部署），可能会看到 `tun0` 接口。本节点不涉及。

---

**C.10 各接口类型总览对比**

| 接口类型 | 是否物理 | 解决的核心问题 | 数据路径 | GPU 集群中的角色 | 本节点 |
|----------|---------|--------------|---------|----------------|--------|
| **Ethernet** (`en*`) | 物理 | 通用网络互联 | 硬件 → 内核 → 应用 | 前向管理 + 后向 RoCE 载体 | 10 个端口 |
| **InfiniBand** (`ib*`) | 物理 | 低延迟高带宽 RDMA | 硬件 → 应用（旁路内核） | 多节点 GPU 高速互联 | 4 端口 IB |
| **RoCE** | 物理(复用 en*) | 以太网上的 RDMA | 硬件 → 应用（旁路内核） | 后向 GPU RDMA 数据传输 | 8x 400GbE |
| **Bond** (`bond*`) | 虚拟(聚合) | 冗余 + 带宽聚合 | 多物理口 → 一个逻辑口 | 前向管理网高可用 | bond0 |
| **VLAN** (`*.100`) | 虚拟(隔离) | 一条线路多个网段 | VLAN tag 区分 | 多租户/多网段隔离 | 未使用 |
| **Bridge** (`br*`) | 虚拟(交换) | 容器/VM 网络连通 | 内核 L2 转发 | Docker/K8s 容器网络 | 3 个 bridge |
| **veth pair** | 虚拟(管道) | 跨 namespace 连通 | 一对一虚拟网线 | 容器 ↔ 宿主机 | 6 对 |
| **Loopback** (`lo`) | 虚拟(回环) | 本机进程间通信 | 内核短路（不出机器） | 本地服务/单机调试 | 1 个 |
| **TUN/TAP** | 虚拟(用户态) | 用户态网络处理 | 内核 ↔ 用户态程序 | VPN/跨云互联 | 未使用 |

**本节点的完整网络拓扑：**

```text
                        ┌─── 外部网络 (ToR Switch) ───┐
                        │                            │
 后向 (RDMA 数据平面)     │   前向 (管理/控制平面)       │
 ┌──────────────────┐   │   ┌──────────────────┐     │
 │ ens123np0 (GPU0) │   │   │ eth2 ─┐          │     │
 │ ens122np0 (GPU1) │   │   │ eth3 ─┴→ bond0   │     │
 │ ens121np0 (GPU2) │───┤   │    10.77.188.34  │─────┤
 │ ens120np0 (GPU3) │   │   └──────────────────┘     │
 │ ens116np0 (GPU4) │   │                            │
 │ ens117np0 (GPU5) │   │   IB (后向备选)              │
 │ ens118np0 (GPU6) │   │   ┌──────────────────┐     │
 │ ens119np0 (GPU7) │   │   │ ibs20f0 ─┐       │     │
 └──────────────────┘   │   │ ibs20f1  ├ bond  │─────┘
   8x 400GbE RoCEv2     │   │ ibs20f2  │       │
   GPUDirect RDMA       │   │ ibs20f3 ─┘       │
   走 ibverbs API       │   └──────────────────┘
                        │     4x IB HDR 100Gb
                        │
                        │   容器网络 (本机内部)
                        │   ┌──────────────────┐
                        │   │ docker0 (bridge)  │
                        │   │   └─ veth* ↔ 容器  │
                        │   │ br-xxx (bridge)   │
                        │   │   └─ veth* ↔ 容器  │
                        │   │ lo (127.0.0.1)    │
                        │   └──────────────────┘
                        │     纯内核内部，不出机器
                        └────────────────────────
```

#### D. 查看本机所有网卡接口

```bash
# 列出所有网卡接口
ls /sys/class/net/

# 查看所有接口的 IP 地址
ip -brief addr show

# 查看某个接口的详细信息（以 bond0 为例）
ip addr show dev bond0

# 查看接口是否有 IPv4 地址
ip -4 addr show dev bond0

# 查看接口是否有 IPv6 地址
ip -6 addr show dev bond0

# 查看接口对应的 PCI 设备
readlink -f /sys/class/net/ens123np0/device

# 查看所有 Mellanox 设备
lspci | grep -i mellanox

# 查看 mlx5 设备与接口的对应关系
ls -la /sys/class/infiniband/*/device/net/
```

#### E. NVSHMEM Bootstrap 环境变量详解

NVSHMEM 初始化分为两个阶段：**bootstrap**（建立 PE 间初始 TCP 连接）和**数据通道建立**（配置 RDMA/P2P 路径）。bootstrap 阶段走 TCP socket，需要一个所有节点可互相路由的网卡接口。以下环境变量控制 bootstrap 行为。

> 官方文档：https://docs.nvidia.com/nvshmem/api/gen/env.html

**`NVSHMEM_BOOTSTRAP`**

| 属性 | 值 |
|------|---|
| 类型 | string |
| 默认值 | `"PMI"` |
| 可选值 | `PMI`, `MPI`, `SHMEM`, `UID`, `plugin` |

选择 bootstrap 模式。`scripts/launch.sh` 中设为 `UID` 模式，这是 torchrun/elastic launch 场景下最常用的模式——不需要 PMI 或 MPI runtime，通过 unique ID + TCP socket 自行完成 PE 间的初始握手。

**`NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME`**

| 属性 | 值 |
|------|---|
| 类型 | string |
| 默认值 | `""` (空，自动选择) |
| 本项目 launch.sh 默认 | `eth0` |

指定 bootstrap TCP socket 使用的网卡接口。支持前缀匹配和精确匹配两种语法，以及排除语法：

| 语法 | 含义 | 示例 |
|------|------|------|
| `<prefix>` | 使用所有以该前缀开头的接口 | `eth` → 匹配 `eth0`, `eth1`, `eth2`… |
| `=<name>` | 精确匹配某个接口 | `=bond0` → 只使用 `bond0` |
| `^<prefix>` | 排除以该前缀开头的接口 | `^docker` → 排除 `docker0`, `docker_gwbridge`… |
| `^=<name>` | 精确排除某个接口 | `^=docker0` → 只排除 `docker0` |

自动选择算法（`NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME` 未设置或为空时）：
1. 排除 `lo` 和 `docker*` 接口
2. 优先选择以 `ib` 开头的接口（InfiniBand）
3. 在剩余接口中按内核枚举顺序选择

手动设置时会绕过自动选择算法。

**本节点的问题：** `launch.sh` 默认设为 `eth0`，但本机不存在 `eth0`（前向网卡是 `bond0`，后向是 `ens*`）。必须改为 `bond0`。

**`NVSHMEM_BOOTSTRAP_UID_SOCK_FAMILY`**

| 属性 | 值 |
|------|---|
| 类型 | string |
| 默认值 | `"AF_INET"` |
| 可选值 | `AF_INET` (IPv4), `AF_INET6` (IPv6) |

指定 bootstrap socket 使用的地址族。取决于 `NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME` 指定的接口上配置了哪种 IP 地址：

```bash
# 检查 bond0 是否有 IPv4 地址（有 → 用 AF_INET）
ip -4 addr show dev bond0 | grep inet
# 输出示例: inet 10.77.188.34/23 brd 10.77.189.255 scope global bond0

# 检查 bond0 是否有 IPv6 地址（有 → 可用 AF_INET6）
ip -6 addr show dev bond0 | grep inet6
# 输出示例: inet6 fe80::7ccc:b5ff:fe07:d8fc/64 scope link
```

本节点 `bond0` 有 IPv4 地址 `10.77.188.34`，因此使用 `AF_INET`。

**`NVSHMEM_BOOTSTRAP_UID_SESSION_ID`**

| 属性 | 值 |
|------|---|
| 类型 | string |
| 默认值 | `""` (自动生成) |

UID 会话标识符，格式为 `<host>:<port>` 或 `[<host>]:<port>`。通常由 NVSHMEM runtime 自动管理，用户不需要手动设置。

#### F. 相关的 NCCL 和 torchrun 网卡环境变量

NVSHMEM 不是唯一需要指定网卡的组件。以下是完整的网卡相关环境变量对照：

| 环境变量 | 作用 | 走哪个网卡 | 本节点值 |
|----------|------|-----------|---------|
| `NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME` | NVSHMEM bootstrap TCP | 前向 | `bond0` |
| `NVSHMEM_BOOTSTRAP_UID_SOCK_FAMILY` | NVSHMEM bootstrap IP 版本 | — | `AF_INET` |
| `NCCL_SOCKET_IFNAME` | NCCL bootstrap TCP | 前向 | `bond0` |
| `GLOO_SOCKET_IFNAME` | Gloo 后端 TCP | 前向 | `bond0`（如需） |
| `--rdzv_endpoint` (torchrun) | torchrun rendezvous | 前向 | `10.77.188.34:23456` |
| `NCCL_IB_HCA` | NCCL RDMA 数据通道 | 后向 | 自动（通常不需要设） |
| `NVSHMEM_HCA_LIST` | NVSHMEM RDMA 数据通道 | 后向 | 自动（通常不需要设） |

注意 `NCCL_SOCKET_IFNAME` 的语法与 NVSHMEM 略有不同：NCCL 也支持前缀匹配和 `^` 排除，但精确匹配使用 `=` 前缀（参考 [NCCL 文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-socket-ifname)）。当 `NCCL_SOCKET_IFNAME` 已设置时，`launch.sh` 会自动将 `NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME` 同步为相同值。

#### G. 常见问题排查

**问题 1：`No socket interface found` / `NVSHMEMError: Status code 7`**

```text
原因：NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME 指向的接口不存在
排查：ls /sys/class/net/ 查看可用接口
修复：export NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=<实际存在的前向网卡>
```

**问题 2：bootstrap 连接超时（多节点）**

```text
原因：指定的接口 IP 在节点间不可路由
排查：从节点 A ping 节点 B 的接口 IP
修复：确保使用所有节点都在同一子网/可路由的前向网卡
```

**问题 3：NVSHMEM 和 NCCL 使用不同接口的警告**

```text
原因：NCCL_SOCKET_IFNAME 和 NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME 不一致
排查：launch.sh 会自动打印警告并同步
建议：统一设置为相同的前向网卡接口名
```

**问题 4：AF_INET / AF_INET6 不匹配**

```text
原因：指定的接口上没有对应地址族的 IP
排查：ip -4 addr show dev <接口> 或 ip -6 addr show dev <接口>
修复：匹配接口上实际的 IP 版本（IPv4 → AF_INET, IPv6 → AF_INET6）
```

### 0.5.7 网卡编号陷阱

nvidia-smi topo 中的 NIC 编号、mlx5 设备编号、ens 接口名三者不是顺序对应的：

- NIC0 (GPU0) 实际对应 **ens123np0** (不是 ens116np0)
- mlx5 设备编号按 PCI 枚举顺序排列, 不按 GPU 顺序
- ens 编号由内核 predictable naming 规则决定, 与 PCI 拓扑位置相关

排查网卡对应关系的命令：

```bash
# 查看每个 NIC 接口的 PCI 地址
for iface in ens116np0 ens117np0 ens118np0 ens119np0 ens120np0 ens121np0 ens122np0 ens123np0; do
  echo "=== $iface ==="
  readlink -f /sys/class/net/$iface/device
  cat /sys/class/net/$iface/address
done

# 然后对照 nvidia-smi -q 中的 GPU Bus-ID, 找 PCI 地址最近的 NIC
```

### 0.5.8 拓扑对 Triton-distributed 的影响

**单机通信 (NVLink/NVSwitch):**
- 任意 GPU 对等带宽 (NV18 全互联), 无需关心 GPU 编号顺序
- `dl.symm_at(ptr, peer_rank)` 走 NVLink, 延迟极低
- intra-node allgather/reduce-scatter 可充分利用 NVSwitch

**跨节点通信 (RDMA):**
- 每 GPU 有专属 400GbE NIC, Rail-Optimized 避免 PCIe 争用
- NCCL 会自动选择 GPU-NIC 最优配对 (PIX 路径)
- 手动指定时注意: GPU4 的 NIC 是 ens116np0 (不是 ens120np0)

**NVSHMEM bootstrap:**

```bash
# 必须指定正确的网卡接口名, 默认 eth0 不存在
NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=bond0 \
NVSHMEM_BOOTSTRAP_UID_SOCK_FAMILY=AF_INET \
bash scripts/launch.sh tutorials/01-distributed-notify-wait.py
```

**NCCL 配置:**

```bash
export NCCL_SOCKET_IFNAME=bond0
# torchrun 使用 bond0 的 IP
torchrun --rdzv_endpoint=10.77.188.34:23456 ...
```

**EP dispatch/combine 跨节点时:**
- 数据走对应 rail 的 NIC 最优 (GPU_i 的数据走 NIC_i)
- 跨 NUMA 的 NIC 访问 (如 GPU0 走 NIC4) 会增加 PCIe + UPI 延迟

### 0.5.9 诊断命令速查

```bash
# GPU 拓扑
nvidia-smi
nvidia-smi topo -m
nvidia-smi nvlink --status
nvidia-smi --query-gpu=index,gpu_bus_id,memory.total,power.limit --format=csv

# CPU / NUMA
lscpu | head -30
cat /proc/cpuinfo | grep 'model name' | head -1
free -h
numactl --hardware 2>/dev/null

# NIC 映射
lspci | grep -i mellanox
ibstat | head -60
ifconfig | grep -A2 'ens\|eth\|bond\|ibs'

# bond 配置
cat /proc/net/bonding/bond0

# NIC-PCI 映射
for iface in $(ls /sys/class/net/ | grep -E '^ens|^eth|^ibs'); do
  echo "=== $iface ==="
  readlink -f /sys/class/net/$iface/device 2>/dev/null
done

# PCIe 速度验证 (以 GPU0 为例)
lspci -s 17:00.0 -vvv 2>/dev/null | grep -iE 'LnkSta|width|speed'

# GDR / peermem 检测
lsmod | grep -E 'nvidia_peermem|nv_peer_mem'

# 环境变量
env | grep -E 'NCCL|NVSHMEM|CUDA|TORCH|TRITON'
```

## 1. 为什么 Triton-distributed 存在

普通大模型分布式代码常见写法是：

```text
GEMM/Attention/MoE compute kernel
  -> host returns
  -> NCCL collective or all-to-all
  -> host returns
  -> next compute kernel
```

这种方式足够通用，但同步粒度较粗。对于 AG+GEMM、GEMM+RS、MoE dispatch/combine 这类 workload，真实依赖通常不是“整个 collective 完成”，而是“某个 rank 的某个 tile/chunk 到达”。如果能在 tile 到达后立刻计算，就能把通信尾延迟藏在计算里。

Triton-distributed 的核心价值是把通信 primitive 下沉到 Triton kernel 里：

```text
one-sided communication
  + symmetric memory
  + signal wait/notify
  + tile-level compute
  + compiler-visible dependency
```

论文把这一点概括为对 computation、memory access、communication 的联合优化。相比手写 CUDA/C++，它的目标是让开发者继续在 Python/Triton 层表达大部分逻辑，同时保留 device-side communication 的性能空间。

什么时候需要它：

- GEMM 输入来自多个 rank，但不必等完整 allgather。
- GEMM 输出需要 reduce-scatter，reduction 可以跟 scatter 和跨节点 P2P 重叠。
- MoE dispatch/combine 的 token 数、目标 expert、目标 rank 是动态的。
- 小 batch decode 或 EP inference 中，通信 latency 比 bandwidth 更关键。
- B200/GB200 上希望把 NVLink/NVSwitch、copy engine、RDMA/NIC、SM 分工都用起来。

什么时候不一定需要：

- 数据量大、规则静态、NCCL collective 已经接近硬件上限。
- kernel 间没有可利用的 tile/chunk 级依赖。
- 开发期只需要功能正确，尚未进入通信计算重叠优化。

## 2. 核心概念速通

### 2.1 rank / world / local_world

`rank` 是全局进程编号，`local_rank` 是节点内 GPU 编号。Triton-distributed runtime 从环境变量读取：

```text
RANK
LOCAL_RANK
WORLD_SIZE
LOCAL_WORLD_SIZE
```

源码入口在 `python/triton_dist/utils.py`。`initialize_distributed` 会设置 CUDA/HIP/MACA 设备、初始化 torch process group、初始化 SHMEM backend，并记录全局 world 信息。

### 2.2 symmetric memory

Symmetric memory 的意思是所有 rank 按相同协议分配一块可被其他 rank 访问的设备内存。设备端通过 `symm_at(ptr, peer_rank)` 找到远端 rank 上对应的地址。

Triton-distributed 当前主要通过 NVSHMEM/ROCSHMEM/MORI/MXSHMEM 实现这件事。NCCL Device API 里也有类似的 symmetric window 概念：host 侧注册 window，device 侧通过 communicator/window 执行 P2P load/store、multimem 或 GIN 操作。

### 2.3 signal

Signal 是通信和计算之间的轻量同步点。典型模式：

```text
producer:
  write payload
  fence/release
  notify or signal_op

consumer:
  wait signal with acquire semantics
  consume_token(data, token)
  compute tile
```

`wait` 返回 token，`consume_token` 把 token 和数据绑定，防止 compiler 或硬件调度把计算提前到数据可见之前。

### 2.4 one-sided put/get

传统 collective 是所有 rank 共同参与一个通信操作。One-sided 模型里，某个 rank 可以直接写远端地址或读远端地址。对 overlapping kernel 来说，one-sided 的好处是：

- 可以按 rank/chunk/tile 粒度发起。
- 可以和 compute tile 顺序对齐。
- 可以让通信 task 和 compute task 并行执行。
- 可以把 signal 作为显式依赖交给 kernel 管理。

### 2.5 async-task

论文中的 async-task 可以理解成空间划分后的异步任务：

- GEMM task 使用大部分 SM。
- P2P/RDMA task 使用少量 SM 或网络资源。
- intra-node scatter/copy 尽量映射到 copy engine。
- reduction task 使用独立 stream/SM 配额。

最终目标不是“每个 task 单独最快”，而是让所有 task 在同一时间窗口内完成，避免某个通信或 reduction 成为 long tail。

## 3. 源码导读：从 Python 到后端代码

### 3.1 Python 入口

用户代码通过 `@triton_dist.jit` 编译。`python/triton_dist/jit.py` 对 Triton JIT 做了几件关键事情：

- 给 backend 注入 SHMEM extern lib。
- 安装 post compile hook。
- 检测 PTX/TTIR 中是否使用了 NVSHMEM/MXSHMEM 等符号。
- CUDA 路径在需要时执行 module init。
- HIP/ROCSHMEM 路径 patch device context。
- CUDA wrapper 模式下走 ptxas relocatable object + nvlink。

语言 primitive 在 `python/triton_dist/language/distributed_ops.py`：

```python
dl.rank()
dl.num_ranks()
dl.symm_at(ptr, rank)
dl.notify(ptr, rank, signal=1)
token = dl.wait(signal_ptr, num_barriers, scope, semantic)
value = dl.consume_token(value, token)
```

### 3.2 Python C++ binding

`python/src/ir.cc` 注册 `DistributedOpBuilder`，把 Python builtin 映射到 MLIR op 创建函数。这里是 Python 语法和 MLIR IR 的边界。

关键 builder：

- `create_distributed_wait`
- `create_distributed_consume_token`
- `create_get_rank`
- `create_get_num_ranks`
- `create_symm_at`
- `create_notify`
- `create_extern_call`
- `create_simt_exec_region_op`
- `create_extract`
- `create_insert`

### 3.3 MLIR dialect

Distributed dialect 的关键 op 在 `include/TritonDistributed/Dialect/Distributed/IR/DistributedOps.td`：

- `distributed.wait`: 等待 signal，返回 token。
- `distributed.consume_token`: 制造数据依赖，LLVM lowering 后可擦除。
- `distributed.get_rank`: 查询当前 PE/rank。
- `distributed.get_num_ranks`: 查询 world size。
- `distributed.symm_at`: 把本地 symmetric pointer 映射到远端 pointer。
- `distributed.notify`: 更新远端 signal。
- `distributed.extern_call`: 调外部 device lib 函数。

SIMT dialect 在 `include/TritonDistributed/Dialect/SIMT/IR/SIMTOps.td`，用于表达显式 SIMT region、shared memory load/store 和 region yield。

### 3.4 TTIR -> TTGIR

`lib/Conversion/TritonDistributedToTritonGPU/TritonDistributedToTritonGPU.cpp` 在 Triton 原有 TTIR->TTGIR 逻辑上扩展 distributed/simt 支持。

需要关注两个点：

- distributed op 在布局转换中保持合法或被转换到后端可处理形态。
- SIMT region 中的 tensor 会被转成 shared memory `MemDescType`，后续 `extract/insert` 会变成显式 shared load/store。

### 3.5 后端 lowering

NVIDIA 路径在 `lib/Conversion/TritonDistributedToLLVM/NVIDIA/DistributedOpToLLVM.cpp`。

典型映射：

```text
rank       -> nvshmem_my_pe
num_ranks  -> nvshmem_n_pes
symm_at    -> nvshmem_ptr
wait       -> inline PTX polling loop
notify     -> remote store/atomic 或 nvshmemx_signal_op
extern_call -> device external symbol call
```

AMD 路径在 `lib/Conversion/TritonDistributedToLLVM/AMD/DistributedOpToLLVM.cpp`，主要映射到 ROCSHMEM/MORI wrapper。`wait` 会 lower 成 atomic load loop + barrier。

METAX/MACA 路径存在，但当前更适合作为平台扩展参考，实际能力需要逐 kernel 验证。

## 4. Runtime 生命周期

一个分布式 kernel 的生命周期可以拆成：

```text
host launcher
  -> initialize_distributed
  -> initialize SHMEM backend
  -> allocate symmetric buffers
  -> @triton_dist.jit compile
  -> inject SHMEM extern libs
  -> backend lowering
  -> post compile module init
  -> kernel launch
  -> wait/notify on device
```

### 4.1 初始化

`initialize_distributed` 负责：

- 读取 rank 环境变量。
- 设置当前设备。
- 初始化 torch distributed process group。
- 初始化 TP group。
- 初始化 NVSHMEM/ROCSHMEM/MORI。
- 设置随机种子。

B200 上接入前要明确：

- 进程启动方式是否固定，是否使用 `torchrun`。
- 每节点 GPU 数是否等于 `LOCAL_WORLD_SIZE`。
- 多节点 rank 到 NIC rail 的映射是否稳定。
- 是否需要独立 TP/EP/PP/DP group。

### 4.2 symmetric buffer

EP 和 overlapping kernel 通常需要多类 buffer：

- payload buffer: token、hidden states、partial GEMM output。
- signal buffer: per rank、per tile、per phase 的 ready flag。
- barrier/counter buffer: 统计多个 producer 的完成状态。
- metadata buffer: split、offset、routing map、scale。
- scratch buffer: reorder、quant、temporary reduction。

Hybrid-EP 的公开设计也强调了 registered/global buffer 与 normal buffer 的区别。对于 Triton-distributed，最接近的概念是 SHMEM symmetric tensor。后续接入 NCCL EP 或 NCCL Device API 时，需要把这两套内存生命周期对齐。

### 4.3 post compile module init

NVSHMEM device code 不是普通 CUDA kernel 里天然可用的符号。`triton_dist.jit` 编译后会根据符号检测和 backend 执行 module init。CUDA 路径需要确保：

- NVSHMEM host runtime 已初始化。
- 编译出的 module 中包含对应 device symbol。
- module init 在 launch 前完成。
- wrapper/nvlink 路径和当前 NVSHMEM 版本兼容。

这也是接入 NCCL Device API 时要特别小心的地方：device communicator、window、requirements、host registration、module symbol/link 都需要有明确生命周期。

## 5. 写一个最小 overlapping kernel 的思维模型

第一版不要直接写复杂 AG+GEMM。建议先写一个“producer 写数据，consumer 等 signal 后读取”的最小 kernel。本仓库已经给出可运行脚本：

```bash
source ./scripts/setenv.sh
bash ./scripts/launch.sh tutorials/11-minimal-overlapping-kernel.py
```

这个脚本是 intra-node / NVSHMEM 示例，至少需要 2 个 rank。每个 rank 把自己的 chunks 写到下一个 rank 的 symmetric mailbox，同时 consumer CTAs 等待上一个 rank 发来的 signal，并把 mailbox 里的 chunks 拷贝到本地 output。最后用 `torch.distributed.all_gather` 生成 golden，验证 `output == input[(rank - 1 + world_size) % world_size]`。

核心 kernel 在 `tutorials/11-minimal-overlapping-kernel.py`：

```python
@triton_dist.jit
def minimal_overlap_kernel(
    rank: tl.constexpr,
    world_size: tl.constexpr,
    input_ptr,
    mailbox_ptr,
    signal_ptr,
    output_ptr,
    NUM_CHUNKS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUM_PRODUCER_CTAS: tl.constexpr,
    NUM_CONSUMER_CTAS: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)

    if pid < NUM_PRODUCER_CTAS:
        dst_rank = (rank + 1) % world_size
        for chunk_id in range(pid, NUM_CHUNKS, NUM_PRODUCER_CTAS):
            data = tl.load(input_ptr + chunk_id * BLOCK_SIZE + offs)
            remote_mailbox = dl.symm_at(mailbox_ptr, dst_rank)
            tl.store(remote_mailbox + chunk_id * BLOCK_SIZE + offs, data)
            __syncthreads()
            libshmem_device.fence()
            dl.notify(signal_ptr + chunk_id, dst_rank, signal=1, sig_op="set", comm_scope="intra_node")
    elif pid < NUM_PRODUCER_CTAS + NUM_CONSUMER_CTAS:
        consumer_pid = pid - NUM_PRODUCER_CTAS
        for chunk_id in range(consumer_pid, NUM_CHUNKS, NUM_CONSUMER_CTAS):
            token = dl.wait(signal_ptr + chunk_id, 1, "gpu", "acquire", waitValue=1)
            mailbox_ptr = dl.consume_token(mailbox_ptr, token)
            data = tl.load(mailbox_ptr + chunk_id * BLOCK_SIZE + offs)
            tl.store(output_ptr + chunk_id * BLOCK_SIZE + offs, data)
```

这个例子的重点是依赖结构：

- payload 和 signal 是分开的。
- signal 只表示某个 chunk ready。
- producer CTA 通过 `symm_at(mailbox_ptr, dst_rank)` 写远端 mailbox。
- producer 写完 payload 后执行 fence，再 `notify` 远端 signal。
- consumer CTA 在本地 `signal_ptr + chunk_id` 上 `wait`。
- `wait` 返回 token，`consume_token` 把 mailbox load 和 wait 绑定。
- producer 与 consumer 在同一个 kernel 中用不同 CTA 集合执行，因此具备通信/计算重叠的基本形态。

验证阶梯：

1. 单机 2 GPU，固定数据。
2. 8 GPU，所有 rank 轮转 peer。
3. 改成 per tile 多 signal。
4. 加入不同 semantic/scope。
5. 用 Nsight Systems 看 wait 是否阻塞在预期位置。

## 6. AG+GEMM 深入

### 6.1 Baseline

普通路径：

```text
input shard
  -> NCCL allgather
  -> gathered input
  -> GEMM
```

问题是 GEMM 只能在完整 allgather 后开始。事实上，GEMM 的 K/N/M tile 只依赖某些 rank shard。只要对应 shard 到达，就可以先算那部分 tile。

### 6.2 Triton-distributed 路径

AG+GEMM 可以拆成：

```text
local copy
  -> signal local shard ready
  -> remote put/pull or low-latency transfer
  -> per rank/chunk signal
  -> GEMM consumer wait chunk
  -> consume_token
  -> compute tile
```

源码重点看 `python/triton_dist/kernels/nvidia/allgather_gemm.py` 和 `tutorials/07-overlapping-allgather-gemm.py`。

### 6.3 intra-node

单机 B200 上重点是 NVLink5/NVSwitch。NVIDIA 公开规格显示 Blackwell 对应第五代 NVLink，单 GPU NVLink 带宽级别为 1.8 TB/s；NVL72 的聚合带宽则是 rack-scale 设计背景。对 HGX B200 x8，我们先把它作为单节点 NVSwitch/NVLink domain 来验证：

- P2P load/store 是否可用。
- NVLS/multimem 能否走通。
- copy engine collective 是否能减少 SM 占用。
- signal granularity 过细时的开销。
- allgather shard 的 layout 是否适合后续 GEMM tile。

### 6.4 inter-node

多节点上需要把通信拆成 intra-node 和 inter-node：

```text
rank local shard
  -> inter-node send to same rail or target node
  -> intra-node broadcast/scatter
  -> signal receivers
  -> GEMM consume
```

论文里的 LL protocol 思路是把小数据和 flag 绑定，接收侧 spin wait flag。它适合小 message / decode 场景，但会增加 metadata 或 flag 开销。B200 多机上需要对比：

- NVSHMEM built-in。
- NCCL allgather。
- NCCL Device API LL 风格。
- 自定义 Triton-distributed LL protocol。

### 6.5 AG+GEMM 调优项

- `BLOCK_M/N/K`。
- rank shard 顺序。
- swizzle 顺序。
- signal 粒度。
- communication SM 数。
- GEMM persistent/non-persistent。
- stream 依赖和 CUDA graph 捕获。
- B200 上 tensor core tile 与通信 tile 的匹配。

## 7. GEMM+RS 深入

GEMM+RS 比 AG+GEMM 更难，因为 output 不只是到达，还要完成 reduction。

典型拆分：

```text
GEMM producer
  -> partial output per tile
  -> intra-node scatter
  -> cross-node P2P
  -> local reduction
  -> final reduction
  -> output shard
```

源码重点看 `python/triton_dist/kernels/nvidia/gemm_reduce_scatter.py` 和 `tutorials/08-overlapping-gemm-reduce-scatter.py`。

### 7.1 为什么 resource partition 关键

论文中强调，overlapping 的目标不是把每个子任务独立优化到极限，而是让所有 async-task 尽量同时完成。对 GEMM+RS，常见资源包括：

- GEMM SM。
- P2P/RDMA SM。
- intra-node scatter copy engine。
- local reduction SM。
- final reduction SM。

如果 GEMM 很快但 reduction 慢，SM 留太多给 GEMM 反而没有收益。如果 P2P SM 太少，跨节点数据晚到，后续 reduction 会空转。如果 signal 粒度太粗，无法早开始 reduction；太细，则 signal overhead 吃掉收益。

### 7.2 B200 上的优先验证

- 单机 8 GPU：copy engine scatter 是否真的不干扰 GEMM。
- 单机 8 GPU：NVLink/NVSwitch 下 remote atomic 或 multimem reduce 是否可用。
- 多机：跨节点 P2P 与本地 reduction 的 overlap。
- 多机：NIC rail 是否均衡。
- 多机：NCCL Device API GIN/CE collective 是否能替换部分 SHMEM 路径。

### 7.3 与 FLUX/NCCL baseline 的比较方式

不要只比 end-to-end latency，还要拆：

- GEMM-only latency。
- communication-only latency。
- reduction-only latency。
- overlap 后 wall time。
- signal wait time。
- SM occupancy。
- CE/NIC usage。

Triton-distributed 的优势来自更细粒度依赖表达和调度，而不是单个 GEMM kernel 必然比 cuBLAS/CUTLASS 快。

## 8. AllToAll / EP / MoE 深入

### 8.1 MoE forward 里的通信

MoE EP 的核心流程：

```text
hidden states
  -> router / topk
  -> token permutation
  -> dispatch tokens to expert owner ranks
  -> local expert GroupGEMM
  -> combine results back to original token order
```

通信难点：

- token 到 expert 的映射是动态的。
- 不同 expert 可能冷热不均。
- topk 需要 combine 时做 weighted reduction。
- dispatch/combine 通常既需要数据搬运，也需要 metadata 搬运。
- inference decode 小 batch 重 latency，training/prefill 大 batch 重 bandwidth。

### 8.2 Triton-distributed 当前路径

相关源码：

- `python/triton_dist/layers/nvidia/ep_a2a_layer.py`
- `python/triton_dist/layers/nvidia/ep_a2a_fused_layer.py`
- `python/triton_dist/layers/nvidia/ep_moe.py`
- `python/triton_dist/function/nvidia/ep_moe_fused.py`
- `tutorials/04-deepseek-infer-all2all.py`

已有设计特点：

- 大量 symmetric buffer 用于 token、scale、split、signal、metadata。
- dispatch/combine 通过 NVSHMEM one-sided transfer 完成。
- fused path 会把 EP communication 与 group GEMM/activation/grad path 串起来。
- 部分路径强调 intra-node，跨节点能力需要按具体 kernel 验证。

### 8.3 DeepEP / Hybrid-EP / NCCL EP 对照

DeepEP 和 Hybrid-EP 都是专用 EP 通信库思路，目标是把 dispatch/combine 做到接近硬件上限。Hybrid-EP 公开资料强调：

- dispatch 和 combine 是两个核心 operator。
- 利用 NVLink 与 RDMA 混合网络。
- 将数据切成细粒度 chunks，并通过流水线隐藏路由和通信延迟。
- 尽量减少 SM 占用，把更多 SM 留给计算。
- 使用 registered/global buffer，初始化阶段完成内存注册和句柄交换。
- 对动态 token 数使用 worst-case preallocation 来减少运行时同步。

NCCL EP 论文提出统一的 `dispatch` / `combine` API，并区分：

- LL mode：面向小 batch decode，关注 latency。
- HT mode：面向大 batch training/prefill，关注 throughput。

这与我们在 B200 上的开发路线高度匹配。

### 8.4 EP 接口边界

后续接入 NCCL EP 类能力时，建议把接口边界固定为：

```text
inputs:
  hidden_states
  expert_ids / topk_ids
  topk_weights
  routing_map or token_to_rank
  mode: dispatch or combine
  precision: BF16 / FP8 / MXFP8
  max_tokens / capacity

metadata:
  token_counts
  split_prefix
  send_offsets
  recv_offsets
  expert_offsets
  scale_offsets

buffers:
  registered/symmetric payload buffer
  scale buffer
  signal buffer
  scratch buffer
  output buffer

runtime:
  rank/world/local_world
  communicator/window/device_comm
  CUDA stream
  CUDA graph capture policy
```

### 8.5 推理 LL 与训练 HT

LL decode：

- token 数少。
- latency p50/p99 最重要。
- 适合 direct mesh、double buffer、轻量 metadata。
- signal 和 launch overhead 很敏感。
- CUDA graph replay 价值高。

HT training/prefill：

- token 数大。
- bandwidth 和 SM 占用更重要。
- 适合 hierarchical aggregation。
- 可以接受更复杂的 preprocessing。
- 更需要处理 hot expert 和 load imbalance。

## 9. B200 接入指南

本教程默认目标是：

```text
local baseline: HGX B200 x8
scale-out: multi-node B200/HGX or GB200-like topology
```

### 9.1 单机 HGX B200 x8 检查清单

硬件/驱动：

- `nvidia-smi` 能看到 8 张 B200。
- `nvidia-smi topo -m` 显示 NVLink/NVSwitch 连通。
- GPU P2P access 可用。
- NVLink counters 可读。
- CUDA driver/runtime 与 PyTorch/Triton/NVSHMEM/NCCL 版本匹配。

通信能力：

- NVSHMEM init 成功。
- symmetric tensor 分配和远端访问成功。
- NCCL 单机 allreduce/allgather 正确。
- NCCL Device API requirements/window 初始化可行。
- NVLS/multimem/LSA capability 按 NCCL docs 检测。

性能基线：

- HBM bandwidth。
- GEMM-only。
- NCCL allgather / reduce-scatter / all-to-all。
- NVSHMEM put/get/signal microbench。
- Triton-distributed tutorials 01/02/05/07/08。

### 9.2 多机 B200 检查清单

网络：

- IB 或 RoCE 设备可见。
- GDR 可用，DMA-BUF 或 nvidia-peermem 配置正确。
- NIC rail 与 GPU locality 匹配。
- MTU、RoCE PFC/ECN 或 IB fabric 配置正确。
- 多节点时钟和 launcher 环境一致。

通信：

- NCCL multi-node allreduce/alltoall 正确。
- NVSHMEM multi-node init 正确。
- small message latency 基线。
- large message bandwidth 基线。
- 多节点 signal wait 不出现异常 tail。

拓扑策略：

- 同节点优先 NVLink/NVSwitch。
- 跨节点按 rail 聚合或同 rail 直连。
- LL mode 避免过多 host 交互。
- HT mode 尽量 hierarchical aggregation。

### 9.3 推荐诊断命令

```bash
nvidia-smi
nvidia-smi topo -m
nvidia-smi nvlink --status
ibv_devinfo
ibstat
lsmod | grep -E 'nvidia_peermem|nv_peer_mem'
env | grep -E 'NCCL|NVSHMEM|CUDA|TORCH|TRITON'
```

NCCL 侧建议保留这些日志维度：

```bash
NCCL_DEBUG=INFO
NCCL_DEBUG_SUBSYS=INIT,GRAPH,NET,COLL
```

具体环境变量应按集群网络和 NCCL/NVSHMEM 版本调整，不要在教程里硬编码成唯一方案。

### 9.4 B200 上优先验证的路径

1. `tutorials/01-distributed-notify-wait.py`
2. `tutorials/02-intra-node-allgather.py`
3. `tutorials/05-intra-node-reduce-scatter.py`
4. `tutorials/07-overlapping-allgather-gemm.py`
5. `tutorials/08-overlapping-gemm-reduce-scatter.py`
6. `tutorials/04-deepseek-infer-all2all.py`
7. EP layer/fused EP MoE path。

每一步都应先固定 shape、固定 routing seed，再打开随机 routing 和 hot expert skew。

## 10. NCCL EP 类工作接入设计

### 10.1 路线 A：外部 op 封装，推荐 v1

目标：

```text
NCCL EP / Hybrid-EP op
  -> PyTorch/C++ extension
  -> Triton-distributed layer 调用
  -> Triton-distributed 保留 GEMM/GroupGEMM/activation/reduction fusion
```

优点：

- 改动面小。
- 不碰 Triton MLIR lowering。
- 可以快速比较 NVSHMEM A2A 与 NCCL EP/Hybrid-EP。
- 方便在 B200 上做真实 benchmark。

需要新增或整理：

- C++/Python binding。
- EP context 管理。
- registered buffer allocator。
- stream/CUDA graph policy。
- MoE layer 中的 dispatcher abstraction。

建议接口：

```python
class EpDispatcher:
    def dispatch(hidden, expert_ids, expert_weights, *, stream, mode):
        ...

    def combine(expert_output, metadata, *, stream, mode):
        ...
```

Triton-distributed 现有 EP context 可以先作为适配层参考，尤其是 `python/triton_dist/function/nvidia/common.py` 和 fused EP layer 中的 buffer 管理。

### 10.2 路线 B：runtime bridge

目标是在 Triton-distributed runtime 中管理 NCCL Device API 需要的对象：

```text
host:
  ncclComm
  device communicator
  symmetric window
  requirements
  registered buffer

device:
  extern_call or new primitive
  call NCCL Device API functions
```

优点：

- 保留 Triton kernel 内 compute-comm fusion。
- 可以逐步把某些 SHMEM primitive 替换为 NCCL Device API。
- 有机会统一 B200 上的 LSA/multimem/GIN 能力。

风险：

- NCCL Device API ABI 和 linker 细节要稳定。
- Triton JIT extern lib 注入路径需要扩展。
- module init 与 communicator/window lifetime 要严格管理。
- CUDA graph capture 与 replay 需要专门验证。

适合先做的最小功能：

- 只支持单机 B200。
- 只注册一个 symmetric window。
- 只实现 device-side P2P load/store 或 barrier。
- 暂不实现完整 EP dispatch/combine。

### 10.3 路线 C：compiler-native NCCL backend

目标是让 compiler lowering 直接把部分 distributed op lower 到 NCCL Device API：

```text
distributed.symm_at / wait / notify / extern_call
  -> NCCL Device API dialect or lowering patterns
  -> backend-specific LLVM/NVVM calls
```

长期收益：

- API 统一。
- kernel 源码不用显式选择 SHMEM/NCCL backend。
- 编译器可以根据 topology、scope、semantic 自动选择 NVSHMEM/NCCL/multimem。

风险：

- 改动最大。
- 需要设计新的 backend abstraction。
- 需要处理 NCCL 版本差异。
- 需要和 Triton 上游更新长期兼容。

建议作为长期路线，而不是 B200 bring-up 的第一步。

### 10.4 三条路线对比

| 路线 | 改动面 | 首次验证速度 | 性能潜力 | 风险 | 推荐阶段 |
| --- | --- | --- | --- | --- | --- |
| A 外部 op | 小 | 快 | 高，取决于外部库 | 低 | v1 |
| B runtime bridge | 中 | 中 | 很高 | 中 | v2 |
| C compiler-native | 大 | 慢 | 最高 | 高 | 长期 |

## 11. MegaKernel / AOT / little_kernel

### 11.1 MegaKernel

`python/triton_dist/mega_triton_kernel` 把多个 op 变成 task graph，再生成一个大 Triton kernel。

关键组件：

- `core/graph.py`: 记录 node、tensor producer、task dependency。
- `core/task_base.py`: task id、dependency、input/output tiling。
- `core/scheduler.py`: work queue、scoreboard、task dependency optimization。
- `core/code_generator.py`: 生成 `MEGA_TRITON_KERNEL`。
- `kernels/task_context.py`: device 侧 task desc 和 scoreboard。

与 EP 的关系：

- decode pipeline 中 attention、MLP、MoE、communication 可以形成统一 task graph。
- EP dispatch/combine 的 metadata 和 scoreboard 可以作为 task dependency。
- 适合在基础 EP kernel 稳定后再尝试。

### 11.2 AOT

AOT 路径在 `python/triton_dist/tools/compile_aot.py` 和 `python/triton_dist/tools/runtime/triton_aot_runtime.cc`。

用途：

- 将稳定 kernel 编译成 cubin。
- 生成 C header/source。
- 生成 pybind 注册代码。
- 避免部署时反复 JIT。
- 更容易控制 B200 生产环境的版本一致性。

对 NCCL EP 接入：

- 如果 v1 外部 op 稳定，可以同时 AOT Triton compute kernel。
- 如果 v2/v3 引入 device API extern symbol，AOT linker/runtime 也要扩展。

### 11.3 little_kernel

`python/little_kernel` 是独立 Python DSL，生成 CUDA C++/inline PTX 并通过 nvcc 编译。

适合：

- 验证极细粒度 PTX 指令。
- 做 NCCL/SHMEM 之外的通信原型。
- 对比 Triton lowering 生成代码与手写 PTX 行为。

不适合：

- 直接替代 Triton-distributed 主线。
- 作为第一版 EP 接入的主路径。

## 12. 验证与调优闭环

### 12.1 Correctness 阶梯

1. 单 rank fallback。
2. 2 GPU P2P。
3. 8 GPU B200 intra-node。
4. 2 node B200 multi-node。
5. 随机 routing MoE。
6. hot expert skew。
7. CUDA graph capture/replay。
8. 长时间压力测试。

每一级都要验证：

- 输出数值。
- buffer 越界。
- signal/counter 重置。
- rank 间 metadata 一致。
- stream 同步正确。
- graph replay 不使用失效 pointer。

### 12.2 Performance 指标

基础指标：

- latency p50/p90/p99。
- throughput tokens/s。
- achieved NVLink bandwidth。
- NIC bus bandwidth。
- algorithm bandwidth。
- HBM bandwidth。
- SM occupancy。
- copy engine usage。
- signal wait time。
- kernel launch 或 graph replay latency。

EP 专用指标：

- dispatch latency。
- combine latency。
- preprocessing latency。
- token imbalance。
- hot expert penalty。
- worst-case buffer utilization。
- FP8 quant/dequant overhead。

### 12.3 工具

- Nsight Systems：看 stream、copy engine、kernel overlap、CUDA graph replay。
- Nsight Compute：看 SM occupancy、memory throughput、warp stall、shared memory。
- NCCL profiler / inspector：看 collective、network、topology、device API 行为。
- `nvidia-smi topo -m`：看 GPU/NIC locality。
- NVLink counters：看链路利用率。
- Triton-distributed autotune cache：看 shape/config 选择。

### 12.4 分布式 autotune 注意点

普通 Triton autotune 只需要反复跑一个 kernel。overlapping kernel 不一样：

- 每次 profile 前要重置信号和 barrier。
- 要 profile 整个 target function，而不是只 profile 某个 kernel。
- 多 rank 必须选择一致的 best config。
- tuning 不能破坏通信同步条件。

源码看 `python/triton_dist/tune.py` 和 `python/triton_dist/autotuner.py`。

## 13. 开发 Checklist

### 13.1 新 primitive checklist

- Python API 是否放在 `triton_dist.language`。
- C++ builder 是否有 pybind。
- MLIR op 是否有类型和 verifier。
- memory effect 是否正确。
- TTIR->TTGIR 是否合法。
- NVIDIA lowering 是否实现。
- AMD/METAX 是否需要 stub 或报错。
- JIT extern lib 是否需要新增。
- 单元测试是否覆盖 IR 和 lowering。

### 13.2 新 backend lowering checklist

- device symbol 名称是否稳定。
- pointer address space cast 是否正确。
- memory semantic/scope 是否正确。
- wait loop 是否有合理 barrier。
- signal op 是否只由必要线程执行。
- inter-node 和 intra-node 是否分支清晰。
- extern lib/link/module init 是否完整。

### 13.3 新 EP kernel checklist

- routing metadata 格式固定。
- token count/split/offset 一致。
- dispatch/combine 都有 correctness test。
- BF16/FP8 scale buffer 生命周期清晰。
- symmetric/registered buffer 不重复分配。
- worst-case preallocation 大小可解释。
- 支持 CUDA graph 或明确不支持。
- single-node 与 multi-node 路径分离验证。

### 13.4 B200 performance checklist

- GEMM-only baseline。
- NCCL allgather/RS/A2A baseline。
- NVSHMEM put/get/signal baseline。
- Triton-distributed AG+GEMM/GEMM+RS baseline。
- EP dispatch/combine latency。
- small batch LL。
- large batch HT。
- NVLink/NIC 利用率。
- SM/CE 资源分配。
- p99 和 long tail。

### 13.5 多机稳定性 checklist

- rank 到 GPU/NIC 绑定固定。
- 网络异常时能 fail fast。
- signal buffer 每轮重置。
- hot expert skew 不死锁。
- 所有 rank 对 metadata 的理解一致。
- 不依赖 host 读取 GPU 动态 shape，或有明确同步点。
- 长时间运行无内存泄漏。

## 14. 已有能力、需验证能力、可借鉴能力、长期路线

### Triton-distributed 已有能力

- Python 层表达 distributed primitive。
- MLIR distributed/simt dialect。
- NVIDIA NVSHMEM lowering。
- AMD ROCSHMEM/MORI lowering。
- SHMEM extern lib 注入和 module init。
- AG+GEMM、GEMM+RS、AllToAll、MoE 相关 kernel/layer。
- 分布式 autotune。
- MegaKernel 和 AOT 辅助路径。

### B200 上需要验证的能力

- NVSHMEM 与当前 CUDA/driver/NVSHMEM 版本兼容。
- NVLink5/NVSwitch 下 P2P/LSA/multimem/NVLS 能力。
- copy engine collective 是否适合替换部分 intra-node copy。
- 多机 GDR、NIC rail、IB/RoCE 配置。
- B200 上 signal wait 和 remote atomic 的真实延迟。
- CUDA graph capture/replay 与 SHMEM/NCCL device communication 的兼容性。

### NCCL Device API / NCCL EP 可借鉴能力

- symmetric window 生命周期。
- device communicator。
- LSA / Multimem / GIN 三类 transport abstraction。
- LL 与 HT 双模式。
- dispatch/combine API 边界。
- registered buffer 与 normal buffer 分离。
- worst-case preallocation 避免 runtime host sync。
- topology-aware runtime。

### 长期 compiler-native 改造路线

1. 先做外部 op，拿到 B200 真实性能基线。
2. 抽象 EP dispatcher interface，让 NVSHMEM、NCCL EP、Hybrid-EP 可互换。
3. 在 runtime 中引入 NCCL Device API bridge。
4. 只为一个最小 primitive 做 NCCL backend lowering。
5. 扩展到 dispatch/combine 或 all-to-all。
6. 把 topology、scope、semantic 纳入 compiler/backend 选择。

## 15. 推荐执行顺序

第一阶段：文档和基线。

- 打开 `triton-distributed-architecture-b200-ep.drawio`。
- 按本文 1-4 章熟悉模型和源码。
- 在现有机器上跑不依赖多机的单元测试或静态检查。

第二阶段：B200 单机 bring-up。

- 跑 notify/wait。
- 跑 intra-node allgather/reduce-scatter。
- 跑 AG+GEMM/GEMM+RS。
- 建立 NCCL/NVSHMEM/Triton-distributed 三套 baseline。

第三阶段：EP v1。

- 抽象 dispatcher interface。
- 将 NCCL EP/Hybrid-EP 作为外部 op 接入。
- 保留 Triton-distributed GroupGEMM/activation/reduction。
- 对比 dispatch/combine latency 与 end-to-end MoE。

第四阶段：多机。

- 验证 IB/RDMA/GDR/NIC rail。
- 对比 LL/HT。
- 加入 hot expert skew。
- 看 p99 tail。

第五阶段：runtime bridge 或 compiler-native。

- 在 v1 性能和接口稳定后再做。
- 先从单个 device API primitive 开始。
- 避免一开始就重写 lowering 全栈。

## 16. 最小落地目标

如果只选一个最小目标，建议是：

```text
在 HGX B200 x8 上：
  1. 跑通 Triton-distributed existing EP A2A 或 all-to-all tutorial。
  2. 抽象 EpDispatcher。
  3. 接入一个 NCCL EP / Hybrid-EP dispatch-combine 外部 op。
  4. 保留现有 GroupGEMM。
  5. 比较 Triton-distributed NVSHMEM A2A 与 NCCL EP/Hybrid-EP。
  6. 输出 latency、bandwidth、SM usage、p99、CUDA graph replay 结果。
```

这个目标足够小，可以尽快拿到 B200 上真实数据；同时它保留了后续向 runtime bridge 和 compiler-native backend 演进的空间。
