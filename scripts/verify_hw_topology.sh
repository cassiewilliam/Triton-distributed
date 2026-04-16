#!/bin/bash
# HGX B200 x8 硬件拓扑验证脚本
# 用于对比 draw.io 第 14 页拓扑图与实际硬件
# 使用方法: bash scripts/verify_hw_topology.sh

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
NC='\033[0m'
PASS=0
FAIL=0

check() {
    local desc="$1"
    local actual="$2"
    local expected="$3"
    if echo "$actual" | grep -qF "$expected"; then
        echo -e "  ${GREEN}[PASS]${NC} $desc"
        ((PASS++))
    else
        echo -e "  ${RED}[FAIL]${NC} $desc"
        echo -e "    expected: $expected"
        echo -e "    actual:   $actual"
        ((FAIL++))
    fi
}

echo "=========================================="
echo "HGX B200 x8 硬件拓扑验证"
echo "=========================================="
echo ""

echo "--- 1. GPU 数量与型号 ---"
GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l)
check "GPU 数量 = 8" "$GPU_COUNT" "8"
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
check "GPU 型号 = B200" "$GPU_NAME" "B200"

echo ""
echo "--- 2. GPU Bus-ID ---"
declare -A EXPECTED_BUS=(
    [0]="00000000:17:00.0"
    [1]="00000000:3D:00.0"
    [2]="00000000:60:00.0"
    [3]="00000000:70:00.0"
    [4]="00000000:98:00.0"
    [5]="00000000:BB:00.0"
    [6]="00000000:DD:00.0"
    [7]="00000000:ED:00.0"
)
for i in $(seq 0 7); do
    ACTUAL_BUS=$(nvidia-smi --query-gpu=gpu_bus_id --format=csv,noheader 2>/dev/null | sed -n "$((i+1))p" | tr -d ' ')
    check "GPU$i Bus-ID" "$ACTUAL_BUS" "${EXPECTED_BUS[$i]}"
done

echo ""
echo "--- 3. NVLink 拓扑 (NV18 全互联) ---"
TOPO=$(nvidia-smi topo -m 2>/dev/null | head -10)
NV18_COUNT=$(echo "$TOPO" | grep -o "NV18" | wc -l)
check "NV18 连接数 >= 56 (8*7=56)" "$NV18_COUNT" "56"

echo ""
echo "--- 4. PCIe Gen5 x16 ---"
PCIE_INFO=$(lspci -s 17:00.0 -vvv 2>/dev/null | grep "LnkSta:" | head -1)
check "GPU0 PCIe Speed 32GT/s" "$PCIE_INFO" "32GT/s"
check "GPU0 PCIe Width x16" "$PCIE_INFO" "Width x16"

echo ""
echo "--- 5. RDMA NIC 接口与 IP ---"
declare -A EXPECTED_NIC_IP=(
    [ens123np0]="10.52.107.34"
    [ens122np0]="10.52.106.34"
    [ens121np0]="10.52.105.34"
    [ens120np0]="10.52.104.34"
    [ens116np0]="10.52.100.34"
    [ens117np0]="10.52.101.34"
    [ens118np0]="10.52.102.34"
    [ens119np0]="10.52.103.34"
)
for iface in ens123np0 ens122np0 ens121np0 ens120np0 ens116np0 ens117np0 ens118np0 ens119np0; do
    ACTUAL_IP=$(ifconfig "$iface" 2>/dev/null | grep 'inet ' | awk '{print $2}')
    check "$iface IP" "$ACTUAL_IP" "${EXPECTED_NIC_IP[$iface]}"
done

echo ""
echo "--- 6. RDMA NIC PCI 地址 (GPU-NIC PIX 配对) ---"
declare -A EXPECTED_NIC_PCI=(
    [ens123np0]="18:00.0"
    [ens122np0]="3E:00.0"
    [ens121np0]="5F:00.0"
    [ens120np0]="71:00.0"
    [ens116np0]="97:00.0"
    [ens117np0]="BA:00.0"
    [ens118np0]="DC:00.0"
    [ens119np0]="EE:00.0"
)
for iface in ens123np0 ens122np0 ens121np0 ens120np0 ens116np0 ens117np0 ens118np0 ens119np0; do
    ACTUAL_PCI=$(readlink -f /sys/class/net/"$iface"/device 2>/dev/null | grep -oE '[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9]$')
    check "$iface PCI" "$ACTUAL_PCI" "${EXPECTED_NIC_PCI[$iface]}"
done

echo ""
echo "--- 7. bond0 配置 ---"
BOND_MODE=$(cat /proc/net/bonding/bond0 2>/dev/null | grep "Bonding Mode" | head -1)
check "bond0 mode = LACP" "$BOND_MODE" "802.3ad"
BOND_SLAVE1=$(cat /proc/net/bonding/bond0 2>/dev/null | grep "Slave Interface" | head -1)
check "bond0 slave 1 = eth2" "$BOND_SLAVE1" "eth2"
BOND_SLAVE2=$(cat /proc/net/bonding/bond0 2>/dev/null | grep "Slave Interface" | tail -1)
check "bond0 slave 2 = eth3" "$BOND_SLAVE2" "eth3"
BOND_IP=$(ifconfig bond0 2>/dev/null | grep 'inet ' | awk '{print $2}')
check "bond0 IP" "$BOND_IP" "10.77.188.34"

echo ""
echo "--- 8. InfiniBand ---"
IB_COUNT=$(ls /sys/class/net/ 2>/dev/null | grep -c "^ibs")
check "IB 端口数 >= 4" "$IB_COUNT" "4"
if command -v ibstat &>/dev/null; then
    IB_RATE=$(ibstat mlx5_1 2>/dev/null | grep "Rate:" | head -1 | awk '{print $2}')
    check "IB HDR Rate = 100" "$IB_RATE" "100"
fi

echo ""
echo "--- 9. CPU ---"
CPU_MODEL=$(cat /proc/cpuinfo | grep 'model name' | head -1)
check "CPU = Xeon 6767P" "$CPU_MODEL" "6767P"
CPU_COUNT=$(cat /proc/cpuinfo | grep '^processor' | wc -l)
check "总逻辑核心 = 256" "$CPU_COUNT" "256"

echo ""
echo "--- 10. 内存 ---"
MEM_TOTAL=$(free -h | grep Mem | awk '{print $2}')
check "总内存 ~ 3.9Ti" "$MEM_TOTAL" "Ti"

echo ""
echo "--- 11. MTU ---"
BOND_MTU=$(cat /sys/class/net/bond0/mtu 2>/dev/null)
check "bond0 MTU = 9000" "$BOND_MTU" "9000"
ENS_MTU=$(cat /sys/class/net/ens123np0/mtu 2>/dev/null)
check "ens123np0 MTU = 9000" "$ENS_MTU" "9000"

echo ""
echo "--- 12. Driver / CUDA ---"
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)
check "Driver version" "$DRIVER" "580"
CUDA_VER=$(nvidia-smi 2>/dev/null | grep "CUDA Version" | awk '{print $NF}')
check "CUDA version" "$CUDA_VER" "13.0"

echo ""
echo "=========================================="
echo -e "结果: ${GREEN}PASS=$PASS${NC}  ${RED}FAIL=$FAIL${NC}"
echo "=========================================="

if [ $FAIL -gt 0 ]; then
    echo -e "${YELLOW}有 $FAIL 项不匹配, 请检查 draw.io 图是否需要更新${NC}"
    exit 1
else
    echo -e "${GREEN}所有检查项通过, draw.io 拓扑图与实际硬件一致${NC}"
fi
