# src 文件夹清理报告 - MI 算法专用

## 📋 清理概述

本次清理专注于保留 MI（互信息）算法相关的核心代码，移除原始 AdaptThink 的冗余代码和工具脚本。

**清理日期**: 2025-10-20  
**清理目标**: 简化代码结构，专注于 MI 层次化奖励算法

---

## 🗂️ 文件结构（清理后）

```
src/
├── config/                          # 配置文件目录
├── tools/                           # 工具脚本（已隔离）
│   ├── __init__.py
│   ├── adapt_think_rm.py           # 旧的奖励模型
│   ├── adapt_think_reward_manager.py  # 简单奖励管理器（已弃用）
│   ├── preprocess_dataset.py       # 数据预处理工具
│   ├── presampling_ref_responses.py  # 预采样工具
│   ├── model_merger.py             # 模型合并工具
│   ├── postprocess_ref_results.py  # 后处理工具
│   └── get_ref_results.py          # 获取参考结果工具
│
├── main_ppo.py                      # ✅ 训练入口
├── mutual_information_computer.py   # ✅ MI 计算核心
├── mi_hierarchical_reward_manager.py  # ✅ MI 层次化奖励管理
├── adapt_think_ray_trainer.py       # ✅ 训练主循环
├── adapt_think_fsdp_workers.py      # ✅ FSDP workers
├── adapt_think_vllm_rollout.py      # ✅ vLLM rollout
├── adapt_think_dp_actor.py          # ✅ DP actor
├── adapt_think_core_algos.py        # ✅ 核心算法（PPO）
└── adapt_think_metric_utils.py      # ✅ 指标工具
```

---

## 🔧 主要改动

### 1. 工具脚本隔离（tools/ 目录）

**移动的文件**:
- `adapt_think_rm.py` → `tools/adapt_think_rm.py`
- `preprocess_dataset.py` → `tools/preprocess_dataset.py`
- `presampling_ref_responses.py` → `tools/presampling_ref_responses.py`
- `model_merger.py` → `tools/model_merger.py`
- `postprocess_ref_results.py` → `tools/postprocess_ref_results.py`
- `get_ref_results.py` → `tools/get_ref_results.py`
- `adapt_think_reward_manager.py` → `tools/adapt_think_reward_manager.py`

**理由**: 这些文件是一次性工具脚本或已弃用的代码，不应混在核心代码中。

---

### 2. Reward Manager 统一

**改动前**:
```python
# main_ppo.py 中有两个独立的 reward manager
if reward_manager_name == 'adapt_think':
    from .adapt_think_reward_manager import AdaptThinkRewardManager
    reward_manager_cls = AdaptThinkRewardManager
elif reward_manager_name == 'mi_hierarchical':
    from .mi_hierarchical_reward_manager import MIHierarchicalRewardManager
    reward_manager_cls = MIHierarchicalRewardManager
```

**改动后**:
```python
# 统一使用 MIHierarchicalRewardManager
from .mi_hierarchical_reward_manager import MIHierarchicalRewardManager
reward_manager_cls = MIHierarchicalRewardManager

# adapt_think 模式通过 enable_mi_reward=False 自动降级
if reward_manager_name == 'adapt_think':
    reward_kwargs.update({'enable_mi_reward': False})
else:
    reward_kwargs.update({'enable_mi_reward': True, ...})
```

**优势**:
- ✅ 代码更简洁，只维护一个 reward manager
- ✅ `MIHierarchicalRewardManager` 已内置降级逻辑（`_compute_basic_reward()`）
- ✅ 自动在无 MI 数据时降级到基础奖励（acc - ref_acc）

---

### 3. 配置文件更新

**run_with_mi.sh**:
```bash
# 已更新 adapt_think_rm.py 的路径
custom_reward_function.path="./src/tools/adapt_think_rm.py"
custom_reward_function.name="adapt_think_rm"
```

---

## 📊 核心文件说明

### MI 核心模块

#### 1. `mutual_information_computer.py` (919 行)
**功能**: MI 计算核心
- Worker batch 模式计算 log prob
- Worker-side KV cache（已实现但可能因 FSDP 序列化问题未启用）
- 批量计算 MI density 和 MI delta

**关键方法**:
- `compute_mi_for_responses_batch()` - 批量计算 MI
- `_compute_mi_batch_optimized()` - 优化的批量计算
- `compute_mi_for_one_sample()` - 单样本 MI 计算

#### 2. `mi_hierarchical_reward_manager.py` (801 行)
**功能**: MI 层次化奖励分配
- 响应级奖励分配（基于 MI efficiency）
- 步骤级奖励分配（基于 MI delta）
- GRPO 风格的权重归一化
- 自动降级到基础奖励（当无 MI 数据时）

**关键方法**:
- `compute_response_level_rewards()` - 第一层：响应级分配
- `compute_step_level_rewards()` - 第二层：步骤级分配
- `compute_grpo_weights()` - GRPO 权重计算
- `_compute_basic_reward()` - 降级方案（acc - ref_acc）

---

### 训练基础设施

#### 3. `adapt_think_ray_trainer.py` (1241 行)
**功能**: 训练主循环
- PPO 训练循环
- MI 计算集成
- 训练/验证数据保存

**关键特性**:
- MI 计算频率控制（`compute_freq`）
- 训练数据分离保存（`training_data/`）
- 完整的 MI 统计信息保存

#### 4. `adapt_think_fsdp_workers.py` (639 行)
**功能**: FSDP 分布式训练 workers
- Actor rollout worker
- Worker-side KV cache（`mi_kv_init_session`, `mi_kv_forward`, `mi_kv_free_session`）
- log prob 计算

#### 5. `adapt_think_vllm_rollout.py` (288 行)
**功能**: vLLM 响应生成
- 批量生成训练样本
- 支持温度采样

#### 6. `adapt_think_dp_actor.py` (165 行)
**功能**: Data Parallel Actor
- PPO 训练步骤
- Micro-batch 处理

#### 7. `adapt_think_core_algos.py` (110 行)
**功能**: PPO 核心算法
- PPO loss 计算
- Advantage 估计

---

## 🚀 使用指南

### 训练脚本

```bash
# MI 层次化奖励训练
bash scripts/run_with_mi.sh

# 关键配置
reward_model.reward_manager=mi_hierarchical    # 使用 MI 奖励
+mutual_information.enable=true                # 启用 MI 计算
+mutual_information.mi_batch_size=512          # MI 计算 batch size
+mi_hierarchical_reward.tau_positive=0.0       # 正增益阈值
+mi_hierarchical_reward.tau_negative=0.0       # 负增益阈值
+mi_hierarchical_reward.temperature=1.0        # softmax 温度
```

### Baseline 训练（不使用 MI）

```bash
# 修改 run_with_mi.sh 中的配置
reward_model.reward_manager=adapt_think        # 自动降级到基础奖励
# 或者
reward_model.reward_manager=mi_hierarchical    
+mutual_information.enable=false               # 禁用 MI 计算
```

---

## 🔍 技术细节

### MI 计算流程

1. **数据准备**: Trainer → Worker (RPC)
2. **批量计算**: Worker batch 模式
   - 将所有思考步骤组织成批次
   - 调用 `compute_log_prob` 批量计算
   - 考虑 `mi_batch_size` 限制，避免 OOM
3. **MI 提取**: 从 log prob 计算 MI density 和 MI delta
4. **结果返回**: Worker → Trainer

### 奖励分配流程

1. **响应级分配**:
   - 统计正确/错误样本
   - 构建奖励池和惩罚池
   - 基于 MI efficiency 使用 GRPO 归一化分配权重
   
2. **步骤级分配**:
   - 正奖励 → 正增益步骤（MI delta > 0）
   - 负奖励 → 负增益步骤（MI delta < 0）
   - 使用 softmax 温度参数控制集中度

### 关键超参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `mi_batch_size` | 128 → 512 | MI 计算的 batch size |
| `tau_positive` | 0.0 | 正增益阈值 |
| `tau_negative` | 0.0 | 负增益阈值 |
| `temperature` | 1.0 | softmax 温度 |
| `ppo_max_token_len_per_gpu` | 65536 | 最大序列长度 |

---

## 📝 待优化项

### 高优先级
1. ⚠️ **Worker-side KV cache 未生效**: 由于 FSDP 模型序列化问题，当前使用 worker batch 模式
2. ⚠️ **序列长度限制**: 当 prompt + thinking steps > `ppo_max_token_len_per_gpu` 时 MI 计算失败

### 中优先级
1. 📊 **MI 统计可视化**: 添加 TensorBoard 支持
2. 🔧 **动态 batch size**: 根据 GPU 显存自动调整 `mi_batch_size`

### 低优先级
1. 📝 **文档完善**: 添加更详细的 API 文档
2. 🧪 **单元测试**: 为核心模块添加测试

---

## 🐛 已知问题

### 1. 序列过长导致 MI 计算失败
**问题**: 当样本的 prompt + 累积思考步骤 > 32768 tokens 时，会触发 `AssertionError`

**原因**: MI 计算需要累积所有思考步骤，导致序列长度指数增长

**解决方案**:
- ✅ 已将 `ppo_max_token_len_per_gpu` 从 32768 增加到 65536
- ⚠️ 如果仍不够，考虑截断超长样本或分段计算 MI

### 2. Worker-side KV cache 未启用
**问题**: `mi_kv_forward` 等方法已实现但未生效

**原因**: FSDP 模型无法序列化传递到 Trainer

**当前方案**: 使用 worker batch 模式（稳定但较慢）

**未来改进**: 探索 Trainer-side KV cache 或其他序列化方案

---

## 📚 参考文档

- **MI 算法原理**: 见项目根目录的 `MI_ALGORITHM_OVERVIEW.md`
- **训练配置**: 见 `scripts/run_with_mi.sh`
- **数据格式**: 见 `ckpts/training_data/README.md`

---

## 🤝 贡献指南

如需添加新功能或修复 bug，请：
1. 保持代码结构清晰，专注于 MI 算法
2. 工具脚本放在 `tools/` 目录
3. 更新本文档的相关章节
4. 添加必要的注释和文档字符串

---

**最后更新**: 2025-10-20  
**维护者**: YYR



