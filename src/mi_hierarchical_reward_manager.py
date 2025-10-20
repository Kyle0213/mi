# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""
基于互信息的层次化奖励分配管理器

核心思想：
1. 响应级（第一层）：
   - 奖励池 = 正确样本数 × (1 - ref_acc)
   - 惩罚池 = 错误样本数 × ref_acc
   - MI_total >= tau_pos 的正确样本分配奖励池
   - MI_total <= -tau_neg 的错误样本分配惩罚池

2. 步骤级（第二层）：
   - 获得奖励的样本：正增益步骤按 softmax(ΔI) 分配
   - 获得惩罚的样本：负增益步骤按 softmax(|ΔI|) 分配
"""

import torch
import numpy as np
from typing import Dict, List, Any, Optional
from collections import defaultdict
from verl import DataProto
from tqdm import tqdm
import json


class MIHierarchicalRewardManager:
    """
    基于互信息的层次化奖励分配管理器
    """
    
    def __init__(self,
                 tokenizer,
                 num_examine: int = 3,
                 compute_score=None,
                 reward_fn_key: str = 'data_source',
                 is_training: bool = True,
                 ref_result_file: Optional[str] = None,
                 # MI 层次化奖励参数
                 tau_positive: float = 0.2,      # 正增益阈值
                 tau_negative: float = 0.2,      # 负增益阈值（实际使用时取负）
                 temperature: float = 1.0,        # softmax 温度
                 enable_mi_reward: bool = True,   # 是否启用 MI 奖励
                 verbose: bool = False):          # 是否打印详细信息
        """
        Args:
            tokenizer: tokenizer
            num_examine: 打印详细信息的样本数
            compute_score: 基础评分函数（计算 acc）
            reward_fn_key: 数据源 key
            is_training: 是否训练模式
            ref_result_file: 参考结果文件（包含 ref_acc）
            tau_positive: 正增益阈值，只有 MI_total >= tau_positive 才参与奖励分配
            tau_negative: 负增益阈值，只有 MI_total <= -tau_negative 才参与惩罚分配
            temperature: softmax 温度参数，控制分配的集中度
            enable_mi_reward: 是否启用基于 MI 的奖励分配
            verbose: 是否打印详细调试信息
        """
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.compute_score = compute_score
        self.reward_fn_key = reward_fn_key
        self.is_training = is_training
        
        # MI 奖励参数
        self.tau_positive = tau_positive
        self.tau_negative = tau_negative
        self.temperature = temperature
        self.enable_mi_reward = enable_mi_reward
        self.verbose = verbose
        
        # 加载参考结果（获取 ref_acc）
        self.problem2ref_metrics = {}
        if ref_result_file:
            with open(ref_result_file, 'r') as f:
                ref_data = json.load(f)
                self.problem2ref_metrics = {
                    js['problem'].strip(): js['metrics'] 
                    for js in tqdm(ref_data, desc='Loading ref metrics')
                }
        
        if self.enable_mi_reward and self.is_training:
            print(f"\n{'='*80}")
            print(f"[MI Hierarchical Reward] Configuration:")
            print(f"  - tau_positive: {self.tau_positive}")
            print(f"  - tau_negative: {self.tau_negative}")
            print(f"  - temperature: {self.temperature}")
            print(f"  - enable_mi_reward: {self.enable_mi_reward}")
            print(f"{'='*80}\n")
    
    def compute_grpo_weights(self, 
                            mi_efficiencies: List[float], 
                            acc_list: List[int],
                            use_tanh_smooth: bool = True) -> tuple:
        """
        使用GRPO风格的归一化方法计算样本权重
        
        核心思想：
        1. 正确样本：MI效率越高，权重越大（获得更多奖励）
        2. 错误样本：MI效率越高，权重越小（受更少惩罚）
        3. 使用组内标准化，确保权重有明显区分度
        
        计算方法（参考GRPO + 可选Tanh平滑）：
        - [可选] Tanh平滑：v = 1 + tanh(MI_efficiency)，范围[0,2]
        - 正确组：raw_score = v (或MI_efficiency)
        - 错误组：raw_score = -v (翻转，使得MI高→权重低)
        - 组内标准化：z = (raw_score - mean) / (std + eps)
        - 最终权重：exp(z) （确保非负）
        
        Args:
            mi_efficiencies: 所有样本的MI效率列表
            acc_list: 准确率列表（0或1）
            use_tanh_smooth: 是否在GRPO前先用tanh平滑（防止极端值）
            
        Returns:
            reward_weights: 正确样本的权重列表
            penalty_weights: 错误样本的权重列表
        """
        n = len(mi_efficiencies)
        reward_weights = []
        penalty_weights = []
        
        # 第一阶段：可选的Tanh平滑
        if use_tanh_smooth:
            # 使用 v = 1 + tanh(MI) 将MI效率平滑到 [0, 2] 范围
            # 优点：防止极端值，保持单调性，全是正值更直观
            smoothed_mi = []
            for mi_eff in mi_efficiencies:
                if mi_eff is None or np.isnan(mi_eff):
                    smoothed_mi.append(1.0)  # 1 + tanh(0) = 1 + 0 = 1
                else:
                    smoothed_mi.append(1.0 + np.tanh(mi_eff))
        else:
            # 不平滑，直接使用原始MI效率
            smoothed_mi = []
            for mi_eff in mi_efficiencies:
                if mi_eff is None or np.isnan(mi_eff):
                    smoothed_mi.append(0.0)
                else:
                    smoothed_mi.append(mi_eff)
        
        # 分组收集（使用平滑后的值）
        correct_scores = []
        wrong_scores = []
        correct_indices = []
        wrong_indices = []
        
        for i, (score, acc) in enumerate(zip(smoothed_mi, acc_list)):
            if acc == 1:
                correct_scores.append(score)
                correct_indices.append(i)
            else:
                wrong_scores.append(score)
                wrong_indices.append(i)
        
        # 初始化权重（全部为0）
        weights_map = {}
        
        # 第二阶段：GRPO组内标准化
        
        # 正确组：score → 权重（组内归一化）
        if len(correct_scores) > 0:
            if len(correct_scores) == 1:
                # 只有一个样本，给固定权重
                weights_map[correct_indices[0]] = 1.0
            else:
                # 标准化：(x - mean) / (std + eps)
                mean_correct = np.mean(correct_scores)
                std_correct = np.std(correct_scores)
                eps = 1e-8
                
                for idx, score in zip(correct_indices, correct_scores):
                    z_score = (score - mean_correct) / (std_correct + eps)
                    # exp(z_score) 确保非负，且score高→权重大
                    weights_map[idx] = np.exp(z_score)
        
        # 错误组：-score → 权重（组内归一化）
        # 关键：取负号，使得score高的错误样本权重低（受更少惩罚）
        if len(wrong_scores) > 0:
            if len(wrong_scores) == 1:
                # 只有一个样本，给固定权重
                weights_map[wrong_indices[0]] = 1.0
            else:
                # 对score取负（翻转方向）
                negated_scores = [-score for score in wrong_scores]
                
                # 标准化
                mean_wrong = np.mean(negated_scores)
                std_wrong = np.std(negated_scores)
                eps = 1e-8
                
                for idx, neg_score in zip(wrong_indices, negated_scores):
                    z_score = (neg_score - mean_wrong) / (std_wrong + eps)
                    # exp(z_score) 确保非负
                    # neg_score大（即原score小）→ z_score大 → 权重大（更多惩罚）✓
                    # neg_score小（即原score大）→ z_score小 → 权重小（更少惩罚）✓
                    weights_map[idx] = np.exp(z_score)
        
        # 按原始顺序构建权重列表
        for i in range(n):
            if acc_list[i] == 1:
                reward_weights.append(weights_map.get(i, 0.0))
                penalty_weights.append(0.0)
            else:
                reward_weights.append(0.0)
                penalty_weights.append(weights_map.get(i, 0.0))
        
        return reward_weights, penalty_weights
    
    def _extract_thinking_steps(self, response_text):
        """从响应中提取思考步骤"""
        if "</think>" in response_text:
            think_part = response_text.split("</think>")[0]
            if "<think>" in think_part:
                think_part = think_part.split("<think>")[1]
        else:
            think_part = response_text
        
        # 按 \n\n 分割思考步骤
        thinking_steps = [seg.strip() for seg in think_part.split("\n\n") if seg.strip()]
        return thinking_steps
    
    def compute_response_level_rewards(self,
                                       acc_list: List[int],
                                       mi_efficiencies: List[float],
                                       ref_acc: float,
                                       uid: str) -> List[float]:
        """
        第一层：响应级奖励分配
        
        基于MI效率（sum(MI_bits) / (步骤数 × 思考token数)）分配权重，
        使用tanh变换确保权重合理。
        
        Args:
            acc_list: 准确率列表（0或1）
            mi_efficiencies: 每个响应的MI效率列表
            ref_acc: 参考准确率
            uid: 样本唯一标识
            
        Returns:
            response_rewards: 每个响应的奖励值
        """
        n = len(acc_list)
        
        # 统计正确和错误样本数
        num_correct = sum(acc_list)
        num_wrong = n - num_correct
        
        # 构建奖励池和惩罚池
        reward_pool = num_correct * (1 - ref_acc) if num_correct > 0 else 0
        penalty_pool = num_wrong * ref_acc if num_wrong > 0 else 0
        
        if self.verbose:
            print(f"\n[UID: {uid}] Response-level allocation:")
            print(f"  Total samples: {n}")
            print(f"  Correct: {num_correct}, Wrong: {num_wrong}")
            print(f"  Ref acc: {ref_acc:.4f}")
            print(f"  Reward pool: {reward_pool:.4f}")
            print(f"  Penalty pool: {penalty_pool:.4f}")
        
        # 计算权重（使用GRPO风格的组内归一化，默认启用Tanh平滑）
        use_tanh_smooth = True  # 可以改为配置参数
        reward_weights, penalty_weights = self.compute_grpo_weights(
            mi_efficiencies=mi_efficiencies,
            acc_list=acc_list,
            use_tanh_smooth=use_tanh_smooth
        )
        
        if self.verbose:
            print(f"  GRPO normalization: tanh_smooth={'ON' if use_tanh_smooth else 'OFF'}")
            
            # 统计MI效率分布（原始值）
            correct_mi_effs = [mi_efficiencies[i] for i, acc in enumerate(acc_list) if acc == 1]
            wrong_mi_effs = [mi_efficiencies[i] for i, acc in enumerate(acc_list) if acc == 0]
            
            if correct_mi_effs:
                print(f"  Correct samples MI efficiency (raw): mean={np.mean(correct_mi_effs):.6f}, "
                      f"std={np.std(correct_mi_effs):.6f}, "
                      f"range=[{np.min(correct_mi_effs):.6f}, {np.max(correct_mi_effs):.6f}]")
            
            if wrong_mi_effs:
                print(f"  Wrong samples MI efficiency (raw): mean={np.mean(wrong_mi_effs):.6f}, "
                      f"std={np.std(wrong_mi_effs):.6f}, "
                      f"range=[{np.min(wrong_mi_effs):.6f}, {np.max(wrong_mi_effs):.6f}]")
            
            # 统计权重分布
            nonzero_reward_weights = [w for w in reward_weights if w > 0]
            nonzero_penalty_weights = [w for w in penalty_weights if w > 0]
            
            if nonzero_reward_weights:
                print(f"  GRPO reward weights: range=[{np.min(nonzero_reward_weights):.4f}, {np.max(nonzero_reward_weights):.4f}], "
                      f"ratio={np.max(nonzero_reward_weights)/np.min(nonzero_reward_weights):.2f}x")
            
            if nonzero_penalty_weights:
                print(f"  GRPO penalty weights: range=[{np.min(nonzero_penalty_weights):.4f}, {np.max(nonzero_penalty_weights):.4f}], "
                      f"ratio={np.max(nonzero_penalty_weights)/np.min(nonzero_penalty_weights):.2f}x")
        
        # 归一化并分配
        response_rewards = []
        total_reward_weight = sum(reward_weights)
        total_penalty_weight = sum(penalty_weights)
        
        for i in range(n):
            if acc_list[i] == 1:  # 正确样本
                if total_reward_weight > 0:
                    reward = (reward_weights[i] / total_reward_weight) * reward_pool
                else:
                    reward = 0
            else:  # 错误样本
                if total_penalty_weight > 0:
                    penalty = (penalty_weights[i] / total_penalty_weight) * penalty_pool
                    reward = -penalty
                else:
                    reward = 0
            
            response_rewards.append(reward)
            
            if self.verbose:
                print(f"    Sample {i}: acc={acc_list[i]}, "
                      f"MI_efficiency={mi_efficiencies[i]:+.6f}, "
                      f"weight={reward_weights[i] if acc_list[i]==1 else penalty_weights[i]:.4f}, "
                      f"reward={reward:+.4f}")
        
        return response_rewards
    
    def compute_step_level_rewards(self,
                                   response_reward: float,
                                   mi_deltas: List[float],
                                   response_length: int) -> torch.Tensor:
        """
        第二层：步骤级奖励分配
        
        Args:
            response_reward: 响应级奖励
            mi_deltas: 每个思考步骤的互信息增益（可能包含None）
            response_length: 响应长度
            
        Returns:
            step_rewards: [response_length] 每个 token 位置的奖励
        """
        step_rewards = torch.zeros(response_length, dtype=torch.float32)
        
        if abs(response_reward) < 1e-9 or len(mi_deltas) == 0:
            # 没有奖励或没有思考步骤，返回零奖励
            return step_rewards
        
        # 过滤None值（第1步的MI通常是None）
        mi_deltas_clean = [d for d in mi_deltas if d is not None]
        if len(mi_deltas_clean) == 0:
            # 所有MI都是None，将奖励放在最后一个token
            step_rewards[-1] = response_reward
            return step_rewards
        
        mi_deltas = np.array(mi_deltas_clean)
        
        if response_reward > 0:
            # 正奖励：分配给正增益步骤
            positive_mask = mi_deltas > 0
            if positive_mask.sum() > 0:
                positive_deltas = mi_deltas[positive_mask]
                # Softmax 分配
                exp_deltas = np.exp(positive_deltas / self.temperature)
                probs = exp_deltas / exp_deltas.sum()
                
                # 分配奖励到对应步骤（这里简化为均匀分配到整个响应）
                # 实际实现中应该追踪每个步骤对应的 token 位置
                # 这里我们将奖励放在最后一个 token 上（与原始实现保持一致）
                step_rewards[-1] = response_reward
            else:
                step_rewards[-1] = response_reward
        
        else:  # response_reward < 0
            # 负奖励（惩罚）：分配给负增益步骤
            negative_mask = mi_deltas < 0
            if negative_mask.sum() > 0:
                negative_deltas = np.abs(mi_deltas[negative_mask])
                # Softmax 分配
                exp_deltas = np.exp(negative_deltas / self.temperature)
                probs = exp_deltas / exp_deltas.sum()
                
                step_rewards[-1] = response_reward
            else:
                step_rewards[-1] = response_reward
        
        return step_rewards
    
    def __call__(self, data: DataProto, return_dict: bool = False):
        """
        计算基于 MI 的层次化奖励
        
        Args:
            data: DataProto 对象，需要包含 MI 信息
            return_dict: 是否返回字典格式
            
        Returns:
            reward_tensor 或包含 reward_tensor 和额外信息的字典
        """
        # 检查是否有 MI 信息
        if not self.enable_mi_reward or 'mi_computed' not in data.non_tensor_batch:
            # 降级到基础奖励
            return self._compute_basic_reward(data, return_dict)
        
        reward_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)
        reward_extra_info = defaultdict(list)
        
        # 按 UID 组织数据（同一个问题的多个响应）
        uid2indices = defaultdict(list)
        uid2ref_acc = {}
        
        for i in range(len(data)):
            data_item = data[i]
            uid = data_item.non_tensor_batch.get('uid', str(i))
            uid2indices[uid].append(i)
            
            # 获取 ref_acc
            if self.is_training:
                prompt_ids = data_item.batch['prompts']
                attention_mask = data_item.batch['attention_mask']
                prompt_length = prompt_ids.shape[-1]
                valid_prompt_length = attention_mask[:prompt_length].sum().item()
                valid_prompt_ids = prompt_ids[-valid_prompt_length:]
                prompt_str = self.tokenizer.decode(valid_prompt_ids, skip_special_tokens=True)
                
                problem = prompt_str.split('<｜User｜>')[1].split('<｜Assistant｜>')[0].strip()
                if problem in self.problem2ref_metrics:
                    uid2ref_acc[uid] = self.problem2ref_metrics[problem]['avg_acc_thinking']
                else:
                    uid2ref_acc[uid] = 0.5  # 默认值
        
        # 对每个 UID 的样本进行层次化奖励分配
        examine_count = 0
        
        # Debug: 统计MI信息
        total_samples = len(data)
        mi_available_count = 0
        mi_steps_total = 0
        
        # 缓存decoded字符串（第一次decode时保存，避免重复decode）
        cached_prompts = {}
        cached_responses = {}
        cached_problems = {}
        
        for uid, indices in uid2indices.items():
            # 收集该 UID 下所有样本的信息
            acc_list = []
            mi_deltas_list = []
            mi_efficiencies = []
            response_lengths = []
            thinking_lengths = []  # 新增：记录思考长度
            
            for idx in indices:
                data_item = data[idx]
                
                # 计算基础 acc
                response_ids = data_item.batch['responses']
                attention_mask = data_item.batch['attention_mask']
                prompt_length = data_item.batch['prompts'].shape[-1]
                
                valid_response_length = attention_mask[prompt_length:].sum().item()
                valid_response_ids = response_ids[:valid_response_length]
                response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
                
                # 同时decode prompt（为了提取problem和保存）
                prompt_ids = data_item.batch['prompts']
                valid_prompt_length = attention_mask[:prompt_length].sum().item()
                valid_prompt_ids = prompt_ids[-valid_prompt_length:]
                prompt_str = self.tokenizer.decode(valid_prompt_ids, skip_special_tokens=True)
                
                # 提取问题
                if '<｜User｜>' in prompt_str and '<｜Assistant｜>' in prompt_str:
                    problem = prompt_str.split('<｜User｜>')[1].split('<｜Assistant｜>')[0].strip()
                else:
                    problem = prompt_str
                
                # 缓存decoded字符串（用于最后保存到reward_extra_info）
                cached_prompts[idx] = prompt_str
                cached_responses[idx] = response_str
                cached_problems[idx] = problem
                
                ground_truth = data_item.non_tensor_batch['reward_model']['ground_truth']
                data_source = data_item.non_tensor_batch[self.reward_fn_key]
                
                score = self.compute_score(
                    data_source=data_source,
                    solution_str=response_str,
                    ground_truth=ground_truth,
                    extra_info=data_item.non_tensor_batch.get('extra_info', None)
                )
                
                acc = score['acc']
                acc_list.append(acc)
                
                # 获取 MI 信息并计算效率
                mi_efficiency = 0.0
                if data_item.non_tensor_batch.get('mi_computed', False):
                    mi_deltas_bits = data_item.non_tensor_batch.get('mi_deltas', [])  # 原始MI值(bits)
                    mi_num_steps = data_item.non_tensor_batch.get('mi_num_steps', 0)
                    
                    # 提取思考长度（从响应中找到</think>之前的长度）
                    if '</think>' in response_str:
                        thinking_text = response_str.split('</think>')[0]
                        thinking_tokens = self.tokenizer.encode(thinking_text, add_special_tokens=False)
                        thinking_len = len(thinking_tokens)
                    else:
                        thinking_len = valid_response_length  # 如果没有</think>，整个响应都算思考
                    
                    # 过滤None值（第1步被跳过）
                    valid_mi_deltas = [d for d in mi_deltas_bits if d is not None]
                    
                    # 计算MI效率: sum(MI_bits) / (步骤数 × 思考token数)
                    if valid_mi_deltas and len(valid_mi_deltas) > 0 and thinking_len > 0:
                        total_mi_bits = sum(valid_mi_deltas)
                        num_steps = len(valid_mi_deltas)
                        mi_efficiency = total_mi_bits / (num_steps * thinking_len)
                    
                    mi_available_count += 1
                    mi_steps_total += len(mi_deltas_bits)
                else:
                    mi_deltas_bits = []
                    thinking_len = 0
                
                mi_deltas_list.append(mi_deltas_bits)
                mi_efficiencies.append(mi_efficiency)
                response_lengths.append(valid_response_length)
                thinking_lengths.append(thinking_len)
            
            # 第一层：响应级奖励分配
            ref_acc = uid2ref_acc.get(uid, 0.5)
            
            verbose = examine_count < self.num_examine
            if verbose:
                examine_count += 1
            
            # 临时保存 verbose 设置
            old_verbose = self.verbose
            if verbose:
                self.verbose = True
            
            response_rewards = self.compute_response_level_rewards(
                acc_list=acc_list,
                mi_efficiencies=mi_efficiencies,
                ref_acc=ref_acc,
                uid=uid
            )
            
            self.verbose = old_verbose
            
            # 第二层：步骤级奖励分配并填充到 reward_tensor
            for idx_in_group, global_idx in enumerate(indices):
                response_reward = response_rewards[idx_in_group]
                mi_deltas = mi_deltas_list[idx_in_group]
                response_length = response_lengths[idx_in_group]
                
                step_rewards = self.compute_step_level_rewards(
                    response_reward=response_reward,
                    mi_deltas=mi_deltas,
                    response_length=response_length
                )
                
                # 填充到 reward_tensor
                reward_tensor[global_idx, :response_length] = step_rewards
                
                # 记录额外信息
                reward_extra_info['acc'].append(acc_list[idx_in_group])
                reward_extra_info['response_reward'].append(response_reward)
                reward_extra_info['mi_efficiency'].append(mi_efficiencies[idx_in_group])
                reward_extra_info['ref_acc'].append(ref_acc)
        
        # 添加MI详细信息（用于trainer保存和统计）
        reward_extra_info['mi_computed'] = []
        reward_extra_info['mi_densities'] = []
        reward_extra_info['mi_deltas'] = []
        reward_extra_info['thinking_steps'] = []
        reward_extra_info['thinking_length'] = []
        
        for i in range(len(data)):
            data_item = data[i]
            
            # 提取MI信息
            mi_computed = data_item.non_tensor_batch.get('mi_computed', False)
            mi_densities = data_item.non_tensor_batch.get('mi_densities', [])
            mi_deltas = data_item.non_tensor_batch.get('mi_deltas', [])
            
            # 提取思考步骤
            response_ids = data_item.batch['responses']
            attention_mask = data_item.batch['attention_mask']
            prompt_length = data_item.batch['prompts'].shape[-1]
            valid_response_length = attention_mask[prompt_length:].sum().item()
            valid_response_ids = response_ids[:valid_response_length]
            response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
            
            thinking_steps = self._extract_thinking_steps(response_str)
            
            # 计算思考长度
            if '</think>' in response_str:
                thinking_text = response_str.split('</think>')[0]
                thinking_tokens = self.tokenizer.encode(thinking_text, add_special_tokens=False)
                thinking_len = len(thinking_tokens)
            else:
                thinking_len = valid_response_length
            
            # 保存到reward_extra_info
            reward_extra_info['mi_computed'].append(mi_computed)
            reward_extra_info['mi_densities'].append(mi_densities)
            reward_extra_info['mi_deltas'].append(mi_deltas)
            reward_extra_info['thinking_steps'].append(thinking_steps)
            reward_extra_info['thinking_length'].append(thinking_len)
        
        # 保存decoded的字符串和其他详细信息到reward_extra_info
        # 这样trainer可以直接使用，不需要重复decode
        all_prompts = []
        all_responses = []
        all_problems = []
        
        for i in range(len(data)):
            data_item = data[i]
            
            # 提取已decode的信息（在前面计算acc时已经decode过）
            prompt_ids = data_item.batch['prompts']
            response_ids = data_item.batch['responses']
            attention_mask = data_item.batch['attention_mask']
            prompt_length = prompt_ids.shape[-1]
            
            valid_prompt_length = attention_mask[:prompt_length].sum().item()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]
            
            valid_response_length = attention_mask[prompt_length:].sum().item()
            valid_response_ids = response_ids[:valid_response_length]
            
            # Decode（必须decode，用于提取问题）
            prompt_str = self.tokenizer.decode(valid_prompt_ids, skip_special_tokens=True)
            response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
            
            # 提取问题
            if '<｜User｜>' in prompt_str and '<｜Assistant｜>' in prompt_str:
                problem = prompt_str.split('<｜User｜>')[1].split('<｜Assistant｜>')[0].strip()
            else:
                problem = prompt_str
            
            all_prompts.append(prompt_str)
            all_responses.append(response_str)
            all_problems.append(problem)
        
        # 添加到extra_info（trainer可以直接使用）
        reward_extra_info['prompt_str'] = all_prompts
        reward_extra_info['response_str'] = all_responses
        reward_extra_info['problem'] = all_problems
        
        # 计算并打印详细的MI统计信息
        print(f"\n[Training-MI] ========== Batch Statistics ==========")
        print(f"[Training-MI]   Total samples: {total_samples}")
        print(f"[Training-MI]   MI available: {mi_available_count}/{total_samples} ({100*mi_available_count/total_samples:.1f}%)")
        
        if mi_available_count > 0:
            # 收集MI统计数据
            all_response_densities = []
            all_step_densities = []
            all_efficiencies = []
            
            for i in range(len(data)):
                data_item = data[i]
                if data_item.non_tensor_batch.get('mi_computed', False):
                    mi_densities = data_item.non_tensor_batch.get('mi_densities', [])
                    mi_deltas = data_item.non_tensor_batch.get('mi_deltas', [])
                    
                    # 过滤None值
                    valid_densities = [d for d in mi_densities if d is not None]
                    valid_deltas = [d for d in mi_deltas if d is not None] if mi_deltas else []
                    
                    if valid_densities:
                        all_step_densities.extend(valid_densities)
                        all_response_densities.append(sum(valid_densities))
                    
                    # 计算效率
                    if i < len(reward_extra_info['mi_efficiency']):
                        eff = reward_extra_info['mi_efficiency'][i]
                        if eff > 0:
                            all_efficiencies.append(eff)
            
            print(f"[Training-MI]   Total thinking steps: {mi_steps_total} (avg: {mi_steps_total/mi_available_count:.1f} steps/sample)")
            
            if all_response_densities:
                print(f"[Training-MI]   Response density: min={min(all_response_densities):.2f}, max={max(all_response_densities):.2f}, mean={np.mean(all_response_densities):.2f} bits")
            
            if all_step_densities:
                print(f"[Training-MI]   Step density: min={min(all_step_densities):.2f}, max={max(all_step_densities):.2f}, mean={np.mean(all_step_densities):.2f} bits/token")
            
            if all_efficiencies:
                print(f"[Training-MI]   MI efficiency: min={min(all_efficiencies):.4f}, max={max(all_efficiencies):.4f}, mean={np.mean(all_efficiencies):.4f}")
        else:
            print(f"[Training-MI]   ⚠️  WARNING: No MI data available! Check if MI computation is enabled during rollout.")
        
        print(f"[Training-MI] ==========================================\n")
        
        # 将缓存的decoded字符串保存到reward_extra_info（按索引顺序）
        all_prompts = [cached_prompts.get(i, '') for i in range(len(data))]
        all_responses = [cached_responses.get(i, '') for i in range(len(data))]
        all_problems = [cached_problems.get(i, '') for i in range(len(data))]
        
        reward_extra_info['prompt_str'] = all_prompts
        reward_extra_info['response_str'] = all_responses
        reward_extra_info['problem'] = all_problems
        
        if return_dict:
            return {
                "reward_tensor": reward_tensor,
                "reward_extra_info": reward_extra_info
            }
        else:
            return reward_tensor
    
    def _compute_basic_reward(self, data: DataProto, return_dict: bool = False):
        """
        基础奖励计算（当没有 MI 信息时的降级方案）
        """
        reward_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)
        reward_extra_info = defaultdict(list)
        
        all_prompts = []
        all_responses = []
        all_problems = []
        
        for i in range(len(data)):
            data_item = data[i]
            
            # 解码
            prompt_ids = data_item.batch['prompts']
            response_ids = data_item.batch['responses']
            attention_mask = data_item.batch['attention_mask']
            
            prompt_length = prompt_ids.shape[-1]
            valid_prompt_length = attention_mask[:prompt_length].sum().item()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]
            
            valid_response_length = attention_mask[prompt_length:].sum().item()
            valid_response_ids = response_ids[:valid_response_length]
            
            prompt_str = self.tokenizer.decode(valid_prompt_ids, skip_special_tokens=True)
            response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
            
            # 提取问题
            if '<｜User｜>' in prompt_str and '<｜Assistant｜>' in prompt_str:
                problem = prompt_str.split('<｜User｜>')[1].split('<｜Assistant｜>')[0].strip()
            else:
                problem = prompt_str
            
            all_prompts.append(prompt_str)
            all_responses.append(response_str)
            all_problems.append(problem)
            
            ground_truth = data_item.non_tensor_batch['reward_model']['ground_truth']
            data_source = data_item.non_tensor_batch[self.reward_fn_key]
            
            score = self.compute_score(
                data_source=data_source,
                solution_str=response_str,
                ground_truth=ground_truth,
                extra_info=data_item.non_tensor_batch.get('extra_info', None)
            )
            
            # 简单的 acc - ref_acc 奖励
            if self.is_training and self.problem2ref_metrics:
                problem = prompt_str.split('<｜User｜>')[1].split('<｜Assistant｜>')[0].strip()
                if problem in self.problem2ref_metrics:
                    ref_acc = self.problem2ref_metrics[problem]['avg_acc_thinking']
                    reward = score['acc'] - ref_acc
                else:
                    reward = score['acc']
            else:
                reward = score['acc']
            
            reward_tensor[i, valid_response_length - 1] = reward
            
            reward_extra_info['acc'].append(score['acc'])
            # 注意：不添加 'reward' 到 extra_info，因为它会在 trainer 中从 reward_tensor 计算
        
        # 保存decoded字符串到reward_extra_info（让trainer可以直接使用）
        reward_extra_info['prompt_str'] = all_prompts
        reward_extra_info['response_str'] = all_responses
        reward_extra_info['problem'] = all_problems
        
        if return_dict:
            return {
                "reward_tensor": reward_tensor,
                "reward_extra_info": reward_extra_info
            }
        else:
            return reward_tensor

