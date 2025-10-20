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
FSDP PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""

import uuid
from pprint import pprint
from copy import deepcopy
from collections import defaultdict
from tqdm import tqdm
import numpy as np
import torch
import os
import json

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.trainer.ppo.ray_trainer import RayPPOTrainer, _timer, apply_kl_penalty, compute_response_mask, AdvantageEstimator
from verl.trainer.ppo.metric_utils import (compute_data_metrics, compute_throughout_metrics, compute_timing_metrics,
                                           reduce_metrics)
from . import adapt_think_core_algos 
from verl.trainer.ppo import core_algos
from .adapt_think_metric_utils import process_validation_metrics


def compute_advantage(data: DataProto, adv_estimator, gamma=1.0, lam=1.0, num_repeat=1):
    # Back-compatible with trainers that do not compute response mask in fit
    if "response_mask" not in data.batch.keys():
        data.batch['response_mask'] = compute_response_mask(data)
    # prepare response group
    # TODO: add other ways to estimate advantages
    if adv_estimator == AdvantageEstimator.GAE:
        values = data.batch['values']
        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards=data.batch['token_level_rewards'],
            values=data.batch['values'],
            response_mask=data.batch['response_mask'],
            gamma=gamma,
            lam=lam)
        data.batch['advantages'] = advantages
        data.batch['returns'] = returns
    elif adv_estimator == AdvantageEstimator.GRPO:
        advantages, returns = core_algos.compute_grpo_outcome_advantage(
            token_level_rewards=data.batch['token_level_rewards'],
            response_mask=data.batch['response_mask'],
            index=data.non_tensor_batch['uid'])
        data.batch['advantages'] = advantages
        data.batch['returns'] = returns
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE:
        advantages, returns = core_algos.compute_reinforce_plus_plus_baseline_outcome_advantage(
            token_level_rewards=data.batch['token_level_rewards'],
            response_mask=data.batch['response_mask'],
            index=data.non_tensor_batch['uid'])
        data.batch['advantages'] = advantages
        data.batch['returns'] = returns
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS:
        advantages, returns = core_algos.compute_reinforce_plus_plus_outcome_advantage(
            token_level_rewards=data.batch['token_level_rewards'],
            response_mask=data.batch['response_mask'],
            gamma=gamma)
        data.batch['advantages'] = advantages
        data.batch['returns'] = returns
    elif adv_estimator == AdvantageEstimator.REMAX:
        advantages, returns = core_algos.compute_remax_outcome_advantage(
            token_level_rewards=data.batch['token_level_rewards'],
            reward_baselines=data.batch['reward_baselines'],
            response_mask=data.batch['response_mask'])
        data.batch['advantages'] = advantages
        data.batch['returns'] = returns
    elif adv_estimator == AdvantageEstimator.RLOO:
        advantages, returns = core_algos.compute_rloo_outcome_advantage(
            token_level_rewards=data.batch['token_level_rewards'],
            response_mask=data.batch['response_mask'],
            index=data.non_tensor_batch['uid'])
        data.batch['advantages'] = advantages
        data.batch['returns'] = returns
    elif adv_estimator == 'naive':
        advantages, returns = adapt_think_core_algos.compute_naive_outcome_advantage(
            token_level_rewards=data.batch['token_level_rewards'],
            response_mask=data.batch['response_mask'],
            index=data.non_tensor_batch['uid'])
        data.batch['advantages'] = advantages
        data.batch['returns'] = returns
    else:
        raise NotImplementedError
    return data

def compute_adapt_think_metrics(batch):
    metrics = {}
    keys = [
        'acc',
        'reward',
        'response_length',
        'is_nothinking',
        'nothinking_acc',
        'nothinking_response_length',
        'thinking_acc',
        'thinking_response_length'
    ]
    for key in keys:
        if key in batch.non_tensor_batch:
            value = [x for x in batch.non_tensor_batch[key] if x is not None]
            if len(value) > 0:
                metrics[f'adapt_think/{key}/mean'] = np.mean(value)
    print(f'\n\nMETRICS\n{metrics}\n\n')
    return metrics
            

class AdaptThinkRayPPOTrainer(RayPPOTrainer):
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    """

    def __init__(self, config, **kwargs):
        adv_estimator = config.algorithm.adv_estimator
        if adv_estimator in ["naive"]:
            config.algorithm.adv_estimator = "grpo"
        
        # 将mutual_information配置注入到actor_rollout_ref中（确保Worker能接收到）
        if 'mutual_information' in config:
            from omegaconf import OmegaConf, open_dict
            with open_dict(config.actor_rollout_ref):
                config.actor_rollout_ref['mutual_information'] = config.mutual_information
            print(f"[Config] mutual_information injected into actor_rollout_ref config")
        
        super().__init__(config, **kwargs)
        self.config.algorithm.adv_estimator = adv_estimator
        print(f"\n\nADV_ESTIMATOR: {self.config.algorithm.adv_estimator}\n\n")
        
        # 初始化训练MI计算器（模仿validation策略）
        self.training_mi_computer = None
        enable_training_mi = self.config.get('mutual_information', {}).get('enable', False)
        
        if enable_training_mi:
            print("[Training] MI computation is enabled")
            print("[Training] Strategy: Use worker for MI computation")
            
            from .mutual_information_computer import MutualInformationComputer
            
            mi_config = self.config.get('mutual_information', {})
            self.training_mi_computer = MutualInformationComputer(
                tokenizer=self.tokenizer,
                model=None,
                device=None,
                enable_computation=False,
                num_examine=mi_config.get('num_examine', 3),
                mi_batch_size=mi_config.get('mi_batch_size', 128)
            )
            
            print("[Training] MI computation will be ready after init_workers")
    
    def init_workers(self):
        """重写init_workers，在初始化后注入MI computer的worker引用"""
        super().init_workers()
        
        # 注入worker引用和模型引用
        if self.training_mi_computer is not None:
            self.training_mi_computer._use_worker = True
            self.training_mi_computer._actor_rollout_wg = self.actor_rollout_wg
            
            # 获取模型引用用于KV cache（提升性能）
            try:
                print("[Training] Getting actor model for KV cache...")
                model_refs = self.actor_rollout_wg.get_actor_model()
                model_ref = model_refs[0] if isinstance(model_refs, list) else model_refs
                self.training_mi_computer._actor_model = model_ref
                print(f"[Training] ✅ MI KV cache enabled! Model: {type(model_ref).__name__}")
            except Exception as e:
                print(f"[Training] ⚠️ Model injection failed: {str(e)[:80]}")
                print(f"[Training] Using worker batch (slower but stable)")
    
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
    
    def _save_training_data(self, batch: DataProto):
        """
        保存训练数据 - 完全复用validation的保存逻辑
        
        关键：和_validate()使用相同的代码路径，确保格式一致
        """
        # 检查是否启用保存
        if not self.config.trainer.get('save_training_data', False):
            return
        
        # 检查保存频率
        save_freq = self.config.trainer.get('save_training_data_freq', 10)
        if self.global_steps % save_freq != 0:
            return
        
        print(f'\n[Training Data] Saving at step {self.global_steps}...')
        
        # 获取保存路径
        train_data_dir = self.config.trainer.get('train_data_save_dir', None)
        if train_data_dir is None:
            save_dir = f'{self.config.trainer.default_local_dir}/global_step_{self.global_steps}/train_data'
        else:
            save_dir = f'{train_data_dir}/global_step_{self.global_steps}'
        
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(f'{save_dir}/data', exist_ok=True)
        
        # 复用validation的保存逻辑（完全相同的代码）
        data_src2train_results = defaultdict(list)
        all_response_lengths = []
        all_thinking_lengths = []
        
        for i in range(len(batch)):
            data_item = batch[i]
            
            # Decode（和validation一样）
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
            
            data_source = data_item.non_tensor_batch.get('data_source', 'unknown')
            
            # 计算长度
            response_tokens = self.tokenizer.encode(response_str, add_special_tokens=False)
            response_length = len(response_tokens)
            all_response_lengths.append(response_length)
            
            # 计算思考长度
            thinking_length = 0
            if '</think>' in response_str:
                thinking_part = response_str.split('</think>')[0]
                thinking_tokens = self.tokenizer.encode(thinking_part, add_special_tokens=False)
                thinking_length = len(thinking_tokens)
            all_thinking_lengths.append(thinking_length)
            
            # 构建样本信息
            js = {
                'problem': problem,
                'model_response': response_str,
                'response_length': response_length,
                'thinking_length': thinking_length,
            }
            
            # 添加准确率
            if 'acc' in batch.non_tensor_batch:
                js['acc'] = float(batch.non_tensor_batch['acc'][i])
            
            # 添加奖励
            if 'token_level_rewards' in batch.batch:
                total_reward = batch.batch['token_level_rewards'][i].sum().item()
                js['total_reward'] = round(float(total_reward), 6)
            
            # 添加MI信息
            if data_item.non_tensor_batch.get('mi_computed', False):
                mi_densities = data_item.non_tensor_batch.get('mi_densities', [])
                mi_deltas = data_item.non_tensor_batch.get('mi_deltas', [])
                
                valid_densities = [d for d in mi_densities if d is not None]
                valid_deltas = [d for d in mi_deltas if d is not None] if mi_deltas else []
                
                js['mi_available'] = True
                if len(valid_densities) > 0:
                    js['response_mi_density_total'] = round(sum(valid_densities), 6)
                    js['response_mi_density_mean'] = round(np.mean(valid_densities), 6)
                    js['num_valid_mi_steps'] = len(valid_densities)
                    js['num_skipped_mi_steps'] = len(mi_densities) - len(valid_densities)
                    
                    if valid_deltas and thinking_length > 0:
                        total_mi_bits = sum(valid_deltas)
                        js['mi_efficiency'] = round(total_mi_bits / (len(valid_deltas) * thinking_length), 6)
                    else:
                        js['mi_efficiency'] = 0.0
                else:
                    js['response_mi_density_total'] = 0.0
                    js['response_mi_density_mean'] = 0.0
                    js['mi_efficiency'] = 0.0
                
                js['mi_densities_raw'] = mi_densities
                js['mi_deltas_bits_raw'] = mi_deltas
            else:
                js['mi_available'] = False
            
            # 添加其他信息
            for key in ['response_reward', 'ref_acc']:
                if key in batch.non_tensor_batch and i < len(batch.non_tensor_batch[key]):
                    js[key] = float(batch.non_tensor_batch[key][i])
            
            data_src2train_results[data_source].append(js)
        
        # 保存详细样本文件
        for data_source, results in data_src2train_results.items():
            with open(f'{save_dir}/data/{data_source}.json', 'w') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
        
        # 计算overall_metrics
        metric_dict = {
            'global_step': self.global_steps,
            'total_samples': len(batch),
        }
        
        if 'acc' in batch.non_tensor_batch:
            metric_dict['train-perf/acc'] = float(np.mean(batch.non_tensor_batch['acc']))
        
        if 'token_level_rewards' in batch.batch:
            all_rewards = batch.batch['token_level_rewards'].sum(dim=-1).cpu().numpy()
            metric_dict['train-reward/mean'] = float(np.mean(all_rewards))
            metric_dict['train-reward/std'] = float(np.std(all_rewards))
            metric_dict['train-reward/min'] = float(np.min(all_rewards))
            metric_dict['train-reward/max'] = float(np.max(all_rewards))
        
        # 计算完整的MI统计信息（与验证数据保持一致）
        has_mi_data = batch.non_tensor_batch.get('mi_computed', [])
        if any(has_mi_data):
            # 收集所有有效的MI数据
            all_response_mi_totals = []  # 响应级MI密度总和
            all_step_mi_values = []  # 所有步骤级MI密度值
            all_mi_efficiencies = []  # MI效率
            
            for i in range(len(batch)):
                data_item = batch[i]
                if data_item.non_tensor_batch.get('mi_computed', False):
                    # 提取densities和deltas
                    mi_densities = data_item.non_tensor_batch.get('mi_densities', [])
                    mi_deltas = data_item.non_tensor_batch.get('mi_deltas', [])
                    
                    # 过滤掉None值（第1步的MI被跳过）
                    valid_densities = [d for d in mi_densities if d is not None]
                    valid_deltas = [d for d in mi_deltas if d is not None] if mi_deltas else []
                    
                    if len(valid_densities) > 0:
                        # 响应级：该响应的MI密度总和（只计算有效值）
                        response_mi_density_total = sum(valid_densities)
                        all_response_mi_totals.append(response_mi_density_total)
                        
                        # 步骤级：收集所有步骤的MI密度值（只收集有效值）
                        all_step_mi_values.extend(valid_densities)
                        
                        # 计算该样本的MI效率指标
                        if i < len(all_thinking_lengths) and all_thinking_lengths[i] > 0:
                            thinking_tokens = all_thinking_lengths[i]
                            
                            # MI效率: 总MI原始值(bits) / (步骤数 * 思考token数)
                            if valid_deltas and len(valid_deltas) > 0:
                                total_mi_bits = sum(valid_deltas)
                                num_steps = len(valid_deltas)
                                mi_efficiency = total_mi_bits / (num_steps * thinking_tokens)
                                all_mi_efficiencies.append(mi_efficiency)
            
            # 计算统计指标
            if len(all_response_mi_totals) > 0:
                metric_dict['train-mi/response_density/mean'] = float(np.mean(all_response_mi_totals))
                metric_dict['train-mi/response_density/std'] = float(np.std(all_response_mi_totals))
                metric_dict['train-mi/response_density/median'] = float(np.median(all_response_mi_totals))
                metric_dict['train-mi/response_density/min'] = float(np.min(all_response_mi_totals))
                metric_dict['train-mi/response_density/max'] = float(np.max(all_response_mi_totals))
                metric_dict['train-mi/response_density/count'] = len(all_response_mi_totals)
            
            if len(all_step_mi_values) > 0:
                metric_dict['train-mi/step_density/mean'] = float(np.mean(all_step_mi_values))
                metric_dict['train-mi/step_density/std'] = float(np.std(all_step_mi_values))
                metric_dict['train-mi/step_density/median'] = float(np.median(all_step_mi_values))
                metric_dict['train-mi/step_density/min'] = float(np.min(all_step_mi_values))
                metric_dict['train-mi/step_density/max'] = float(np.max(all_step_mi_values))
                metric_dict['train-mi/step_density/count'] = len(all_step_mi_values)
                
                # 额外统计：正负MI密度的比例
                positive_mi = [v for v in all_step_mi_values if v > 0]
                negative_mi = [v for v in all_step_mi_values if v < 0]
                metric_dict['train-mi/step_density/positive_ratio'] = len(positive_mi) / len(all_step_mi_values) if len(all_step_mi_values) > 0 else 0.0
                metric_dict['train-mi/step_density/negative_ratio'] = len(negative_mi) / len(all_step_mi_values) if len(all_step_mi_values) > 0 else 0.0
                
                if len(positive_mi) > 0:
                    metric_dict['train-mi/step_density/positive_mean'] = float(np.mean(positive_mi))
                if len(negative_mi) > 0:
                    metric_dict['train-mi/step_density/negative_mean'] = float(np.mean(negative_mi))
            
            # MI效率统计
            if len(all_mi_efficiencies) > 0:
                metric_dict['train-mi/efficiency/mean'] = float(np.mean(all_mi_efficiencies))
                metric_dict['train-mi/efficiency/std'] = float(np.std(all_mi_efficiencies))
                metric_dict['train-mi/efficiency/median'] = float(np.median(all_mi_efficiencies))
                metric_dict['train-mi/efficiency/min'] = float(np.min(all_mi_efficiencies))
                metric_dict['train-mi/efficiency/max'] = float(np.max(all_mi_efficiencies))
        
        if len(all_response_lengths) > 0:
            metric_dict['train-length/response_length'] = float(np.mean(all_response_lengths))
        
        if len(all_thinking_lengths) > 0:
            non_zero_thinking = [l for l in all_thinking_lengths if l > 0]
            if non_zero_thinking:
                metric_dict['train-length/thinking_length'] = float(np.mean(non_zero_thinking))
        
        # 保存overall_metrics.json
        with open(f'{save_dir}/overall_metrics.json', 'w') as f:
            json.dump(metric_dict, f, indent=2, ensure_ascii=False)
        
        print(f'[Training Data] Saved to: {save_dir}')
        print(f'[Training Data]   Samples: {len(batch)}')
        if 'train-perf/acc' in metric_dict:
            print(f'[Training Data]   Accuracy: {metric_dict["train-perf/acc"]:.4f}')
    
    def _validate(self):
        data_source_lst = []
        reward_extra_infos_dict: dict[str, list] = defaultdict(list)

        # Lists to collect samples for the table
        sample_inputs = []
        sample_outputs = []
        sample_scores = []
        
        # 额外收集思考步骤信息
        sample_thinking_steps = []  # 每个样本的思考步骤列表
        sample_mi_deltas = []  # 每个样本的MI增益列表
        
        # 初始化MI计算器（如果配置启用）
        # 使用verl的worker来计算MI，避免重复加载模型
        mi_computer = None
        enable_validation_mi = self.config.get('mutual_information', {}).get('enable_validation_mi', False)
        
        if enable_validation_mi:
            print("[Validation] MI computation is enabled")
            print("[Validation] Strategy: Use optimized FSDP for log prob computation")
            print("[Validation] This reuses the existing model - zero extra GPU memory!")
            print("[Validation] Note: First thinking step MI will be skipped (set to null)")
            
            # 创建一个简化的MI计算器，它将使用worker的vLLM引擎来计算log prob
            from .mutual_information_computer import MutualInformationComputer
            
            mi_config_val = self.config.get('mutual_information', {})
            mi_computer = MutualInformationComputer(
                tokenizer=self.tokenizer,
                model=None,  # 不在trainer中加载模型
                device=None,
                enable_computation=False,  # 标记为不直接计算
                num_examine=mi_config_val.get('num_examine', 3),
                mi_batch_size=mi_config_val.get('mi_batch_size', 128)  # MI批量大小
            )
            # 注入worker group的引用，用于远程计算
            mi_computer._use_worker = True
            mi_computer._actor_rollout_wg = self.actor_rollout_wg
            
            print("[Validation] MI computation ready (using optimized FSDP)")

        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)

            # repeat test batch
            test_batch = test_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.val_kwargs.n,
                                           interleave=True)

            # we only do validation on rule-based rm
            if self.config.reward_model.enable and test_batch[0].non_tensor_batch['reward_model']['style'] == 'model':
                return {}

            # Store original inputs
            input_ids = test_batch.batch['input_ids']
            # TODO: Can we keep special tokens except for padding tokens?
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            sample_inputs.extend(input_texts)
            
            # 保存ground truth信息（在pop之前）
            batch_ground_truths = []
            for i in range(len(test_batch)):
                gt = test_batch[i].non_tensor_batch.get('reward_model', {}).get('ground_truth', '')
                batch_ground_truths.append(gt)

            if 'multi_modal_inputs' in test_batch.non_tensor_batch.keys():
                test_gen_batch = test_batch.pop(
                    batch_keys=['input_ids', 'attention_mask', 'position_ids'],
                    non_tensor_batch_keys=['raw_prompt_ids', 'multi_modal_data', 'multi_modal_inputs'],
                )
            else:
                test_gen_batch = test_batch.pop(
                    batch_keys=['input_ids', 'attention_mask', 'position_ids'],
                    non_tensor_batch_keys=['raw_prompt_ids'],
                )

            test_gen_batch.meta_info = {
                'eos_token_id': self.tokenizer.eos_token_id,
                'pad_token_id': self.tokenizer.pad_token_id,
                'recompute_log_prob': False,
                'do_sample': self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                'validate': True,
            }
            print(f'test_gen_batch meta info: {test_gen_batch.meta_info}')

            # pad to be divisible by dp_size
            test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, self.actor_rollout_wg.world_size)
            test_output_gen_batch_padded = self.actor_rollout_wg.generate_sequences(test_gen_batch_padded)

            # unpad
            test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)
            print('validation generation end')

            # Store generated outputs
            output_ids = test_output_gen_batch.batch['responses']
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            sample_outputs.extend(output_texts)
            
            # 提取每个响应的思考步骤并计算MI（批量）
            # 计算当前batch的起始索引（因为我们在循环中累积sample_inputs）
            batch_start_idx = len(sample_inputs) - len(input_texts)
            
            # 先提取所有thinking steps
            for idx, output_text in enumerate(output_texts):
                thinking_steps = self._extract_thinking_steps(output_text)
                sample_thinking_steps.append(thinking_steps)
            
            # 如果启用了MI计算，批量计算当前batch的MI
            if mi_computer is not None:
                try:
                    # 准备批量数据
                    batch_problems = []
                    batch_responses = []
                    batch_gts = []
                    
                    for idx, output_text in enumerate(output_texts):
                        global_idx = batch_start_idx + idx
                        if global_idx < len(sample_inputs) and idx < len(batch_ground_truths):
                            # 从已解码的input_texts获取问题
                            input_text = sample_inputs[global_idx]
                            if '<｜User｜>' in input_text and '<｜Assistant｜>' in input_text:
                                problem = input_text.split('<｜User｜>')[1].split('<｜Assistant｜>')[0].strip()
                            else:
                                problem = input_text
                            
                            batch_problems.append(problem)
                            batch_responses.append(output_text)
                            batch_gts.append(batch_ground_truths[idx])
                        else:
                            batch_problems.append("")
                            batch_responses.append("")
                            batch_gts.append("")
                    
                    # 批量计算MI（利用分布式worker）
                    print(f"[Validation-MI] Computing MI for batch of {len(batch_problems)} samples")
                    print(f"[Validation-MI] Using {mi_computer._actor_rollout_wg.world_size} workers for distributed computation")
                    
                    mi_results_batch = mi_computer.compute_mi_for_responses_batch(
                        problems=batch_problems,
                        responses=batch_responses,
                        ground_truths=batch_gts
                    )
                    
                    # 提取MI数据（同时保存densities和deltas）并统计
                    mi_computed_count = 0
                    mi_failed_count = 0
                    total_thinking_steps = 0
                    
                    for idx, mi_result in enumerate(mi_results_batch):
                        if mi_result and mi_result.get('ok', False) and 'densities' in mi_result:
                            # 保存完整的MI结果（包括densities, deltas, tokens等）
                            sample_mi_deltas.append(mi_result)
                            mi_computed_count += 1
                            total_thinking_steps += len(mi_result['densities'])
                        else:
                            sample_mi_deltas.append(None)
                            mi_failed_count += 1
                    
                    print(f"[Validation-MI] Successfully computed: {mi_computed_count}/{len(batch_problems)} samples")
                    if mi_failed_count > 0:
                        print(f"[Validation-MI] Failed: {mi_failed_count} samples")
                    if mi_computed_count > 0:
                        print(f"[Validation-MI] Total thinking steps: {total_thinking_steps} (avg: {total_thinking_steps/mi_computed_count:.1f} steps/sample)")
                    
                except Exception as e:
                    print(f"[Warning] Batch MI computation failed: {e}")
                    import traceback
                    traceback.print_exc()
                    # Fallback: 添加None
                    for _ in output_texts:
                        sample_mi_deltas.append(None)
            else:
                # MI未启用，添加None
                for _ in output_texts:
                    sample_mi_deltas.append(None)

            test_batch = test_batch.union(test_output_gen_batch)

            # evaluate using reward_function
            result = self.val_reward_fn(test_batch, return_dict=True)
            reward_tensor = result["reward_tensor"]
            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)

            reward_extra_infos_dict["reward"].extend(scores)
            if "reward_extra_info" in result:
                for key, lst in result["reward_extra_info"].items():
                    reward_extra_infos_dict[key].extend(lst)

            data_source_lst.append(test_batch.non_tensor_batch.get('data_source', ['unknown'] * reward_tensor.shape[0]))

        self._maybe_log_val_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)

        for key_info, lst in reward_extra_infos_dict.items():
            assert len(lst) == 0 or len(lst) == len(sample_scores), f"{key_info}: {len(lst)=}, {len(sample_scores)=}"

        data_sources = np.concatenate(data_source_lst, axis=0)

        data_src2var2metric2val = process_validation_metrics(data_sources, sample_inputs, reward_extra_infos_dict)
        metric_dict = {}
        for data_source, var2metric2val in data_src2var2metric2val.items():
            core_var = "acc" if "acc" in var2metric2val else "reward"
            for var_name, metric2val in var2metric2val.items():
                n_max = max([int(name.split("@")[-1].split("/")[0]) for name in metric2val.keys()])
                for metric_name, metric_val in metric2val.items():
                    if var_name == core_var and any(
                            metric_name.startswith(pfx)
                            for pfx in ["mean", "std", "maj", "best"]) and f"@{n_max}/" in metric_name:
                        metric_sec = "val-core"
                    else:
                        metric_sec = "val-aux"
                    pfx = f"{metric_sec}/{data_source}/{var_name}/{metric_name}"
                    metric_dict[pfx] = metric_val

        save_dir = self.config.trainer.get('val_result_save_dir', None)

        if save_dir is None:
            save_dir = f'{self.config.trainer.default_local_dir}/global_step_{self.global_steps}/eval_results_len{self.config.actor_rollout_ref.rollout.val_kwargs.max_tokens}'
        os.makedirs(f'{save_dir}/data', exist_ok=True)  
        data_src2val_results = defaultdict(list)
        
        # 用于统计长度
        all_response_lengths = []
        all_thinking_lengths = []
        
        for idx, prompt in enumerate(sample_inputs):
            problem = prompt.split('<｜User｜>')[1].split('<｜Assistant｜>')[0].strip()
            # problem = prompt
            data_source = data_sources[idx]
            response = sample_outputs[idx]
            
            # 计算响应长度（token数）
            response_tokens = self.tokenizer.encode(response, add_special_tokens=False)
            response_length = len(response_tokens)
            all_response_lengths.append(response_length)
            
            # 计算思考长度（</think>之前的token数）
            thinking_length = 0
            if '</think>' in response:
                thinking_part = response.split('</think>')[0]
                thinking_tokens = self.tokenizer.encode(thinking_part, add_special_tokens=False)
                thinking_length = len(thinking_tokens)
            all_thinking_lengths.append(thinking_length)
            
            # 基础信息
            js = {
                'problem': problem,
                'model_response': sample_outputs[idx],
            }
            
            # 长度统计信息
            js['response_length'] = response_length
            js['thinking_length'] = thinking_length
            
            # 添加思考步骤信息
            if idx < len(sample_thinking_steps):
                thinking_steps = sample_thinking_steps[idx]
                js['num_thinking_steps'] = len(thinking_steps)
                
                # 检查是否有MI信息（优先使用计算的MI）
                has_mi = False
                mi_result = None
                
                # 优先使用验证时计算的MI
                if idx < len(sample_mi_deltas):
                    mi_result = sample_mi_deltas[idx]
                    if isinstance(mi_result, dict) and mi_result.get('ok', False):
                        has_mi = True
                
                # 如果没有验证MI，尝试从reward_extra_info获取
                if not has_mi and 'mi_deltas' in reward_extra_infos_dict and idx < len(reward_extra_infos_dict['mi_deltas']):
                    mi_deltas_only = reward_extra_infos_dict['mi_deltas'][idx]
                    if isinstance(mi_deltas_only, list) and len(mi_deltas_only) > 0:
                        # 兼容旧格式：只有deltas列表
                        mi_result = {'ok': True, 'densities': mi_deltas_only, 'deltas': None}
                        has_mi = True
                
                if has_mi:
                    # 提取densities和deltas
                    mi_densities = mi_result.get('densities', [])
                    mi_deltas_bits = mi_result.get('deltas', [])
                    
                    # 过滤掉None值
                    valid_densities = [d for d in mi_densities if d is not None]
                    valid_deltas = [d for d in mi_deltas_bits if d is not None] if mi_deltas_bits else []
                    
                    # MI综合信息（放在前面）
                    js['mi_available'] = True
                    if len(valid_densities) > 0:
                        js['response_mi_density_total'] = round(sum(valid_densities), 6)
                        js['response_mi_density_mean'] = round(np.mean(valid_densities), 6)
                        js['num_valid_mi_steps'] = len(valid_densities)
                        js['num_skipped_mi_steps'] = len(mi_densities) - len(valid_densities)
                        
                        # MI效率：总MI原始值(bits) / (步骤数 * 思考token数)
                        # 这个指标会用于奖励/惩罚权重计算
                        if valid_deltas and len(valid_deltas) > 0 and thinking_length > 0:
                            total_mi_bits = sum(valid_deltas)
                            num_steps = len(valid_deltas)
                            js['mi_efficiency'] = round(total_mi_bits / (num_steps * thinking_length), 6)
                        else:
                            js['mi_efficiency'] = 0.0
                    else:
                        js['response_mi_density_total'] = 0.0
                        js['response_mi_density_mean'] = 0.0
                        js['num_valid_mi_steps'] = 0
                        js['num_skipped_mi_steps'] = len(mi_densities)
                        js['mi_efficiency'] = 0.0
                    
                    # 详细的步骤-MI对应关系（放在后面）
                    js['thinking_steps'] = thinking_steps
                    steps_with_mi = []
                    for step_idx, step_text in enumerate(thinking_steps):
                        # 获取该步骤的MI数据
                        if step_idx < len(mi_densities):
                            density_value = mi_densities[step_idx]
                            delta_value = mi_deltas_bits[step_idx] if mi_deltas_bits and step_idx < len(mi_deltas_bits) else None
                            
                            if density_value is None:
                                steps_with_mi.append({
                                    'step_index': step_idx + 1,
                                    'step_text': step_text,
                                    'mi_density': None,
                                    'mi_delta_bits': None,
                                    'skipped': True,
                                    'skip_reason': 'First thinking step MI skipped (baseline transition)'
                                })
                            else:
                                step_info = {
                                    'step_index': step_idx + 1,
                                    'step_text': step_text,
                                    'mi_density': round(float(density_value), 6)
                                }
                                if delta_value is not None:
                                    step_info['mi_delta_bits'] = round(float(delta_value), 6)
                                steps_with_mi.append(step_info)
                        else:
                            # 如果MI步骤数少于thinking_steps，用None填充
                            steps_with_mi.append({
                                'step_index': step_idx + 1,
                                'step_text': step_text,
                                'mi_density': None,
                                'mi_delta_bits': None
                            })
                    js['steps_with_mi'] = steps_with_mi
                    js['mi_densities_raw'] = mi_densities  # 包含None值的完整列表
                    js['mi_deltas_bits_raw'] = mi_deltas_bits  # 原始MI值(bits)
                else:
                    # 没有MI信息
                    js['mi_available'] = False
                    js['response_mi_density_total'] = None
                    js['response_mi_density_mean'] = None
                    js['mi_note'] = "MI not computed during validation. To enable MI calculation, set mutual_information.enable_validation_mi=true"
                    
                    # 详细步骤信息（放在后面）
                    js['thinking_steps'] = thinking_steps
                    steps_with_placeholder = []
                    for step_idx, step_text in enumerate(thinking_steps):
                        steps_with_placeholder.append({
                            'step_index': step_idx + 1,
                            'step_text': step_text,
                            'mi_density': None  # 占位符，表示MI未计算
                        })
                    js['steps_with_mi'] = steps_with_placeholder
                    js['mi_densities_raw'] = None  # 保持结构完整性
            
            # 添加其他reward_extra_info中的信息
            for key, infos in reward_extra_infos_dict.items():
                # print(key, infos[idx].__class__, infos[idx])
                if key != 'mi_deltas':  # mi_deltas已经被处理过了
                    js[key] = infos[idx]
            
            data_src2val_results[data_source].append(js)
        # 计算MI统计信息并添加到overall_metrics
        # 检查是否有有效的MI数据
        has_mi_data = False
        if len(sample_mi_deltas) > 0:
            has_mi_data = any(isinstance(mi, dict) and mi.get('ok', False) for mi in sample_mi_deltas)
        
        if has_mi_data:
            # 收集所有有效的MI数据
            all_response_mi_totals = []  # 响应级MI密度总和
            all_step_mi_values = []  # 所有步骤级MI密度值
            all_mi_efficiencies = []  # MI效率：总MI原始值(bits) / (步骤数 * 思考token数)
            
            for idx in range(len(sample_inputs)):
                if idx < len(sample_mi_deltas):
                    mi_result = sample_mi_deltas[idx]
                    if isinstance(mi_result, dict) and mi_result.get('ok', False):
                        # 提取densities和deltas
                        mi_densities = mi_result.get('densities', [])
                        mi_deltas_bits = mi_result.get('deltas', [])
                        
                        # 过滤掉None值（第1步的MI被跳过）
                        valid_densities = [d for d in mi_densities if d is not None]
                        valid_deltas = [d for d in mi_deltas_bits if d is not None] if mi_deltas_bits else []
                        
                        if len(valid_densities) > 0:
                            # 响应级：该响应的MI密度总和（只计算有效值）
                            response_mi_density_total = sum(valid_densities)
                            all_response_mi_totals.append(response_mi_density_total)
                            
                            # 步骤级：收集所有步骤的MI密度值（只收集有效值）
                            all_step_mi_values.extend(valid_densities)
                            
                            # 计算该样本的MI效率指标
                            if idx < len(all_thinking_lengths) and all_thinking_lengths[idx] > 0:
                                thinking_tokens = all_thinking_lengths[idx]
                                
                                # MI效率: 总MI原始值(bits) / (步骤数 * 思考token数)
                                if valid_deltas and len(valid_deltas) > 0:
                                    total_mi_bits = sum(valid_deltas)
                                    num_steps = len(valid_deltas)
                                    mi_efficiency = total_mi_bits / (num_steps * thinking_tokens)
                                    all_mi_efficiencies.append(mi_efficiency)
            
            # 计算统计指标
            if len(all_response_mi_totals) > 0:
                metric_dict['val-mi/response_density/mean'] = float(np.mean(all_response_mi_totals))
                metric_dict['val-mi/response_density/std'] = float(np.std(all_response_mi_totals))
                metric_dict['val-mi/response_density/median'] = float(np.median(all_response_mi_totals))
                metric_dict['val-mi/response_density/min'] = float(np.min(all_response_mi_totals))
                metric_dict['val-mi/response_density/max'] = float(np.max(all_response_mi_totals))
                metric_dict['val-mi/response_density/count'] = len(all_response_mi_totals)
            
            if len(all_step_mi_values) > 0:
                metric_dict['val-mi/step_density/mean'] = float(np.mean(all_step_mi_values))
                metric_dict['val-mi/step_density/std'] = float(np.std(all_step_mi_values))
                metric_dict['val-mi/step_density/median'] = float(np.median(all_step_mi_values))
                metric_dict['val-mi/step_density/min'] = float(np.min(all_step_mi_values))
                metric_dict['val-mi/step_density/max'] = float(np.max(all_step_mi_values))
                metric_dict['val-mi/step_density/count'] = len(all_step_mi_values)
                
                # 额外统计：正负MI密度的比例
                positive_mi = [v for v in all_step_mi_values if v > 0]
                negative_mi = [v for v in all_step_mi_values if v < 0]
                metric_dict['val-mi/step_density/positive_ratio'] = len(positive_mi) / len(all_step_mi_values) if len(all_step_mi_values) > 0 else 0.0
                metric_dict['val-mi/step_density/negative_ratio'] = len(negative_mi) / len(all_step_mi_values) if len(all_step_mi_values) > 0 else 0.0
                
                if len(positive_mi) > 0:
                    metric_dict['val-mi/step_density/positive_mean'] = float(np.mean(positive_mi))
                if len(negative_mi) > 0:
                    metric_dict['val-mi/step_density/negative_mean'] = float(np.mean(negative_mi))
            
            # MI效率统计（总MI原始值(bits) / (步骤数 * 思考token数)）
            if len(all_mi_efficiencies) > 0:
                metric_dict['val-mi/efficiency/mean'] = float(np.mean(all_mi_efficiencies))
                metric_dict['val-mi/efficiency/std'] = float(np.std(all_mi_efficiencies))
                metric_dict['val-mi/efficiency/median'] = float(np.median(all_mi_efficiencies))
                metric_dict['val-mi/efficiency/min'] = float(np.min(all_mi_efficiencies))
                metric_dict['val-mi/efficiency/max'] = float(np.max(all_mi_efficiencies))
        
        # 添加长度统计到overall_metrics（只保存平均值，不保存其他统计指标）
        if len(all_response_lengths) > 0:
            metric_dict['val-length/response_length'] = float(np.mean(all_response_lengths))
        
        if len(all_thinking_lengths) > 0:
            # 过滤掉0值（没有思考的样本）
            non_zero_thinking_lengths = [l for l in all_thinking_lengths if l > 0]
            if len(non_zero_thinking_lengths) > 0:
                metric_dict['val-length/thinking_length'] = float(np.mean(non_zero_thinking_lengths))
            
            print(f'\n[MI Density Statistics]')
            response_mi_mean = metric_dict.get("val-mi/response_density/mean", None)
            step_mi_mean = metric_dict.get("val-mi/step_density/mean", None)
            positive_ratio = metric_dict.get("val-mi/step_density/positive_ratio", None)
            mi_efficiency_mean = metric_dict.get("val-mi/efficiency/mean", None)
            
            if response_mi_mean is not None:
                print(f'  Response-level MI Density (mean): {response_mi_mean:.4f} bits/token')
            else:
                print(f'  Response-level MI Density (mean): N/A')
                
            if step_mi_mean is not None:
                print(f'  Step-level MI Density (mean): {step_mi_mean:.4f} bits/token')
            else:
                print(f'  Step-level MI Density (mean): N/A')
            
            if mi_efficiency_mean is not None:
                print(f'  MI Efficiency (mean): {mi_efficiency_mean:.6f} [sum(MI_bits)/(steps*thinking_tokens)]')
            else:
                print(f'  MI Efficiency (mean): N/A')
                
            if positive_ratio is not None:
                print(f'  Positive MI Density ratio: {positive_ratio:.2%}')
            else:
                print(f'  Positive MI Density ratio: N/A')
        
        # 打印长度统计
        print(f'\n[Length Statistics]')
        response_len = metric_dict.get('val-length/response_length', None)
        thinking_len = metric_dict.get('val-length/thinking_length', None)
        
        if response_len is not None:
            print(f'  Response length (avg): {response_len:.1f} tokens')
        else:
            print(f'  Response length (avg): N/A')
        
        if thinking_len is not None:
            print(f'  Thinking length (avg): {thinking_len:.1f} tokens')
        else:
            print(f'  Thinking length (avg): N/A')
        
        for data_source, results in data_src2val_results.items():
            json.dump(results, open(f'{save_dir}/data/{data_source}.json', 'w'), indent=2, ensure_ascii=False)
        
        # 清理 overall_metrics.json，只保留核心指标
        # 移除冗余的详细指标（如 val-aux/ 下的所有指标，这些在详细 JSON 中已有）
        clean_metric_dict = {}
        
        # 保留的指标类型：
        # 1. val-core/* - 核心性能指标（acc, reward）
        # 2. val-mi/* - MI 统计指标  
        # 3. val-length/* - 长度统计
        for key, value in metric_dict.items():
            if key.startswith('val-core/') or key.startswith('val-mi/') or key.startswith('val-length/'):
                clean_metric_dict[key] = value
        
        # 如果没有 val-core 指标（可能是旧版本），保留一些基本的 val-aux 指标
        if not any(k.startswith('val-core/') for k in clean_metric_dict.keys()):
            for key, value in metric_dict.items():
                if key.startswith('val-aux/') and any(x in key for x in ['/acc/', '/reward/', '/score/']):
                    # 只保留均值、中位数、最大最小值
                    if any(x in key for x in ['mean@', 'median@', 'min@', 'max@', 'std@']):
                        clean_metric_dict[key] = value
        
        json.dump(clean_metric_dict, open(f'{save_dir}/overall_metrics.json', 'w'), indent=2, ensure_ascii=False)
        print(f'\n\nSAVE PREDICTION in: {save_dir}\n\n')

        return metric_dict

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from verl.utils.tracking import Tracking
        from omegaconf import OmegaConf

        logger = Tracking(project_name=self.config.trainer.project_name,
                          experiment_name=self.config.trainer.experiment_name,
                          default_backend=self.config.trainer.logger,
                          config=OmegaConf.to_container(self.config, resolve=True))

        self.global_steps = 0

        # load checkpoint before doing anything
        self._load_checkpoint()

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and self.config.trainer.get('val_before_train', True):
            val_metrics = self._validate()
            pprint(f'Initial validation metrics: {val_metrics}')
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get('val_only', False):
                return

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}
                timing_raw = {}

                batch: DataProto = DataProto.from_single_dict(batch_dict)

                # pop those keys for generation
                if 'multi_modal_inputs' in batch.non_tensor_batch.keys():
                    gen_batch = batch.pop(
                        batch_keys=['input_ids', 'attention_mask', 'position_ids'],
                        non_tensor_batch_keys=['raw_prompt_ids', 'multi_modal_data', 'multi_modal_inputs'],
                    )
                else:
                    gen_batch = batch.pop(
                        batch_keys=['input_ids', 'attention_mask', 'position_ids'],
                        non_tensor_batch_keys=['raw_prompt_ids'],
                    )

                is_last_step = self.global_steps >= self.total_training_steps

                with _timer('step', timing_raw):
                    # generate a batch
                    with _timer('gen', timing_raw):
                        gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
                    
                    # 计算MI（模仿validation策略）
                    if self.training_mi_computer is not None:
                        print(f"[Training-MI] Computing MI for {len(gen_batch_output)} generated samples...")
                        try:
                            # 初始化MI字段
                            gen_batch_output.non_tensor_batch['mi_computed'] = np.array([False] * len(gen_batch_output), dtype=bool)
                            gen_batch_output.non_tensor_batch['mi_densities'] = np.array([None] * len(gen_batch_output), dtype=object)
                            gen_batch_output.non_tensor_batch['mi_deltas'] = np.array([None] * len(gen_batch_output), dtype=object)
                            
                            # 准备数据
                            batch_problems = []
                            batch_responses = []
                            batch_gts = []
                            
                            for i in range(len(gen_batch_output)):
                                data_item = gen_batch_output[i]
                                
                                # Decode
                                response_ids = data_item.batch['responses']
                                attention_mask = data_item.batch['attention_mask']
                                prompt_length = data_item.batch['prompts'].shape[-1]
                                valid_response_length = attention_mask[prompt_length:].sum().item()
                                valid_response_ids = response_ids[:valid_response_length]
                                response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
                                
                                # Decode prompt for problem
                                prompt_ids = data_item.batch['prompts']
                                valid_prompt_length = attention_mask[:prompt_length].sum().item()
                                valid_prompt_ids = prompt_ids[-valid_prompt_length:]
                                prompt_str = self.tokenizer.decode(valid_prompt_ids, skip_special_tokens=True)
                                
                                if '<｜User｜>' in prompt_str and '<｜Assistant｜>' in prompt_str:
                                    problem = prompt_str.split('<｜User｜>')[1].split('<｜Assistant｜>')[0].strip()
                                else:
                                    problem = prompt_str
                                
                                gt = data_item.non_tensor_batch.get('reward_model', {}).get('ground_truth', '')
                                
                                batch_problems.append(problem)
                                batch_responses.append(response_str)
                                batch_gts.append(gt)
                            
                            # 批量计算MI
                            mi_results = self.training_mi_computer.compute_mi_for_responses_batch(
                                problems=batch_problems,
                                responses=batch_responses,
                                ground_truths=batch_gts
                            )
                            
                            # 将MI结果注入到gen_batch_output
                            for i, mi_result in enumerate(mi_results):
                                if mi_result and mi_result.get('ok', False):
                                    gen_batch_output.non_tensor_batch['mi_computed'][i] = True
                                    gen_batch_output.non_tensor_batch['mi_densities'][i] = mi_result.get('densities', [])
                                    gen_batch_output.non_tensor_batch['mi_deltas'][i] = mi_result.get('deltas', [])
                                else:
                                    gen_batch_output.non_tensor_batch['mi_computed'][i] = False
                            
                            print(f"[Training-MI] MI computation completed for {len(mi_results)} samples")
                        except Exception as e:
                            print(f"[Training-MI] MI computation failed: {e}")
                            import traceback
                            traceback.print_exc()

                    if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                        with _timer('gen_max', timing_raw):
                            gen_baseline_batch = deepcopy(gen_batch)
                            gen_baseline_batch.meta_info['do_sample'] = False
                            gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)

                            batch = batch.union(gen_baseline_output)
                            reward_baseline_tensor = self.reward_fn(batch)
                            reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                            batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))

                            batch.batch['reward_baselines'] = reward_baseline_tensor

                            del gen_baseline_batch, gen_baseline_output

                    batch.non_tensor_batch['uid'] = np.array([str(uuid.uuid4()) for _ in range(len(batch.batch))],
                                                             dtype=object)
                    # repeat to align with repeated responses in rollout
                    batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                    batch = batch.union(gen_batch_output)

                    batch.batch['response_mask'] = compute_response_mask(batch)
                    # balance the number of valid tokens on each dp rank.
                    # Note that this breaks the order of data inside the batch.
                    # Please take care when you implement group based adv computation such as GRPO and rloo
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    # compute global_valid tokens
                    batch.meta_info['global_token_num'] = torch.sum(batch.batch['attention_mask'], dim=-1).tolist()

                    # recompute old_log_probs
                    with _timer('old_log_prob', timing_raw):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        batch = batch.union(old_log_prob)

                    if self.use_reference_policy:
                        # compute reference log_prob
                        with _timer('ref', timing_raw):
                            ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    # compute values
                    if self.use_critic:
                        with _timer('values', timing_raw):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    with _timer('adv', timing_raw):
                        # compute scores. Support both model and function-based.
                        # We first compute the scores using reward model. Then, we call reward_fn to combine
                        # the results from reward model and rule-based results.
                        if self.use_rm:
                            # we first compute reward model score
                            reward_tensor = self.rm_wg.compute_rm_score(batch)
                            batch = batch.union(reward_tensor)

                        # we combine with rule-based rm
                        reward_extra_infos_dict: dict[str, list]
                        try:
                            reward_result = self.reward_fn(batch, return_dict=True)
                            reward_tensor = reward_result['reward_tensor']
                            reward_extra_infos_dict = reward_result['reward_extra_info']
                        except Exception as e:
                            print(f'Error in reward_fn: {e}')
                            reward_tensor = self.reward_fn(batch)
                            reward_extra_infos_dict = {}

                        batch.batch['token_level_scores'] = reward_tensor

                        print(f'{list(reward_extra_infos_dict.keys())=}')
                        if reward_extra_infos_dict:
                            # 对于嵌套列表（如 mi_densities, mi_deltas），使用 dtype=object
                            updated_dict = {}
                            for k, v in reward_extra_infos_dict.items():
                                if k in ['mi_densities', 'mi_deltas', 'thinking_steps']:
                                    # 这些字段是不同长度的列表，需要 object 类型
                                    updated_dict[k] = np.array(v, dtype=object)
                                else:
                                    updated_dict[k] = np.array(v)
                            batch.non_tensor_batch.update(updated_dict)
                        metrics.update(compute_adapt_think_metrics(batch=batch))

                        # compute rewards. apply_kl_penalty if available
                        if self.config.algorithm.use_kl_in_reward:
                            batch, kl_metrics = apply_kl_penalty(batch,
                                                                 kl_ctrl=self.kl_ctrl_in_reward,
                                                                 kl_penalty=self.config.algorithm.kl_penalty)
                            metrics.update(kl_metrics)
                        else:
                            batch.batch['token_level_rewards'] = batch.batch['token_level_scores']

                        # compute advantages, executed on the driver process
                        batch = compute_advantage(batch,
                                                  adv_estimator=self.config.algorithm.adv_estimator,
                                                  gamma=self.config.algorithm.gamma,
                                                  lam=self.config.algorithm.lam,
                                                  num_repeat=self.config.actor_rollout_ref.rollout.n)

                    # update critic
                    if self.use_critic:
                        with _timer('update_critic', timing_raw):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info['metrics'])
                        metrics.update(critic_output_metrics)

                    # implement critic warmup
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        # update actor
                        with _timer('update_actor', timing_raw):
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        actor_output_metrics = reduce_metrics(actor_output.meta_info['metrics'])
                        metrics.update(actor_output_metrics)

                    # validate
                    if self.val_reward_fn is not None and self.config.trainer.test_freq > 0 and \
                        (is_last_step or  self.global_steps % self.config.trainer.test_freq == 0):
                        with _timer('testing', timing_raw):
                            val_metrics: dict = self._validate()
                            if is_last_step:
                                last_val_metrics = val_metrics
                        metrics.update(val_metrics)

                    if self.config.trainer.save_freq > 0 and ( is_last_step or \
                            self.global_steps % self.config.trainer.save_freq == 0):
                        with _timer('save_checkpoint', timing_raw):
                            self._save_checkpoint()

                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))

                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=self.global_steps)
                
                # 保存训练数据（复用reward_manager的decode结果，0额外开销）
                if self.config.trainer.get('save_training_data', False):
                    self._save_training_data(batch)

                if is_last_step:
                    pprint(f'Final validation metrics: {last_val_metrics}')
                    progress_bar.close()
                    return

                progress_bar.update(1)
                self.global_steps += 1
