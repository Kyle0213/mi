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
互信息计算组件 - 用于在 rollout 之后计算思考链对答案的信息增益
基于 t1.py 的逻辑，适配 verl 框架
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from verl import DataProto
from collections import defaultdict

LN2 = np.log(2.0)


class MutualInformationComputer:
    """
    计算思考链中每一步对答案的互信息增益
    
    核心思想：
    - baseline: logP(Answer | Question)
    - step s:   logP(Answer | Question, Think_1, ..., Think_s)
    - ΔI_s = logP(A|Q,T1..Ts) - logP(A|Q,T1..Ts-1)  (信息增益)
    """
    
    def __init__(self, 
                 tokenizer,
                 model=None,
                 device=None,
                 enable_computation: bool = True,
                 num_examine: int = 3,
                 think_separator: str = "\n\n",
                 think_start_token: str = "<think>",
                 think_end_token: str = "</think>",
                 mi_batch_size: int = 128):
        """
        Args:
            tokenizer: tokenizer 用于编码/解码
            model: 用于计算 logprob 的模型（如果为 None，只记录 token 信息）
            device: 计算设备
            enable_computation: 是否启用互信息计算（计算成本较高）
            num_examine: 打印前几个样本的详细信息
            think_separator: 思考句子的分隔符
            think_start_token: 思考开始标记
            think_end_token: 思考结束标记
        """
        self.tokenizer = tokenizer
        self.model = model
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.enable_computation = enable_computation
        self.num_examine = num_examine
        self.think_separator = think_separator
        self.think_start_token = think_start_token
        self.think_end_token = think_end_token
        self.mi_batch_size = mi_batch_size  # MI批量计算的最大batch大小
        
    def extract_thinking_and_answer(self, response_str: str) -> Tuple[List[str], str]:
        """
        从完整的 response 中提取思考句子和答案
        
        Args:
            response_str: 完整的模型输出
            
        Returns:
            thinking_sentences: 思考句子列表
            answer: 答案部分
        """
        # 分割思考和答案
        if self.think_end_token in response_str:
            parts = response_str.split(self.think_end_token, 1)
            thinking_part = parts[0]
            answer = parts[1].strip() if len(parts) > 1 else ""
            
            # 移除 <think> 标记
            if self.think_start_token in thinking_part:
                thinking_part = thinking_part.split(self.think_start_token, 1)[1]
            
            # 分割思考句子
            thinking_sentences = [
                seg.strip() 
                for seg in thinking_part.split(self.think_separator) 
                if seg.strip()
            ]
        else:
            # 没有思考标记，全部视为答案
            thinking_sentences = []
            answer = response_str.strip()
            
        return thinking_sentences, answer
    
    def _compute_logprob_via_worker_batch(self,
                                          prompt_ids_list: List[torch.Tensor],
                                          answer_ids_list: List[torch.Tensor],
                                          use_vllm_stable: bool = False) -> List[Tuple[float, int]]:
        """
        批量通过worker计算log probability（支持分布式）
        
        Args:
            prompt_ids_list: List of prompt token ids
            answer_ids_list: List of answer token ids
            
        Returns:
            List of (log_prob, answer_len) tuples
        """
        from verl import DataProto
        from tensordict import TensorDict
        import torch.nn.functional as F
        
        if len(prompt_ids_list) == 0:
            return []
        
        # 获取worker数量
        world_size = self._actor_rollout_wg.world_size
        
        # Pad batch到worker数量的倍数
        original_size = len(prompt_ids_list)
        pad_size = (world_size - original_size % world_size) % world_size
        
        if pad_size > 0:
            # 复制最后一个样本来padding
            prompt_ids_list = prompt_ids_list + [prompt_ids_list[-1]] * pad_size
            answer_ids_list = answer_ids_list + [answer_ids_list[-1]] * pad_size
        
        # 找到最大长度用于padding
        max_prompt_len = max(len(p) for p in prompt_ids_list)
        max_answer_len = max(len(a) for a in answer_ids_list)
        
        # 构造批量数据
        batch_size = len(prompt_ids_list)
        prompts_batch = []
        responses_batch = []
        answer_lens = []
        prompt_lens = []
        
        for prompt_ids, answer_ids in zip(prompt_ids_list, answer_ids_list):
            # Pad prompt
            padded_prompt = F.pad(prompt_ids, (0, max_prompt_len - len(prompt_ids)), value=self.tokenizer.pad_token_id)
            prompts_batch.append(padded_prompt)
            prompt_lens.append(len(prompt_ids))
            
            # Pad answer
            padded_answer = F.pad(answer_ids, (0, max_answer_len - len(answer_ids)), value=self.tokenizer.pad_token_id)
            responses_batch.append(padded_answer)
            answer_lens.append(len(answer_ids))
        
        # Stack成batch
        prompts_tensor = torch.stack(prompts_batch, dim=0)  # [batch_size, max_prompt_len]
        responses_tensor = torch.stack(responses_batch, dim=0)  # [batch_size, max_answer_len]
        
        # 构造完整序列（prompt + response拼接）
        input_ids = torch.cat([prompts_tensor, responses_tensor], dim=1)  # [batch_size, max_prompt_len + max_answer_len]
        full_seq_len = input_ids.shape[1]
        
        # 构造attention_mask: 根据实际长度标记有效token
        attention_mask = torch.zeros(batch_size, full_seq_len, dtype=torch.long)
        for i, (prompt_len, answer_len) in enumerate(zip(prompt_lens, answer_lens)):
            # prompt部分有效token
            attention_mask[i, :prompt_len] = 1
            # response部分有效token（从max_prompt_len开始）
            attention_mask[i, max_prompt_len:max_prompt_len+answer_len] = 1
        
        # position_ids
        position_ids = torch.arange(full_seq_len).unsqueeze(0).expand(batch_size, -1)
        
        # 构造DataProto（使用compute_log_prob期望的格式）
        batch_dict = TensorDict({
            'input_ids': input_ids,  # [batch_size, full_seq_len] - 完整序列
            'responses': responses_tensor,  # [batch_size, max_answer_len]
            'attention_mask': attention_mask,  # [batch_size, full_seq_len]
            'position_ids': position_ids  # [batch_size, full_seq_len]
        }, batch_size=[batch_size])
        
        data = DataProto(batch=batch_dict)
        
        # 调用worker计算log prob
        # 如果启用 vLLM 稳定模式，使用 vLLM；否则使用 FSDP
        if use_vllm_stable:
            result = self._actor_rollout_wg.compute_mi_via_vllm_stable(data)
        else:
            # 使用 FSDP actor 模型计算 log prob
            result = self._actor_rollout_wg.compute_log_prob(data)
        
        old_log_probs = result.batch['old_log_probs']  # [batch_size, max_answer_len]
        
        # 提取每个样本的总log prob
        results = []
        for i in range(original_size):  # 只取原始样本，不包括padding
            answer_len = answer_lens[i]
            if answer_len > 0:
                total_log_prob = old_log_probs[i, :answer_len].sum().item()
            else:
                total_log_prob = 0.0
            results.append((total_log_prob, answer_len))
        
        return results
    
    def _compute_logprob_via_worker(self, 
                                    prompt_ids: torch.Tensor,
                                    answer_ids: torch.Tensor) -> Tuple[float, int]:
        """
        通过worker的compute_log_prob方法计算log probability（单样本）
        内部调用批量版本
        """
        results = self._compute_logprob_via_worker_batch([prompt_ids], [answer_ids])
        return results[0] if results else (0.0, 0)
    
    def compute_logprob_for_answer(self, 
                                   prompt_ids: torch.Tensor,
                                   answer_ids: torch.Tensor) -> Tuple[float, int]:
        """
        计算答案在给定 prompt 下的对数概率
        
        Args:
            prompt_ids: [prompt_len] prompt token ids
            answer_ids: [answer_len] answer token ids
            
        Returns:
            log_prob_nat: 自然对数概率
            answer_len: 答案长度
        """
        # 如果使用worker计算，调用远程方法
        if hasattr(self, '_use_worker') and self._use_worker:
            return self._compute_logprob_via_worker(prompt_ids, answer_ids)
        
        if self.model is None or not self.enable_computation:
            return 0.0, len(answer_ids)
        
        # 拼接成完整序列
        full_ids = torch.cat([prompt_ids, answer_ids], dim=0).unsqueeze(0).to(self.device)
        prompt_len = len(prompt_ids)
        answer_len = len(answer_ids)
        
        if answer_len <= 0:
            return 0.0, 0
        
        with torch.no_grad():
            # 前向传播
            if self.device.type == "cuda":
                amp_dtype = torch.float16 if self.model.dtype == torch.float16 else torch.bfloat16
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    outputs = self.model(full_ids)
            else:
                outputs = self.model(full_ids)
            
            logits = outputs.logits  # [1, seq_len, vocab_size]
            
            # 计算答案部分的 log prob
            # 用位置 i-1 的 logits 预测位置 i 的 token
            ans_logits = logits[:, prompt_len-1:prompt_len-1+answer_len, :]  # [1, answer_len, V]
            ans_tokens = full_ids[:, prompt_len:prompt_len+answer_len]  # [1, answer_len]
            
            log_probs = F.log_softmax(ans_logits, dim=-1)
            token_log_probs = log_probs.gather(-1, ans_tokens.unsqueeze(-1)).squeeze(-1)
            total_log_prob_nat = token_log_probs.sum().item()
            
        return total_log_prob_nat, answer_len
    
    def compute_mi_for_response(self,
                               problem: str,
                               response: str,
                               ground_truth: str = "",
                               model=None) -> Dict[str, Any]:
        """
        简化版MI计算接口，用于验证阶段
        
        Args:
            problem: 问题文本
            response: 模型响应
            ground_truth: 标准答案（可选）
            model: 模型（可选，使用self.model如果未提供）
            
        Returns:
            包含mi_deltas的字典
        """
        # 调用完整版本
        result = self.compute_mi_for_one_sample(
            prompt_str=problem,
            response_str=response,
            acc=0,  # acc不影响MI计算
            examine=False
        )
        return result
    
    def compute_mi_for_responses_batch(self,
                                       problems: List[str],
                                       responses: List[str],
                                       ground_truths: List[str]) -> List[dict]:
        """
        批量计算MI
        
        优先使用HF KV cache（如果模型可用），否则使用worker batch
        
        Args:
            problems: 问题列表
            responses: 响应列表
            ground_truths: 标准答案列表
            
        Returns:
            List of dicts with MI results
        """
        # 优先尝试 vLLM 稳定模式（如果可用）
        if hasattr(self, '_use_worker') and self._use_worker:
            # 检查是否有 vLLM 稳定模式方法
            if hasattr(self._actor_rollout_wg, 'compute_mi_via_vllm_stable'):
                try:
                    print(f"[MI-Batch] Trying vLLM stable mode for {len(problems)} samples")
                    # 使用优化的批量计算，但通过 vLLM 稳定模式获取 logprobs
                    return self._compute_mi_batch_optimized_vllm(problems, responses, ground_truths)
                except Exception as e:
                    error_msg = str(e)
                    print(f"[MI-Batch] ⚠️ vLLM stable mode failed: {error_msg[:200]}")
                    if "CUDA" in error_msg or "illegal" in error_msg:
                        print(f"[MI-Batch] CUDA error detected - this might require actor restart")
                    print(f"[MI-Batch] Falling back to FSDP worker batch")
            
            # Fallback：worker batch（FSDP）
            print(f"[MI-Batch] Using FSDP worker batch")
            return self._compute_mi_batch_optimized(problems, responses, ground_truths)
        
        # Fallback：逐个计算（本地模式）
        results = []
        for p, r, g in zip(problems, responses, ground_truths):
            result = self.compute_mi_for_response(p, r, g)
            results.append(result)
        return results
    
    def _compute_mi_batch_optimized_vllm(self,
                                         problems: List[str],
                                         responses: List[str],
                                         ground_truths: List[str]) -> List[dict]:
        """
        使用 vLLM 稳定模式的批量优化 MI 计算
        
        核心优化：
        1. 调用 worker 的 compute_mi_via_vllm_stable 方法
        2. 使用稳定的 vLLM 参数（temperature=0, 贪心）
        3. 前缀缓存优化（按长度排序）
        """
        # 复用 _compute_mi_batch_optimized 的逻辑
        # 唯一区别：使用 vLLM 而不是 FSDP compute_log_prob
        return self._compute_mi_batch_optimized(problems, responses, ground_truths, use_vllm_stable=True)
    
    def _compute_mi_batch_optimized(self,
                                    problems: List[str],
                                    responses: List[str],
                                    ground_truths: List[str],
                                    use_vllm_stable: bool = False) -> List[dict]:
        """
        批量优化：打包所有样本的所有thinking步骤，一次性计算
        
        使用self.mi_batch_size控制最大batch大小，避免OOM
        """
        all_prompt_ids = []
        all_answer_ids = []
        sample_step_mapping = []  # [(sample_idx, step_idx, total_steps, thinking_sents), ...]
        
        # 为每个样本准备所有步骤的输入
        for sample_idx, (problem, response, gt) in enumerate(zip(problems, responses, ground_truths)):
            # 提取thinking和answer
            thinking_sentences, answer = self.extract_thinking_and_answer(response)
            
            if not answer:
                # 没有有效answer，跳过
                sample_step_mapping.append((sample_idx, -1, 0, []))
                continue
            
            # 编码
            prompt_ids = torch.tensor(self.tokenizer.encode(problem, add_special_tokens=False), dtype=torch.long)
            answer_ids = torch.tensor(self.tokenizer.encode(answer, add_special_tokens=False), dtype=torch.long)
            
            if len(answer_ids) == 0:
                sample_step_mapping.append((sample_idx, -1, 0, []))
                continue
            
            # Step 0: Baseline (Question + Answer)
            all_prompt_ids.append(prompt_ids)
            all_answer_ids.append(answer_ids)
            sample_step_mapping.append((sample_idx, 0, len(thinking_sentences), thinking_sentences))
            
            # Step 1...N: 依次添加thinking步骤
            for step_idx in range(1, len(thinking_sentences) + 1):
                # 构建包含前step_idx个思考句子的prompt
                thinking_part = self.think_separator.join(thinking_sentences[:step_idx])
                full_prompt_str = f"{problem}{self.think_start_token}{thinking_part}{self.think_end_token}\n\n"
                full_prompt_ids = torch.tensor(self.tokenizer.encode(full_prompt_str, add_special_tokens=False), dtype=torch.long)
                
                all_prompt_ids.append(full_prompt_ids)
                all_answer_ids.append(answer_ids)
                sample_step_mapping.append((sample_idx, step_idx, len(thinking_sentences), thinking_sentences))
        
        # 批量计算所有的log probs（考虑batch size限制，可能分多次）
        print(f"[MI-Batch] Computing {len(all_prompt_ids)} log probs (samples={len(problems)}, batch_size={self.mi_batch_size})")
        
        if len(all_prompt_ids) <= self.mi_batch_size:
            # 一次性计算
            all_lls_tuples = self._compute_logprob_via_worker_batch(all_prompt_ids, all_answer_ids, use_vllm_stable)
        else:
            # 分批计算
            all_lls_tuples = []
            num_batches = (len(all_prompt_ids) + self.mi_batch_size - 1) // self.mi_batch_size
            print(f"[MI-Batch] Splitting into {num_batches} batches to avoid OOM")
            
            for batch_idx in range(num_batches):
                start_idx = batch_idx * self.mi_batch_size
                end_idx = min((batch_idx + 1) * self.mi_batch_size, len(all_prompt_ids))
                
                batch_prompt_ids = all_prompt_ids[start_idx:end_idx]
                batch_answer_ids = all_answer_ids[start_idx:end_idx]
                
                print(f"[MI-Batch] Processing batch {batch_idx+1}/{num_batches} ({len(batch_prompt_ids)} items)")
                batch_lls = self._compute_logprob_via_worker_batch(batch_prompt_ids, batch_answer_ids, use_vllm_stable)
                all_lls_tuples.extend(batch_lls)
        
        # 提取log probs（忽略answer_len）
        try:
            all_lls = [ll for ll, ans_len in all_lls_tuples]
            print(f"[MI-Batch] Extracted {len(all_lls)} log probs, first few: {all_lls[:3] if len(all_lls) > 0 else []}")
        except Exception as e:
            print(f"[MI-Batch] ERROR extracting log probs: {e}, all_lls_tuples type: {type(all_lls_tuples)}")
            if len(all_lls_tuples) > 0:
                print(f"[MI-Batch] First element type: {type(all_lls_tuples[0])}, value: {all_lls_tuples[0]}")
            raise
        
        # 重组结果（按样本）
        results = []
        ll_idx = 0
        
        for sample_idx in range(len(problems)):
            # 收集该样本的所有ll
            sample_lls = []
            num_steps = 0
            thinking_sents = []
            
            for map_idx, (s_idx, step_idx, total_steps, sents) in enumerate(sample_step_mapping):
                if s_idx == sample_idx:
                    if step_idx == -1:
                        # 无效样本
                        results.append({'ok': False, 'reason': 'empty_answer', 'deltas': [], 'densities': []})
                        break
                    
                    sample_lls.append(all_lls[map_idx])
                    if step_idx == 0:
                        num_steps = total_steps
                        thinking_sents = sents
            else:
                # 计算ΔI（差分）
                if len(sample_lls) > 0:
                    deltas = []  # MI原始值(bits)
                    densities = []  # MI密度(bits/token)
                    
                    ll_prev = sample_lls[0]  # baseline
                    
                    # 第1步跳过（baseline transition）
                    deltas.append(None)
                    densities.append(None)
                    
                    # 从第2步开始计算
                    for step_idx in range(1, len(sample_lls)):
                        ll_curr = sample_lls[step_idx]
                        
                        # 调试：检查类型
                        if not isinstance(ll_curr, (int, float)) or not isinstance(ll_prev, (int, float)):
                            print(f"[MI-Batch] ERROR: ll_curr type={type(ll_curr)}, ll_prev type={type(ll_prev)}")
                            print(f"[MI-Batch] ll_curr={ll_curr}, ll_prev={ll_prev}")
                            raise TypeError(f"Expected float, got ll_curr={type(ll_curr)}, ll_prev={type(ll_prev)}")
                        
                        delta_nat = ll_curr - ll_prev  # 自然对数
                        delta_bits = delta_nat / LN2  # 转换为bits
                        
                        # 计算该步骤的token数
                        if step_idx <= len(thinking_sents):
                            step_text = thinking_sents[step_idx - 1]
                            step_tokens = self.tokenizer.encode(step_text, add_special_tokens=False)
                            step_len = len(step_tokens)
                            density = delta_bits / max(step_len, 1)  # bits/token
                        else:
                            density = 0.0
                        
                        deltas.append(delta_bits)
                        densities.append(density)
                        ll_prev = ll_curr
                    
                    results.append({
                        'ok': True,
                        'deltas': deltas,
                        'densities': densities,
                        'num_thinking_steps': num_steps
                    })
                else:
                    results.append({'ok': False, 'reason': 'no_lls', 'deltas': [], 'densities': []})
        
        print(f"[MI-Batch] Batch computation completed, computed {len(all_lls)} log probs for {len(results)} samples")
        return results
    
    def _compute_logprob_with_kvcache(self, prompt_ids, answer_ids, past_key_values=None):
        """
        使用HuggingFace past_key_values计算log prob（支持增量KV cache）
        
        Args:
            prompt_ids: tensor [prompt_len] - 新增的prompt部分
            answer_ids: tensor [answer_len]  
            past_key_values: 之前步骤的KV cache（None表示完整计算）
            
        Returns:
            (log_prob, new_past_key_values): (float, past_key_values)
        """
        if not hasattr(self, '_actor_model') or self._actor_model is None:
            # 没有模型引用，返回dummy值
            return 0.0, None
        
        # 准备输入
        if past_key_values is None:
            # 完整计算：prompt + answer
            full_ids = torch.cat([prompt_ids, answer_ids]).unsqueeze(0)  # [1, seq_len]
        else:
            # 增量计算：只输入新增的prompt部分 + answer
            full_ids = torch.cat([prompt_ids, answer_ids]).unsqueeze(0)
        
        # 移动到GPU
        device = next(self._actor_model.parameters()).device
        full_ids = full_ids.to(device)
        
        # Forward with KV cache
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            outputs = self._actor_model(
                input_ids=full_ids,
                past_key_values=past_key_values,  # 复用cache
                use_cache=True  # 返回新的cache
            )
        
        # 提取answer部分的log prob
        logits = outputs.logits  # [1, output_seq_len, vocab_size]
        
        if past_key_values is None:
            # 完整计算：answer在prompt之后
            prompt_len = len(prompt_ids)
            answer_logits = logits[0, prompt_len-1:prompt_len-1+len(answer_ids), :]
        else:
            # 增量计算：输出对应新输入（prompt + answer）
            new_prompt_len = len(prompt_ids)
            answer_start = new_prompt_len
            answer_logits = logits[0, answer_start-1:answer_start-1+len(answer_ids), :]
        
        log_probs = torch.nn.functional.log_softmax(answer_logits, dim=-1)
        answer_log_probs = log_probs.gather(-1, answer_ids.unsqueeze(-1).to(device)).squeeze(-1)
        
        total_log_prob = answer_log_probs.sum().item()
        
        # 注意：返回past_key_values，但调用者需要负责清理
        # 否则会导致显存累积
        new_past_kv = outputs.past_key_values
        
        return total_log_prob, new_past_kv
    
    def compute_mi_for_one_sample(self,
                                  prompt_str: str,
                                  response_str: str,
                                  acc: int = 0,
                                  examine: bool = False) -> Dict[str, Any]:
        """
        计算单个样本的互信息增益
        
        Args:
            prompt_str: 问题提示
            response_str: 模型生成的完整回复（包含思考和答案）
            acc: 是否正确（用于决定是否移除最后一句思考）
            examine: 是否打印详细信息
            
        Returns:
            结果字典，包含每一步的 ΔI 和统计信息
        """
        # 提取思考和答案
        thinking_sentences, answer = self.extract_thinking_and_answer(response_str)
        
        # 如果正确，移除最后一句思考（通常是结论性的，对答案信息增益小）
        if acc == 1 and len(thinking_sentences) > 0:
            thinking_sentences = thinking_sentences[:-1]
        
        # 编码基础部分
        prompt_ids = self.tokenizer.encode(prompt_str, add_special_tokens=False)
        prompt_ids = torch.tensor(prompt_ids, dtype=torch.long)
        
        # 编码答案
        answer_ids = self.tokenizer.encode(answer, add_special_tokens=False)
        answer_ids = torch.tensor(answer_ids, dtype=torch.long)
        
        if len(answer_ids) == 0:
            return {
                "ok": False,
                "reason": "empty_answer",
                "num_thinking_steps": len(thinking_sentences),
                "deltas": [],
                "densities": []
            }
        
        results = []
        deltas = []
        densities = []
        
        # 使用HF KV cache增量计算（如果模型可用）
        use_kv_cache = hasattr(self, '_actor_model') and self._actor_model is not None
        
        if use_kv_cache:
            print(f"[MI-KVCache] Using HF KV cache for {len(thinking_sentences)} steps (fast!)")
            
            # Baseline: logP(Answer | Question) - 完整计算，保存cache
            ll_baseline, past_kv = self._compute_logprob_with_kvcache(prompt_ids, answer_ids, past_key_values=None)
            prev_ll = ll_baseline
            
            if examine:
                print(f"\n{'='*80}")
                print(f"Question: {prompt_str[:100]}...")
                print(f"Answer: {answer[:100]}...")
                print(f"Baseline logP(A|Q) = {ll_baseline/LN2:.4f} bits")
                print(f"Thinking steps: {len(thinking_sentences)}")
                print(f"Using incremental KV cache")
            
            # 逐步添加思考句子（增量KV cache）
            for s in range(1, len(thinking_sentences) + 1):
                # 只编码新增的thinking句子
                new_think = thinking_sentences[s-1]
                new_think_str = f"{self.think_start_token if s == 1 else ''}{new_think}{self.think_separator if s < len(thinking_sentences) else self.think_end_token}\n\n" if s == len(thinking_sentences) else new_think + self.think_separator
                
                new_think_ids = torch.tensor(self.tokenizer.encode(new_think_str, add_special_tokens=False), dtype=torch.long)
                
                # 增量计算：只forward新增部分，复用past_kv
                ll_s, past_kv = self._compute_logprob_with_kvcache(new_think_ids, answer_ids, past_key_values=past_kv)
                
                # 计算增量MI
                delta_nat = ll_s - prev_ll
                delta_bit = delta_nat / LN2
                cum_gain_bit = (ll_s - ll_baseline) / LN2
                
                # 计算该句的token数
                think_tokens = self.tokenizer.encode(thinking_sentences[s-1], add_special_tokens=False)
                delta_tokens = len(think_tokens)
                density = delta_bit / max(delta_tokens, 1)  # bits/token
                
                # 保存结果（第1步用None占位）
                if s == 1:
                    deltas.append(None)
                    densities.append(None)
                else:
                    deltas.append(float(delta_bit))
                    densities.append(float(density))
                
                if examine and s <= 5:
                    if s == 1:
                        print(f"  Step {s:2d}: [SKIPPED] (baseline transition)")
                    else:
                        print(f"  Step {s:2d}: ΔI={delta_bit:+.2f} bits, density={density:+.4f} bits/tok, cum={cum_gain_bit:+.2f}")
                
                prev_ll = ll_s
            
            # 清理KV cache释放显存（关键！）
            del past_kv
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            print(f"[MI-KVCache] Completed, cleaned {len(thinking_sentences)} steps of KV cache")
        else:
            # Fallback：不使用KV cache（原有逻辑）
            ll_baseline, answer_len = self.compute_logprob_for_answer(prompt_ids, answer_ids)
            prev_ll = ll_baseline
            
            if examine:
                print(f"\n{'='*80}")
                print(f"Question: {prompt_str[:100]}...")
                print(f"Answer: {answer[:100]}...")
                print(f"Baseline logP(A|Q) = {ll_baseline/LN2:.4f} bits (answer_len={answer_len})")
                print(f"Thinking steps: {len(thinking_sentences)}")
                print(f"[Warning] Using full recomputation (no KV cache)")
            
            # 逐步添加思考句子（完整重新计算）
            for s in range(1, len(thinking_sentences) + 1):
                # 构建包含前 s 个思考句子的 prompt
                thinking_part = self.think_separator.join(thinking_sentences[:s])
                full_prompt_str = f"{prompt_str}{self.think_start_token}{thinking_part}{self.think_end_token}\n\n"
                full_prompt_ids = self.tokenizer.encode(full_prompt_str, add_special_tokens=False)
                full_prompt_ids = torch.tensor(full_prompt_ids, dtype=torch.long)
                
                # 完整计算
                ll_s, _ = self.compute_logprob_for_answer(full_prompt_ids, answer_ids)
            
            # 计算增量
            delta_nat = ll_s - prev_ll
            delta_bit = delta_nat / LN2
            cum_gain_bit = (ll_s - ll_baseline) / LN2
            
            # 计算该句的 token 数（用于密度计算）
            think_tokens = self.tokenizer.encode(thinking_sentences[s-1], add_special_tokens=False)
            delta_tokens = len(think_tokens)
            # 使用平方惩罚：density = delta_bit / length²
            # 这样可以更强烈地鼓励简洁的思考
            density = delta_bit / max(delta_tokens ** 2, 1)
            
            # 只保存第2步及以后的MI（第1步用null占位）
            if s == 1:
                # 第1步：保存null以保持数据结构完整性
                deltas.append(None)
                densities.append(None)
            else:
                # 第2步及以后：正常保存MI密度
                deltas.append(float(delta_bit))
                densities.append(float(density))
            
            step_info = {
                "step": s,
                "delta_bit": round(delta_bit, 4) if s > 1 else None,
                "cum_gain_bit": round(cum_gain_bit, 4),
                "delta_tokens": delta_tokens,
                "density_bit_per_tok": round(density, 4) if s > 1 else None,
                "thinking_text": thinking_sentences[s-1][:100],
                "skipped": s == 1  # 标记第1步被跳过
            }
            results.append(step_info)
            
            if examine:
                if s == 1:
                    print(f"  Step {s:2d}: [SKIPPED] First step MI not computed (baseline transition)")
                else:
                    print(f"  Step {s:2d}: ΔI={delta_bit:+.4f} bits | "
                          f"Cumulative={cum_gain_bit:+.4f} bits | "
                          f"Tokens={delta_tokens:3d} | "
                          f"Density={density:+.4f} bit/tok")
                print(f"           \"{thinking_sentences[s-1][:60]}...\"")
            
            prev_ll = ll_s
        
        if examine:
            print(f"{'='*80}\n")
        
        return {
            "ok": True,
            "baseline_ll_bit": ll_baseline / LN2,
            "answer_len": answer_len,
            "num_thinking_steps": len(thinking_sentences),
            "steps": results,
            "deltas": deltas,
            "densities": densities,
            "total_gain_bit": (prev_ll - ll_baseline) / LN2 if len(thinking_sentences) > 0 else 0.0
        }
    
    def __call__(self, data: DataProto) -> DataProto:
        """
        在 rollout 之后处理数据，添加互信息统计
        
        Args:
            data: DataProto 对象，包含 rollout 生成的数据
            
        Returns:
            添加了 MI 统计信息的 DataProto
        """
        if not self.enable_computation:
            # 不启用计算时，只添加空字段
            data.non_tensor_batch['mi_computed'] = [False] * len(data)
            return data
        
        # 准备存储 MI 信息的字段
        mi_deltas = []
        mi_densities = []
        mi_total_gains = []
        mi_num_steps = []
        mi_computed_flags = []
        
        examine_count = 0
        
        for i in range(len(data)):
            data_item = data[i]
            
            # 获取 prompt 和 response
            prompt_ids = data_item.batch['prompts']
            response_ids = data_item.batch['responses']
            attention_mask = data_item.batch['attention_mask']
            
            # 计算有效长度
            prompt_length = prompt_ids.shape[-1]
            valid_prompt_length = attention_mask[:prompt_length].sum().item()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]
            
            response_length = response_ids.shape[-1]
            valid_response_length = attention_mask[prompt_length:].sum().item()
            valid_response_ids = response_ids[:valid_response_length]
            
            # 解码
            prompt_str = self.tokenizer.decode(valid_prompt_ids, skip_special_tokens=True)
            response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
            
            # 获取 acc（如果有的话）
            acc = 0
            if 'reward_model' in data_item.non_tensor_batch:
                acc = data_item.non_tensor_batch.get('acc', 0)
            
            # 计算互信息
            examine = examine_count < self.num_examine
            if examine:
                examine_count += 1
                
            mi_result = self.compute_mi_for_one_sample(
                prompt_str=prompt_str,
                response_str=response_str,
                acc=acc,
                examine=examine
            )
            
            # 存储结果
            if mi_result['ok']:
                mi_deltas.append(mi_result['deltas'])
                mi_densities.append(mi_result['densities'])
                mi_total_gains.append(mi_result['total_gain_bit'])
                mi_num_steps.append(mi_result['num_thinking_steps'])
                mi_computed_flags.append(True)
            else:
                mi_deltas.append([])
                mi_densities.append([])
                mi_total_gains.append(0.0)
                mi_num_steps.append(0)
                mi_computed_flags.append(False)
        
        # 添加到 non_tensor_batch
        data.non_tensor_batch['mi_deltas'] = mi_deltas
        data.non_tensor_batch['mi_densities'] = mi_densities
        data.non_tensor_batch['mi_total_gain'] = mi_total_gains
        data.non_tensor_batch['mi_num_steps'] = mi_num_steps
        data.non_tensor_batch['mi_computed'] = mi_computed_flags
        
        # 计算并打印统计信息
        self._print_mi_statistics(mi_deltas, mi_densities, mi_total_gains, mi_num_steps, mi_computed_flags)
        
        return data
    
    def _print_mi_statistics(self, 
                            deltas_list: List[List[float]], 
                            densities_list: List[List[float]],
                            total_gains: List[float],
                            num_steps: List[int],
                            computed_flags: List[bool]):
        """打印互信息统计摘要"""
        valid_count = sum(computed_flags)
        if valid_count == 0:
            print("\n[MI] No valid MI computations")
            return
        
        # 收集所有的 deltas 和 densities
        all_deltas = []
        all_densities = []
        for deltas, densities, flag in zip(deltas_list, densities_list, computed_flags):
            if flag:
                all_deltas.extend(deltas)
                all_densities.extend(densities)
        
        if len(all_deltas) == 0:
            print(f"\n[MI] {valid_count} samples computed, but no thinking steps found")
            return
        
        all_deltas = np.array(all_deltas)
        all_densities = np.array(all_densities)
        valid_total_gains = [g for g, f in zip(total_gains, computed_flags) if f]
        valid_num_steps = [n for n, f in zip(num_steps, computed_flags) if f]
        
        print(f"\n{'='*80}")
        print(f"[Mutual Information Statistics]")
        print(f"  Computed samples: {valid_count}")
        print(f"  Total thinking steps: {len(all_deltas)}")
        print(f"  Avg steps per sample: {np.mean(valid_num_steps):.2f}")
        print(f"\n  ΔI per step:")
        print(f"    Mean: {np.mean(all_deltas):+.4f} bits")
        print(f"    Std:  {np.std(all_deltas):.4f} bits")
        print(f"    Median: {np.median(all_deltas):+.4f} bits")
        print(f"    Positive ratio: {(all_deltas > 0).mean():.2%}")
        print(f"    Negative ratio: {(all_deltas < 0).mean():.2%}")
        print(f"\n  Density (bit/token):")
        print(f"    Mean: {np.mean(all_densities):+.4f}")
        print(f"    Std:  {np.std(all_densities):.4f}")
        print(f"    Median: {np.median(all_densities):+.4f}")
        print(f"\n  Total gain per sample:")
        print(f"    Mean: {np.mean(valid_total_gains):+.4f} bits")
        print(f"    Std:  {np.std(valid_total_gains):.4f} bits")
        print(f"{'='*80}\n")


def compute_mi_metrics(batch: DataProto) -> Dict[str, float]:
    """
    从 batch 中提取互信息相关指标
    用于训练过程中的监控
    
    Args:
        batch: DataProto 对象
        
    Returns:
        指标字典
    """
    metrics = {}
    
    if 'mi_computed' not in batch.non_tensor_batch:
        return metrics
    
    # 收集所有有效的 MI 数据
    all_deltas = []
    all_densities = []
    total_gains = []
    num_steps = []
    
    for i in range(len(batch)):
        if batch.non_tensor_batch['mi_computed'][i]:
            deltas = batch.non_tensor_batch['mi_deltas'][i]
            densities = batch.non_tensor_batch['mi_densities'][i]
            all_deltas.extend(deltas)
            all_densities.extend(densities)
            total_gains.append(batch.non_tensor_batch['mi_total_gain'][i])
            num_steps.append(batch.non_tensor_batch['mi_num_steps'][i])
    
    if len(all_deltas) > 0:
        all_deltas = np.array(all_deltas)
        all_densities = np.array(all_densities)
        
        metrics['mi/delta_mean'] = float(np.mean(all_deltas))
        metrics['mi/delta_std'] = float(np.std(all_deltas))
        metrics['mi/delta_median'] = float(np.median(all_deltas))
        metrics['mi/delta_positive_ratio'] = float((all_deltas > 0).mean())
        
        metrics['mi/density_mean'] = float(np.mean(all_densities))
        metrics['mi/density_std'] = float(np.std(all_densities))
        
        metrics['mi/total_gain_mean'] = float(np.mean(total_gains))
        metrics['mi/num_steps_mean'] = float(np.mean(num_steps))
    
    return metrics




