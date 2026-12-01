import torch
from trl import GRPOTrainer
from trl.data_utils import apply_chat_template
from trl.trainer.utils import nanmin, nanmax
import time
import pandas as pd
import wandb

class AuxiliaryTrainer(GRPOTrainer):
    """
    AuxiliaryauxcaTrainer implements a variant of auxca for geometry problems with auxiliary lines.
    
    It computes the visual grounding score by comparing the probability of tokens 
    generated with the auxiliary-line image vs. the raw image.
    
    Formula: w = P(token | Image_Aux, Text) - P(token | Image_Raw, Text)
    """

    def _set_signature_columns_if_needed(self):
        """
        Override to ensure 'image_raw' is passed through the data loader.
        We assume 'image' is the auxiliary image (used for generation).
        """
        if self._signature_columns is None:
            # Add image_raw to the allowed columns
            self._signature_columns = ["prompt", "image", "images", "image_raw"]

    def _generate_and_score_completions(self, inputs):
        # 1. 执行标准的 GRPO 流程 (Rollout & Reward)
        output = super()._generate_and_score_completions(inputs)

    
        if not self.model.training:
            return output

        # 2. 准备数据
        prompt_ids = output["prompt_ids"]
        completion_ids = output["completion_ids"]
        completion_mask = output["completion_mask"]
        
        # 拼接完整的序列 ID
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        prompt_mask = output["prompt_mask"]
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)

        # 3. 获取 P(token | Image_Aux, Text)
        # 如果 super() 方法中已经计算了 old_per_token_logps (vLLM 模式)，直接复用
        if "old_per_token_logps" in output:
            logprobs_aux = output["old_per_token_logps"]
        else:
            # 否则手动计算 Image_Aux 的 LogProbs
            forward_kwargs_aux = {
                "pixel_values": output.get("pixel_values"),
                "image_grid_thw": output.get("image_grid_thw"),
                "pixel_attention_mask": output.get("pixel_attention_mask"),
                "image_sizes": output.get("image_sizes"),
                "token_type_ids": output.get("token_type_ids"),
                "num_images": output.get("num_images"),
            }
            forward_kwargs_aux = {k: v for k, v in forward_kwargs_aux.items() if v is not None}

            with torch.no_grad():
                logprobs_aux, _ = self._get_per_token_logps_and_entropies(
                    self.model,
                    input_ids,
                    attention_mask,
                    logits_to_keep,
                    batch_size=self.args.per_device_train_batch_size,
                    **forward_kwargs_aux
                )

        # 4. 获取 P(token | Image_Raw, Text)
        # 提取 raw images 并进行处理
        images_raw = [x.get("image_raw") for x in inputs]

        # -------------------------------------------------------
        # 【关键修复】：必须计算每条样本的图片数量
        num_images_raw = [1 if img is not None else 0 for img in images_raw]
        # -------------------------------------------------------

        prompts_text = [x["prompt"] for x in inputs]
        
        if isinstance(prompts_text[0], list): 
            prompts_text_processed = [
                apply_chat_template({"prompt": p}, self.processing_class, **self.chat_template_kwargs)["prompt"]
                for p in prompts_text
            ]
        else:
            prompts_text_processed = prompts_text

        # 调用 processor 处理 Image_Raw
        inputs_raw_processed = self.processing_class(
            images=images_raw, 
            text=prompts_text_processed, 
            padding=True, 
            return_tensors="pt"
        )
        # inputs_raw_processed = self.accelerator.prepare(inputs_raw_processed)

        # ================== 【核心修复】 ==================
        # 显式将 Tensor 移动到正确的设备 (GPU)
        # accelerator.prepare 对单纯的字典可能不生效，手动 to(device) 最稳妥
        device = self.accelerator.device
        inputs_raw_processed = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v 
            for k, v in inputs_raw_processed.items()
        }
        # ==================================================

        forward_kwargs_raw = {
            "pixel_values": inputs_raw_processed.get("pixel_values"),
            "image_grid_thw": inputs_raw_processed.get("image_grid_thw"),
            "pixel_attention_mask": inputs_raw_processed.get("pixel_attention_mask"),
            "image_sizes": inputs_raw_processed.get("image_sizes"),
            "num_images": num_images_raw,
        }
        forward_kwargs_raw = {k: v for k, v in forward_kwargs_raw.items() if v is not None}

        # 计算 Logprobs (Raw Image)
        with torch.no_grad():
            logprobs_raw, _ = self._get_per_token_logps_and_entropies(
                self.model,
                input_ids,
                attention_mask,
                logits_to_keep,
                batch_size=self.args.per_device_train_batch_size,
                **forward_kwargs_raw
            )

        # 5. 计算 auxca Score (w) 和 加权系数 (psi)
        # w = P_aux - P_raw
        probs_aux = torch.exp(logprobs_aux)
        probs_raw = torch.exp(logprobs_raw)
        w = (probs_aux - probs_raw).detach()

        # Mask padding tokens
        w = w * completion_mask

        # 计算序列内的归一化系数
        completion_lengths = completion_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        w_mean = w.sum(dim=1, keepdim=True) / completion_lengths
        
        # # auxca 加权系数 psi
        psi = 1.0 + (w - w_mean)
        # psi = 1.0 + (w - w_mean) ** 2
        # # auxca 加权系数 psi (指数增强版)
        # 使用 exp(x) - 1 来非线性放大正向偏差，同时保持以 1.0 为中心
        # psi = 1.0 + (torch.exp(w - w_mean) - 1.0)
        # 简化后等价于: psi = torch.exp(w - w_mean)

        # ============================================================
        # 提取有效 token 的 psi 值 (flatten)
        valid_psi = psi[completion_mask.bool()]
        
        if valid_psi.numel() > 0:
            # 获取当前模式 (train/eval)
            mode = "train" if self.model.training else "eval"
            
            # 记录统计量 (会自动被 log 函数聚合取平均)
            self._metrics[mode]["auxca/psi_mean"].append(valid_psi.mean().item())
            self._metrics[mode]["auxca/psi_std"].append(valid_psi.std().item())
            self._metrics[mode]["auxca/psi_min"].append(valid_psi.min().item())
            self._metrics[mode]["auxca/psi_max"].append(valid_psi.max().item())
            
            # 可选：记录 w 的统计量，观察原始概率差
            valid_w = w[completion_mask.bool()]
            self._metrics[mode]["auxca/w_mean"].append(valid_w.mean().item())
            self._metrics[mode]["auxca/w_std"].append(valid_w.std().item())
            self._metrics[mode]["auxca/w_min"].append(valid_w.min().item())
            self._metrics[mode]["auxca/w_max"].append(valid_w.max().item())
        # ============================================================

        # 将 psi 存入 output
        output["auxca_psi"] = psi

        # # --------------------------------------------------
        # # 4. 记录结束时间
        # end_time = time.perf_counter()

        # # 5. 计算差值并打印
        # elapsed_time = end_time - start_time
        # print(f"auxca_psi 函数执行耗时: {elapsed_time:.4f} 秒")
        # # --------------------------------------------------
        
        return output

    def _compute_loss(self, model, inputs):
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)

        # 计算当前的 log_probs 和 entropy，重新计算是为了构建计算图
        per_token_logps, entropies = self._get_per_token_logps_and_entropies(
            model,
            input_ids,
            attention_mask,
            logits_to_keep,
            compute_entropy=True,
            pixel_values=inputs.get("pixel_values"),
            image_grid_thw=inputs.get("image_grid_thw"),
            num_images=inputs.get("num_images"),
            pixel_attention_mask=inputs.get("pixel_attention_mask"),
            image_sizes=inputs.get("image_sizes"),
            token_type_ids=inputs.get("token_type_ids"),
        )

        if self.top_entropy_quantile < 1.0:
            entropy_mask = self.get_high_entropy_mask(entropies, completion_mask, 1 - self.top_entropy_quantile)
        else:
            entropy_mask = None

        # =============== 补充的 KL 散度计算代码 (开始) ===============
        # Compute the KL divergence between the model and the reference model
        if self.beta != 0.0:
            ref_per_token_logps = inputs["ref_per_token_logps"]
            # Standard KL calculation approximation: exp(log_p - log_q) - (log_p - log_q) - 1
            per_token_kl = (
                torch.exp(ref_per_token_logps - per_token_logps) - (ref_per_token_logps - per_token_logps) - 1
            )
        # =============== 补充的 KL 散度计算代码 (结束) ===============

        # === auxca 核心修改部分 ===
        # 获取原始优势 (Shape: [Batch])
        advantages = inputs["advantages"] 
        # 获取 auxca 权重 psi (Shape: [Batch, Seq])
        auxca_psi = inputs.get("auxca_psi", torch.ones_like(completion_mask, dtype=torch.float32)) 
        
        # 应用 auxca 加权到优势上
        # token_level_advantages Shape: [Batch, Seq]
        token_level_advantages = advantages.unsqueeze(1) * auxca_psi
        # ========================

        # Importance Sampling logic
        old_per_token_logps = inputs.get("old_per_token_logps")
        old_per_token_logps = per_token_logps.detach() if old_per_token_logps is None else old_per_token_logps
        log_ratio = per_token_logps - old_per_token_logps
        
        if self.importance_sampling_level == "token":
            log_importance_weights = log_ratio
        elif self.importance_sampling_level == "sequence":
            log_importance_weights = (log_ratio * completion_mask).sum(-1) / completion_mask.sum(-1).clamp(min=1.0)
            log_importance_weights = log_importance_weights.unsqueeze(-1)
        else:
            raise ValueError(f"Unknown importance sampling level: {self.importance_sampling_level}")
        
        coef_1 = torch.exp(log_importance_weights)
        coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)

        if self.args.delta is not None:
            coef_1 = torch.clamp(coef_1, max=self.args.delta)

        # 使用 auxca 加权后的 token_level_advantages 计算 Loss
        per_token_loss1 = coef_1 * token_level_advantages
        per_token_loss2 = coef_2 * token_level_advantages
        per_token_loss = -torch.min(per_token_loss1, per_token_loss2)

        if entropy_mask is not None:
            per_token_loss = per_token_loss * entropy_mask

        if self.use_vllm and self.vllm_importance_sampling_correction:
            per_token_loss = per_token_loss * inputs["importance_sampling_ratio"]

        # 将 KL 散度作为惩罚项加入 Loss
        if self.beta != 0.0:
            per_token_loss = per_token_loss + self.beta * per_token_kl

        # Loss aggregation based on loss_type
        if self.loss_type == "grpo":
            loss = ((per_token_loss * completion_mask).sum(-1) / completion_mask.sum(-1).clamp(min=1.0)).mean()
            loss = loss / self.current_gradient_accumulation_steps
        elif self.loss_type == "bnpo":
            loss = (per_token_loss * completion_mask).sum() / completion_mask.sum().clamp(min=1.0)
            loss = loss / self.current_gradient_accumulation_steps
        elif self.loss_type == "dr_grpo":
            loss = (per_token_loss * completion_mask).sum() / (per_token_loss.size(0) * self.max_completion_length)
            loss = loss / self.current_gradient_accumulation_steps
        elif self.loss_type == "dapo":
            normalizer = inputs["num_items_in_batch"] / self.accelerator.num_processes
            loss = (per_token_loss * completion_mask).sum() / normalizer
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        # === Metrics Logging (基于 GRPOTrainer 源码还原) ===
        mode = "train" if self.model.training else "eval"
        completion_token_count = completion_mask.sum().clamp(min=1.0)
        
        def masked_batch_mean(x):
            if x.shape[1] == 1: return x.mean()
            else: return (x * completion_mask).sum() / completion_token_count

        if self.beta != 0.0:
            mean_kl = masked_batch_mean(per_token_kl)
            self._metrics[mode]["kl"].append(self.accelerator.gather(mean_kl).nanmean().item())

        mean_entropy = masked_batch_mean(entropies)
        self._metrics[mode]["entropy"].append(self.accelerator.gather(mean_entropy).nanmean().item())
        
        # Log clip ratio statistics (using token_level_advantages for consistency)
        is_low_clipped = (coef_1 < 1 - self.epsilon_low) & (token_level_advantages < 0)
        is_high_clipped = (coef_1 > 1 + self.epsilon_high) & (token_level_advantages > 0)
        is_region_clipped = is_low_clipped | is_high_clipped

        low_clip = masked_batch_mean(is_low_clipped.float())
        high_clip = masked_batch_mean(is_high_clipped.float())
        clip_ratio = masked_batch_mean(is_region_clipped.float())

        gathered_low_clip = self.accelerator.gather(low_clip)
        self._metrics[mode]["clip_ratio/low_mean"].append(gathered_low_clip.nanmean().item())
        self._metrics[mode]["clip_ratio/low_min"].append(nanmin(gathered_low_clip).item())
        gathered_high_clip = self.accelerator.gather(high_clip)
        self._metrics[mode]["clip_ratio/high_mean"].append(gathered_high_clip.nanmean().item())
        self._metrics[mode]["clip_ratio/high_max"].append(nanmax(gathered_high_clip).item())
        gathered_clip_ratio = self.accelerator.gather(clip_ratio)
        self._metrics[mode]["clip_ratio/region_mean"].append(gathered_clip_ratio.nanmean().item())
        
        return loss
    
    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        """
        重写 log 方法，强制将 eval 指标更新到 logs 字典中，
        以修复 load_best_model_at_end 找不到指标的 KeyError。
        """
        # 判断当前模式
        mode = "train" if self.model.training else "eval"
        
        # 如果是评估模式，手动计算并注入指标
        if mode == "eval":
            # 计算 metrics 平均值 (逻辑复制自 GRPOTrainer)
            metrics = {}
            for key, val in self._metrics[mode].items():
                if len(val) > 0: # 防止除以零
                    metrics[f"eval_{key}"] = sum(val) / len(val)
            
            # 【关键修复】：原地更新 logs 字典
            # 这样 Trainer.evaluate() 就能拿到这些指标了
            logs.update(metrics)
        
        # 判断是否达到最大步数 (训练结束或最后一次评估)
        is_end_of_training = self.state.global_step >= self.state.max_steps
        # print(f"📝 [AuxiliaryauxcaTrainer] Logging at step {self.state.global_step}, end_of_training={is_end_of_training}, mode:{mode}, state.max_steps={self.state.max_steps}")
        # input("Press Enter to continue...")
        
        # 临时保存原始设置
        original_log_completions_flag = self.log_completions
        
        if is_end_of_training and mode == "train":
            # 强制开启记录
            self.log_completions = True
        
        # --- 3. 调用父类执行日志记录 ---
        super().log(logs, start_time)
        
        # --- 4. 恢复原始设置 (还原为 False) ---
        self.log_completions = original_log_completions_flag

    def log2wandb_table(self, dataset_length=4096) -> None:
        # 1. 构建基础 DataFrame (保持您原有的逻辑)
        table = {
            "step": [str(self.state.global_step)] * len(self._logs["prompt"]),
            "prompt": self._logs["prompt"],
            "completion": self._logs["completion"],
            **self._logs["rewards"], # 这里会自动解包出 "accuracy_reward" 等列
            "advantage": self._logs["advantages"],
        }
        df_base = pd.DataFrame(table)
        images_raw = self._logs["images"] or []
        # print(f"len(df_base):{len(df_base)}")

        # # =======================================================
        # # 【关键修改】：在这里直接对 DataFrame 进行切片
        # # =======================================================
        # # 取前 N 行。如果 dataset_length 大于实际行数，DataFrame 会保持原样，不会报错。
        # df_base = df_base.iloc[:dataset_length] 

        # # 2. 处理图片
        # # 【关键修改】：图片列表必须和 df_base 同步切片，否则 concat 时长度对不上会报错
        # images_raw = self._logs["images"] or []

        # # 这里先切片，再进行 wandb.Image 转换，还能节省转换多余图片的时间
        # images_raw = images_raw[:dataset_length]

        # 2. 【关键步骤】：先把图片合并进去
        if images_raw:
            images = []
            for image_list in self._logs["images"]:
                images.append([wandb.Image(image) for image in image_list])
            df_base = pd.concat([df_base, pd.Series(images, name="image")], axis=1, copy=False)

        # 3. 【核心需求】：过滤 accuracy_reward == 1 的行
        # 假设您的奖励函数名在日志中是 "accuracy_reward" (取决于您定义 reward_funcs 时的函数名)
        reward_key = "glm_accuracy_reward"
        df_base = df_base.iloc[:dataset_length]  

        if reward_key in df_base.columns:
            # 执行筛选
            df_success = df_base[df_base[reward_key] == 1.0]
            df_fail = df_base[df_base[reward_key] == 0]
            # df_success = df_base
            print(f"✨ Found successful {len(df_success)} samples with {reward_key} == 1.")
            print(f"✨ Found failed {len(df_fail)} samples with {reward_key} == 0.")
            print(f"📊 Total samples considered for accuracy calculation: {len(df_base)}")
            accuracy = len(df_success) / dataset_length if dataset_length > 0 else 0.0
            print(f"📊 Calculated accuracy: {accuracy:.4f}")
            
            # 4. 上传到 WandB
            if not df_success.empty:
                if wandb.run is not None:
                    # 创建 WandB 表格
                    wandb_table = wandb.Table(dataframe=df_success)
                    # 记录，表名可以叫 "success_case_log" 以示区分
                    wandb.log({"success_case_log": wandb_table})
                    print(f"✨ Logged {len(df_success)} correct samples to WandB.")
                    # input("Press Enter to log eval results to WandB...")
            else:
                # 可选：如果没有正确的，打印一条日志
                pass 
                # print("本轮没有 accuracy_reward == 1 的样本。")
        else:
            print(f"⚠️ Warning: Column '{reward_key}' not found in DataFrame keys: {df_base.columns}")
        
        return accuracy

    

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval", is_train=True):
        """
        重写 evaluate 方法：
        在评估期间强制将 num_generations 设为 1，以测试 Pass@1 准确率并加速评估。
        评估结束后恢复原始设置。
        """

        # print(f"self.eval_dataset:{self.eval_dataset}")
        # print(f"len(self.eval_dataset):{len(self.eval_dataset)}")
        # print(f"eval_dataset:{eval_dataset}")
        # input()

        # 1. 备份原始参数
        original_num_generations = self.num_generations
        original_scale_rewards = self.scale_rewards
        
        # 2. 临时修改参数
        # 强制生成 1 个回答
        self.num_generations = 1
        
        # 【关键】关闭奖励缩放
        # 当 N=1 时，组内标准差计算会因为只有一个样本而得到 NaN (除以0)，导致后续计算出错。
        # 所以必须临时改为 "none"
        self.scale_rewards = "none"
        
        print(f"⚡ [AuxiliaryauxcaTrainer] Switching to num_generations=1 for evaluation (Pass@1 mode)...")
        
        try:
            # 3. 调用父类的标准评估流程
            output = super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)
        finally:
            # 4. 恢复原始参数 (无论评估是否成功，都要保证训练配置被还原)
            self.num_generations = original_num_generations
            self.scale_rewards = original_scale_rewards
            print(f"🔄 [AuxiliaryauxcaTrainer] Restored num_generations={self.num_generations} for training.")
            if not is_train and ("wandb" in self.args.report_to):
                accuracy = self.log2wandb_table(dataset_length=len(self.eval_dataset))
                output[f"{metric_key_prefix}_accuracy"] = accuracy
            
        return output

    # def _get_per_token_logps_and_entropies(
    #     self,
    #     model,
    #     input_ids,
    #     attention_mask,
    #     logits_to_keep,
    #     batch_size=None,
    #     compute_entropy=False,
    #     pixel_values=None,
    #     image_grid_thw=None,
    #     num_images=None,
    #     pixel_attention_mask=None,
    #     image_sizes=None,
    #     token_type_ids=None,
    # ) -> dict[str, torch.Tensor | None]:
    #     """
    #     修复了 IndexError 的稳健版本。
    #     """
    #     # 1. 确定分块大小（如果没传或者是0，就全量处理）
    #     batch_size = batch_size or input_ids.size(0)
        
    #     all_logps = []
    #     all_entropies = []
        
    #     # 2. 循环处理
    #     for start in range(0, input_ids.size(0), batch_size):
    #         # 【核心修复】：动态计算这一块的结束位置
    #         # 无论是不是最后一个尾部 Batch，end 永远不会超过总长度
    #         end = min(start + batch_size, input_ids.size(0))
            
    #         input_ids_batch = input_ids[start : end]
    #         attention_mask_batch = attention_mask[start : end]

    #         model_inputs = {"input_ids": input_ids_batch, "attention_mask": attention_mask_batch}
            
    #         if image_grid_thw is not None and pixel_values is not None:
    #             rows_per_image = image_grid_thw.prod(dim=-1)
    #             rows_per_sample = torch.split(rows_per_image, num_images)
    #             rows_per_sample = torch.stack([s.sum() for s in rows_per_sample])
                
    #             # 计算累积行数
    #             cum_rows = torch.cat([torch.tensor([0], device=rows_per_sample.device), rows_per_sample.cumsum(0)])
                
    #             # 【核心修复】：使用安全的 end 索引
    #             row_start, row_end = cum_rows[start].item(), cum_rows[end].item()
    #             model_inputs["pixel_values"] = pixel_values[row_start:row_end]
                
    #             cum_imgs = torch.tensor([0] + num_images).cumsum(0)
    #             # 【核心修复】：使用安全的 end 索引
    #             img_start, img_end = cum_imgs[start], cum_imgs[end]
    #             model_inputs["image_grid_thw"] = image_grid_thw[img_start:img_end]
                
    #         elif pixel_values is not None:
    #             model_inputs["pixel_values"] = pixel_values[start : end]
            
    #         if pixel_attention_mask is not None:
    #             model_inputs["pixel_attention_mask"] = pixel_attention_mask[start : end]
    #         if image_sizes is not None:
    #             model_inputs["image_sizes"] = image_sizes[start : end]
    #         if token_type_ids is not None:
    #             model_inputs["token_type_ids"] = token_type_ids[start : end]

    #         if "logits_to_keep" in self.model_kwarg_keys:
    #             model_inputs["logits_to_keep"] = logits_to_keep + 1

    #         model_inputs["use_cache"] = False

    #         logits = model(**model_inputs).logits
    #         logits = logits[:, :-1, :]
    #         logits = logits[:, -logits_to_keep:, :]
    #         logits = logits / self.temperature
            
    #         completion_ids = input_ids_batch[:, -logits_to_keep:]
    #         logps = selective_log_softmax(logits, completion_ids)
    #         all_logps.append(logps)

    #         if compute_entropy:
    #             with torch.no_grad():
    #                 entropies = entropy_from_logits(logits)
    #             all_entropies.append(entropies)

    #     logps = torch.cat(all_logps, dim=0)
    #     entropies = torch.cat(all_entropies, dim=0) if compute_entropy else None
    #     return logps, entropies