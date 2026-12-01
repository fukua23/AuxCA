import torch
from trl import GRPOTrainer
from trl.data_utils import apply_chat_template
from trl.trainer.utils import nanmin, nanmax

class GRPOTrainer2(GRPOTrainer):
    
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
        
        # 临时保存原始设置
        original_log_completions_flag = self.log_completions
        
        if is_end_of_training:
            # 强制开启记录
            self.log_completions = True
            # (可选) 打印提示
            # print(f"📝 Detected end of training (Step {self.state.global_step}), forcing completion logging to WandB...")
        
        # --- 3. 调用父类执行日志记录 ---
        super().log(logs, start_time)
        
        # --- 4. 恢复原始设置 (还原为 False) ---
        self.log_completions = original_log_completions_flag

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        """
        重写 evaluate 方法：
        在评估期间强制将 num_generations 设为 1，以测试 Pass@1 准确率并加速评估。
        评估结束后恢复原始设置。
        """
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
            
        return output

    