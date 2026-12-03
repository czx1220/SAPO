#!/usr/bin/env python3
"""
SSL 版 RayPPOTrainer: 在 reward 计算时调用合并版 compute_log_prob_with_tad。

设计思路:
  1. _get_gen_batch override: 在 pop 前保存 multi_modal_inputs 和原始 prompt tensors
     (input_ids 含展开的 video tokens, position_ids 含 mrope)
  2. reward_fn wrapper: 恢复 multi_modal_inputs + orig_prompt_* → 调 compute_log_prob_with_tad
     → 一次 forward 同时产出 old_log_probs + TAD + rm_scores
  3. NaiveRewardManager 见 rm_scores 直通
  4. _compute_old_log_prob 检测 old_log_probs 已在 batch → 直接返回, 不做二次 forward

关键修复: verl 的 _get_gen_batch() 会 pop input_ids + multi_modal_inputs 给 rollout。
  rollout 后 input_ids 的 video tokens 被压缩(sglang), multi_modal_inputs 被清空。
  我们在 pop 前保存完整数据, reward 阶段恢复, 用原始 prompt + response 做 forward。
"""
import os
import traceback

import numpy as np
import torch
from verl import DataProto
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from verl.trainer.main_ppo import TaskRunner

print("[SSL-TRAINER] ssl_ray_trainer module loaded", flush=True)


def _wrap_reward_fn(orig_fn, get_wg, get_trainer, extra_keys, name="reward_fn"):
    """返回包装后的 reward_fn: 恢复 prompt 数据 + multi_modal_inputs + 调 compute_log_prob_with_tad。"""
    def ssl_reward_fn(data, return_dict=False):
        try:
            if "rm_scores" not in data.batch.keys():
                n = len(data)
                print(f"[SSL-REWARD-WRAP:{name}] calling compute_log_prob_with_tad, batch_size={n}", flush=True)

                trainer = get_trainer()

                # ---- 恢复 multi_modal_inputs ----
                saved_mm = getattr(trainer, "_saved_mm", None)
                if saved_mm is not None:
                    n_orig = len(saved_mm)
                    repeat_n = n // n_orig if n > n_orig else 1
                    mm = np.repeat(saved_mm, repeat_n) if repeat_n > 1 else saved_mm
                    data.non_tensor_batch["multi_modal_inputs"] = mm
                    sample_keys = list(mm[0].keys()) if isinstance(mm[0], dict) else "?"
                    print(f"[SSL-REWARD-WRAP:{name}] restored mm: {n_orig}→{len(mm)}, keys={sample_keys}", flush=True)

                # ---- 恢复原始 prompt tensors (含展开的 video tokens) ----
                saved_ids = getattr(trainer, "_saved_prompt_ids", None)
                if saved_ids is not None:
                    ids = saved_ids
                    mask = trainer._saved_prompt_mask
                    pos = trainer._saved_prompt_pos
                    n_orig = len(ids)
                    repeat_n = n // n_orig if n > n_orig else 1
                    if repeat_n > 1:
                        ids = ids.repeat_interleave(repeat_n, dim=0)
                        mask = mask.repeat_interleave(repeat_n, dim=0)
                        pos = pos.repeat_interleave(repeat_n, dim=0)
                    data.batch["orig_prompt_ids"] = ids
                    data.batch["orig_prompt_mask"] = mask
                    data.batch["orig_prompt_pos"] = pos
                    vtok_ex = (ids[0][mask[0].bool()] == 151656).sum().item()
                    print(f"[SSL-REWARD-WRAP:{name}] restored prompt: shape={ids.shape}, "
                          f"vtok_sample0={vtok_ex}", flush=True)

                wg = get_wg()
                if "temperature" not in data.meta_info:
                    data.meta_info["temperature"] = 1.0

                # ---- 实时先验: 注入当前 EMA 先验(跟着 policy 走, 去"当前"前重偏置) ----
                realtime_prior = os.environ.get("SSL_REALTIME_PRIOR", "0") == "1"
                RAW_G = 40
                if realtime_prior:
                    if getattr(trainer, "_rt_prior", None) is None:
                        base = os.environ.get("SSL_ATTN_PRIOR", "")
                        if base and os.path.exists(base):
                            p0 = np.asarray(np.load(base), dtype=np.float64)
                            # 若长度不等 RAW_G 则重采样
                            if len(p0) != RAW_G:
                                p0 = np.interp((np.arange(RAW_G)+0.5)/RAW_G,
                                               (np.arange(len(p0))+0.5)/len(p0), p0)
                        else:
                            p0 = np.ones(RAW_G)
                        trainer._rt_prior = p0 / (p0.sum() + 1e-12)
                        print(f"[SSL-REWARD-WRAP:{name}] init realtime prior (len={RAW_G}, "
                              f"{'from '+base if base else 'uniform'})", flush=True)
                    data.meta_info["attn_prior"] = trainer._rt_prior.tolist()

                # ---- Pad to chunk-divisible (100 val samples / 8 GPUs → need pad 4) ----
                n_workers = trainer.config.trainer.n_gpus_per_node * getattr(
                    trainer.config.trainer, "nnodes", 1)
                remainder = n % n_workers
                pad_n = 0
                if remainder != 0:
                    pad_n = n_workers - remainder
                    pad_data = data.select_idxs(list(range(pad_n)))
                    data = DataProto.concat([data, pad_data])
                    print(f"[SSL-REWARD-WRAP:{name}] padded {n}→{len(data)} "
                          f"(+{pad_n}) for {n_workers}-way dispatch", flush=True)

                ssl_out = wg.compute_log_prob_with_tad(data)

                # Trim padding from both data and ssl_out
                if pad_n > 0:
                    orig_indices = list(range(n))
                    data = data.select_idxs(orig_indices)
                    ssl_out = ssl_out.select_idxs(orig_indices)

                data = data.union(ssl_out)
                data.meta_info["reward_extra_keys"] = extra_keys

                # ---- 实时先验 EMA 更新: 用当批原始 TAD 剖面均值更新先验(仅 train, 不用 val) ----
                if realtime_prior and name == "train" and "raw_tad40" in data.batch:
                    raw = data.batch["raw_tad40"].float().cpu().numpy()   # [n, RAW_G]
                    valid = raw.sum(1) > 1e-6
                    if valid.sum() >= 4:
                        batch_prof = raw[valid].mean(0)
                        batch_prof = batch_prof / (batch_prof.sum() + 1e-12)
                        ema = float(os.environ.get("SSL_PRIOR_EMA", "0.7"))
                        trainer._rt_prior = ema * trainer._rt_prior + (1 - ema) * batch_prof
                        trainer._rt_prior /= (trainer._rt_prior.sum() + 1e-12)
                        print(f"[SSL-REWARD-WRAP:{name}] updated realtime prior "
                              f"(EMA={ema}, batch front[0:3]={batch_prof[:3].round(3)})", flush=True)
                if "raw_tad40" in data.batch:
                    data.batch.pop("raw_tad40", None)

                # ---- 组内多样性惩罚(反常数/反 start-pinning 塌缩) ----
                # 同 prompt 的 n 个 rollout, 若预测过于趋同(往同一常数/同一 start 收敛),
                # 对该组每条 rm_score 减 λ·(thresh-std)。放这里(union 后)是因为此处才是完整全 batch,
                # worker 经 FSDP dispatch 分片, 单 worker 不保证看到完整 group。默认 λ=0 关闭, 由 env 开。
                #   SSL_DIV_MODE=center  : 只看 pred_center 方差 (旧版, E1 ablation 用)
                #   SSL_DIV_MODE=interval: 看 (pred_start, pred_end) 按时长归一后各自方差, 任一过低即罚
                #     -> 直接拦"start 钉死 0 / end 钉死"这类师生共塌的钻空子
                div_lambda = float(os.environ.get("SSL_DIV_LAMBDA", "0.0"))
                div_thresh = float(os.environ.get("SSL_DIV_THRESH", "0.1"))
                div_mode = os.environ.get("SSL_DIV_MODE", "center").lower()
                need_keys = ["ssl/pred_center"] if div_mode == "center" else ["ssl/pred_start", "ssl/pred_end"]
                if (div_lambda > 0 and all(k in data.non_tensor_batch for k in need_keys)
                        and "extra_info" in data.non_tensor_batch):
                    from collections import defaultdict
                    extra = data.non_tensor_batch["extra_info"]
                    rm = data.batch["rm_scores"]
                    resp_len = data.batch["responses"].size(-1)
                    amask = data.batch["attention_mask"]
                    if div_mode == "center":
                        centers = np.asarray(data.non_tensor_batch["ssl/pred_center"], dtype=np.float64)
                    else:
                        pstart = np.asarray(data.non_tensor_batch["ssl/pred_start"], dtype=np.float64)
                        pend = np.asarray(data.non_tensor_batch["ssl/pred_end"], dtype=np.float64)
                        durs = np.asarray([float(ei.get("duration", 1.0)) for ei in extra], dtype=np.float64)
                        durs = np.clip(durs, 1e-6, None)
                    groups = defaultdict(list)
                    for idx, ei in enumerate(extra):
                        groups[str(ei.get("sample_id", idx))].append(idx)
                    n_pen, pen_sum = 0, 0.0
                    for sid, idxs in groups.items():
                        if len(idxs) < 2:
                            continue
                        if div_mode == "center":
                            vals = centers[idxs]; vals = vals[vals >= 0]
                            if len(vals) < 2:
                                continue
                            deficit = max(0.0, div_thresh - float(np.std(vals)))
                        else:
                            # 只统计解析成功(pred_start>=0)的 rollout; start/end 均按各自时长归一
                            ok = pstart[idxs] >= 0
                            if ok.sum() < 2:
                                continue
                            gi = np.array(idxs)[ok]
                            sfrac = pstart[gi] / durs[gi]
                            efrac = pend[gi] / durs[gi]
                            # 任一端点方差过低都罚 (start 钉死 -> std(sfrac)≈0)
                            deficit = (max(0.0, div_thresh - float(np.std(sfrac)))
                                       + max(0.0, div_thresh - float(np.std(efrac))))
                        if deficit > 0:
                            pen = div_lambda * deficit
                            for idx in idxs:
                                vlen = int(amask[idx, -resp_len:].sum().item())
                                if vlen > 0:
                                    rm[idx, vlen - 1] -= pen
                            n_pen += 1
                            pen_sum += pen
                    print(f"[SSL-REWARD-WRAP:{name}] group-diversity penalty ({div_mode}): "
                          f"{n_pen}/{len(groups)} groups penalized "
                          f"(thr={div_thresh}, lam={div_lambda}, mean_pen={pen_sum/max(n_pen,1):.4f})",
                          flush=True)

                # ---- 每-prompt JS 权重 w_q (case级"注意力学习率"): 不改 reward, 乘在 advantage ----
                # 组内 parse-ok 的 ssl/js 均值 = JS_q(nats); 归一到[0,1](/LN2) -> sigmoid 软阶跃 ->
                # 存 ssl/w_q(每样本, 同组相同)。实际乘到 advantage 在 compute_advantage 后做(见
                # _wrap_compute_advantage), 因为 GRPO 组内除 std 会把乘在 reward 上的每组标量归一化掉。
                # 默认只算不缩放(SSL_WQ_ENABLE=0 时纯监控), 设 SSL_WQ_ENABLE=1 才真正加权。
                LN2 = float(np.log(2.0))
                wq_tau = float(os.environ.get("SSL_WQ_TAU", "0.6"))     # 软阶跃中心(归一 JS)
                wq_alpha = float(os.environ.get("SSL_WQ_ALPHA", "10.0"))  # 陡度
                wq_floor = float(os.environ.get("SSL_WQ_FLOOR", "0.3"))   # 地板(别归零, 防遗忘)
                wq_max = float(os.environ.get("SSL_WQ_MAX", "1.5"))       # 上限
                if ("extra_info" in data.non_tensor_batch
                        and "ssl/js" in data.non_tensor_batch
                        and "ssl/parse_ok" in data.non_tensor_batch):
                    from collections import defaultdict as _dd
                    extra = data.non_tensor_batch["extra_info"]
                    jsv = np.asarray(data.non_tensor_batch["ssl/js"], dtype=np.float64)
                    okv = np.asarray(data.non_tensor_batch["ssl/parse_ok"], dtype=np.float64)
                    groups = _dd(list)
                    for idx, ei in enumerate(extra):
                        groups[str(ei.get("sample_id", idx))].append(idx)
                    wq = np.full(len(extra), wq_floor, dtype=np.float64)
                    jsg = np.zeros(len(extra), dtype=np.float64)
                    for sid, idxs in groups.items():
                        ok = [i for i in idxs if okv[i] > 0.5]
                        use = ok if ok else idxs   # 无 parse-ok 则用全组(通常整组烂 -> JS≈max)
                        js_q = float(np.mean(jsv[use])) / LN2         # 归一 [0,1]
                        js_q = min(max(js_q, 0.0), 1.0)
                        w = wq_floor + (wq_max - wq_floor) / (1.0 + np.exp(-wq_alpha * (js_q - wq_tau)))
                        for i in idxs:
                            wq[i] = w
                            jsg[i] = js_q
                    data.non_tensor_batch["ssl/w_q"] = wq.astype(np.float32)
                    data.non_tensor_batch["ssl/js_group"] = jsg.astype(np.float32)
                    print(f"[SSL-REWARD-WRAP:{name}] w_q: JS_q(norm) mean={jsg.mean():.3f} "
                          f"w_q mean={wq.mean():.3f} min={wq.min():.3f} max={wq.max():.3f} "
                          f"(tau={wq_tau} alpha={wq_alpha} floor={wq_floor} max={wq_max}; "
                          f"adv_scale={'ON' if os.environ.get('SSL_WQ_ENABLE','0')=='1' else 'OFF/monitor'})",
                          flush=True)

                # 清理 orig_prompt_* 避免占用后续 pipeline 内存
                data.batch.pop("orig_prompt_ids", None)
                data.batch.pop("orig_prompt_mask", None)
                data.batch.pop("orig_prompt_pos", None)

                # 清理 multi_modal_inputs: ref_policy / actor PPO update 用的是
                # rollout 返回的 compressed input_ids (video tokens 已被压缩为1-2个placeholder),
                # 如果 mm 还在, verl 会把完整 video features 送给 compressed tokens → 报错
                # "Video features and video tokens do not match: tokens: 2, features 2160"
                # 这和 vanilla verl 行为一致: _get_gen_batch pop 了 mm, 后续都不带 mm forward
                if "multi_modal_inputs" in data.non_tensor_batch:
                    del data.non_tensor_batch["multi_modal_inputs"]
                    print(f"[SSL-REWARD-WRAP:{name}] cleaned up multi_modal_inputs from batch", flush=True)

                print(f"[SSL-REWARD-WRAP:{name}] done. rm_scores shape={data.batch['rm_scores'].shape}, "
                      f"old_log_probs in batch={('old_log_probs' in data.batch)}", flush=True)
            else:
                print(f"[SSL-REWARD-WRAP:{name}] rm_scores already present, skipping", flush=True)
        except Exception as e:
            print(f"[SSL-REWARD-WRAP:{name}] ERROR: {e}", flush=True)
            traceback.print_exc()
            raise
        return orig_fn(data, return_dict=return_dict)
    return ssl_reward_fn


def _wrap_compute_advantage(orig_fn):
    """在 GRPO advantage 算完后, 按每-prompt w_q 缩放 advantage(不是 reward!)。

    为什么在这里而不是 reward: GRPO 组内 (r-mean)/std 会把乘在 rm_scores 上的每组标量归一化掉,
    只有乘在归一化后的 advantage 上才生效。w_q 由 reward-wrap 存进 non_tensor_batch['ssl/w_q']
    (每样本, 同 prompt 组相同), 批内归一到均值1 -> 只重新分配步长, 不改全局有效 LR。
    仅 SSL_WQ_ENABLE=1 时生效; 否则透传(w_q 仍被算出并记录, 供监控)。
    """
    def wrapped(data, *args, **kwargs):
        data = orig_fn(data, *args, **kwargs)
        try:
            if (os.environ.get("SSL_WQ_ENABLE", "0") == "1"
                    and "ssl/w_q" in data.non_tensor_batch
                    and "advantages" in data.batch):
                wq = np.asarray(data.non_tensor_batch["ssl/w_q"], dtype=np.float64)
                mean_w = float(wq.mean()) if wq.size else 1.0
                if mean_w <= 1e-12:
                    mean_w = 1.0
                wq_n = wq / mean_w                       # 批内归一 mean=1 -> 不改有效 LR
                adv = data.batch["advantages"]
                wt = torch.tensor(wq_n, dtype=adv.dtype, device=adv.device)
                while wt.dim() < adv.dim():
                    wt = wt.unsqueeze(-1)
                data.batch["advantages"] = adv * wt
                print(f"[SSL-ADV-WQ] scaled advantages by w_q "
                      f"(mean_w_raw={mean_w:.3f}, n={wq.size}, "
                      f"norm_min={wq_n.min():.3f} norm_max={wq_n.max():.3f})", flush=True)
        except Exception as e:
            print(f"[SSL-ADV-WQ] ERROR (skip w_q scaling): {e}", flush=True)
        return data
    return wrapped


class SSLRayPPOTrainer(RayPPOTrainer):
    _saved_mm = None
    _saved_prompt_ids = None
    _saved_prompt_mask = None
    _saved_prompt_pos = None

    def _get_gen_batch(self, batch):
        """Override: 在 pop 前保存 multi_modal_inputs 和原始 prompt 数据。"""
        # Save multi_modal_inputs
        if "multi_modal_inputs" in batch.non_tensor_batch:
            self._saved_mm = batch.non_tensor_batch["multi_modal_inputs"]
        else:
            self._saved_mm = None
        # Save original prompt tensors (含展开的 video tokens)
        if "input_ids" in batch.batch:
            self._saved_prompt_ids = batch.batch["input_ids"].clone()
            self._saved_prompt_mask = batch.batch["attention_mask"].clone()
            self._saved_prompt_pos = batch.batch["position_ids"].clone()
            vtok = (self._saved_prompt_ids == 151656).sum(dim=-1)
            print(f"[SSL-TRAINER] _get_gen_batch: saved prompt "
                  f"shape={self._saved_prompt_ids.shape}, "
                  f"vtok(first3)={vtok[:3].tolist()}, "
                  f"mm={len(self._saved_mm) if self._saved_mm is not None else 0}",
                  flush=True)
        else:
            self._saved_prompt_ids = None

        return super()._get_gen_batch(batch)

    def fit(self):
        if not getattr(self, "_ssl_wrapped", False):
            print("[SSL-TRAINER] wrapping reward_fn for real-time TAD...", flush=True)
            try:
                from ssl_actor_worker import EXTRA_KEYS
                async_flag = self.config.reward_model.get("launch_reward_fn_async", False)
                assert not async_flag, (
                    "SSL 实时 reward 需 sync reward_fn (launch_reward_fn_async=false)")
                get_wg = lambda: self.actor_rollout_wg
                get_trainer = lambda: self
                self.reward_fn = _wrap_reward_fn(
                    self.reward_fn, get_wg, get_trainer, EXTRA_KEYS, name="train")
                if self.val_reward_fn is not None:
                    self.val_reward_fn = _wrap_reward_fn(
                        self.val_reward_fn, get_wg, get_trainer, EXTRA_KEYS, name="val")
                self._ssl_wrapped = True
                print("[SSL-TRAINER] reward_fn / val_reward_fn wrapped OK", flush=True)
            except Exception as e:
                print(f"[SSL-TRAINER] ERROR wrapping reward_fn: {e}", flush=True)
                traceback.print_exc()
                raise
        return super().fit()

    def _compute_old_log_prob(self, batch):
        """如果 reward 阶段已经计算了 old_log_probs, 直接复用。"""
        if "old_log_probs" in batch.batch:
            print("[SSL-TRAINER] _compute_old_log_prob: reusing pre-computed old_log_probs (no 2nd forward)", flush=True)
            old_log_probs = batch.batch.pop("old_log_probs")
            entropys = batch.batch.pop("entropys") if "entropys" in batch.batch else torch.zeros_like(old_log_probs)
            old_log_prob = DataProto.from_dict(
                tensors={"old_log_probs": old_log_probs, "entropys": entropys},
                meta_info={"temperature": self.config.actor_rollout_ref.rollout.temperature},
            )
            return old_log_prob, 0
        return super()._compute_old_log_prob(batch)


class SSLTaskRunner(TaskRunner):
    """在 Ray actor 进程内把 actor worker 换成 SSL 版、trainer 换成 SSLRayPPOTrainer。"""

    def add_actor_rollout_worker(self, config):
        print("[SSL-TASKRUNNER] add_actor_rollout_worker called, patching fsdp_workers...", flush=True)
        try:
            import verl.workers.fsdp_workers as fw
            from ssl_actor_worker import SSLActorRolloutRefWorker, SSLAsyncActorRolloutRefWorker
            fw.AsyncActorRolloutRefWorker = SSLAsyncActorRolloutRefWorker
            fw.ActorRolloutRefWorker = SSLActorRolloutRefWorker
            print(f"[SSL-TASKRUNNER] patched: ActorRolloutRefWorker={SSLActorRolloutRefWorker.__name__}, "
                  f"AsyncActorRolloutRefWorker={SSLAsyncActorRolloutRefWorker.__name__}", flush=True)
        except Exception as e:
            print(f"[SSL-TASKRUNNER] ERROR patching fsdp_workers: {e}", flush=True)
            traceback.print_exc()
            raise
        return super().add_actor_rollout_worker(config)

    def run(self, config):
        print("[SSL-TASKRUNNER] run() called, patching RayPPOTrainer...", flush=True)
        try:
            import verl.trainer.main_ppo as mp
            mp.RayPPOTrainer = SSLRayPPOTrainer
            print(f"[SSL-TASKRUNNER] RayPPOTrainer patched to {SSLRayPPOTrainer.__name__}", flush=True)
            # w_q: 包 ray_trainer.compute_advantage(fit 以模块全局名调用它), advantage 算完后按 w_q 缩放
            import verl.trainer.ppo.ray_trainer as _rt
            if not getattr(_rt, "_ssl_wq_patched", False):
                _rt.compute_advantage = _wrap_compute_advantage(_rt.compute_advantage)
                _rt._ssl_wq_patched = True
                print("[SSL-TASKRUNNER] compute_advantage wrapped for w_q advantage scaling "
                      f"(SSL_WQ_ENABLE={os.environ.get('SSL_WQ_ENABLE','0')})", flush=True)
        except Exception as e:
            print(f"[SSL-TASKRUNNER] ERROR patching RayPPOTrainer: {e}", flush=True)
            traceback.print_exc()
            raise
        return super().run(config)
