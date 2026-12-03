# TurboVLA · LIBERO-Long 复现与评测（含 routed action head 实验）

> **方法不是我提出的。** 本仓库是官方 TurboVLA 实现的工作副本：模型、训练配方与代码均来自原作者。
> 我在其之上做的是**评测协议复现**与**一组动作头（action head）替换实验**。
>
> 官方仓库 <https://github.com/H-EmbodVis/TurboVLA> ｜ 论文 arXiv:2607.27205 ｜ 许可证 Apache-2.0
> 上游 README 原文保留在 [`README_upstream.md`](README_upstream.md)，模型权重不随仓库分发。

## 一句话

在 LIBERO-Long 上复现已发布 checkpoint 的闭环评测（469/500），并尝试一个双动作头路由实验，
得到 477/500（95.4%，+8/500）——但**这个增益没有通过我预注册的严格门限**，因此按“未证实的改进”记录。

## 我做了什么 / 没做什么

| 项 | 内容 |
|---|---|
| 评测范围 | LIBERO-Long，单 checkpoint 闭环，全部 10 个任务 |
| 固定条件 | 开环步数 12、action chunk 12、seed 7、BF16、原始任务指令、`phase_source=none` |
| 基线 | 已发布动作头 **469/500** |
| 我的实验 | 双动作头路由（routed，alpha=1）**477/500（95.4%）** |
| 协议 | 预注册 strict gate；重复实验单独归档，不与首次运行混合统计 |
| 没做 | 没有重训基座模型；没有真机实验；没有改数据与训练配方 |

## 结果

| 划分 | 处理的任务 | 成功 |
|---|---|---:|
| 目标（继续 BC 动作头） | 0、6 | 88/100 |
| 保持（原发布动作头） | 1、2、3、4、5、7、8、9 | 389/400 |
| **合计** | 全部 10 | **477/500（95.4%）** |
| 已发布基线 | 全部 10 | 469/500 |

**必须一起读的结论**：+8/500 未通过严格门限——目标任务出现 3 次回退（门限为 ≤2），
且主运行中有 1 个范围外回合与已发布路由不一致。所以这是“目前观察到的最好结果”，
不是“被证实的改进”。

## 路由机制（我加的部分）

两个动作头并存：

1. 原发布动作头处理所有普通任务；
2. 第二个动作头从 task-0 / task-6 的继续行为克隆模型复制而来，**只精确匹配**两条规范指令字符串：

   - `put both the alphabet soup and the tomato sauce in the basket`
   - `put the white mug on the plate and put the chocolate pudding to the right of the plate`

路由就是 Python 字符串精确匹配——大小写、空格、改写都会落回原发布头。
alpha=1 时，70 个目标头张量等于继续 BC 模型的对应张量，其余 672 个保持已发布值不变。

## 三种“复现”要分清

1. **校验归档产物**：哈希一致即可确认归档 checkpoint 与 477/500 分析是同一份；
2. **重跑评测协议**：同模型同设置，但 CUDA / MuJoCo 执行不是逐位确定的
   （主运行 task 3 episode 32 失败过一次，后续 5 次重复及基线 5 次重复均在 208 步内成功）；
3. **重新训练**：本仓库不涉及。

## 运行

先按上游方式安装（见 `README_upstream.md` 或 `experiments/libero/README.md`），再：

```bash
python experiments/libero/evaluate.py \
  --ckpt_path <routed_ckpt.pth> \
  --task_suite_name libero_10 --task_ids 0,6 --episode_ids 0 \
  --num_open_loop_steps 12 --chunk_size 12 --seed 7 --precision bf16
```

完整复现步骤与门限定义见 [`experiments/libero/REPRODUCE_ROUTED_477.md`](experiments/libero/REPRODUCE_ROUTED_477.md)。

## 目录里哪些是我的

```
experiments/libero/            评测、训练入口与复现文档（我的改动集中于此）
experiments/libero/REPRODUCE_ROUTED_477.md   预注册门限与复现步骤
LICENSE, assets/, third_party/, scripts/, turbovla/   上游代码，未改动
```

## 已知限制

- 只评测单个已发布 checkpoint，未做多 seed 置信区间；
- 路由依赖精确字符串，换措辞即失效，不是通用方法；
- 增益幅度（8/500）在评测噪声量级附近，不足以支撑“改进”结论；
- 未做真机验证。

## 引用与许可

```bibtex
@article{xie2026turbovla,
  title  = {TurboVLA: Real-Time Vision-Language-Action Model at 32 Hz on an RTX 4090 with <1 GB VRAM},
  author = {Xie, Hengyi and Yao, Chenfei and Wu, Xianjin and Xi, Xuanyang and Tang, Yiping
            and Xu, Di and Zhu, Yingying and Liang, Dingkang and Bai, Xiang and Ding, Han},
  year   = {2026}
}
```

代码遵循上游 Apache-2.0；本仓库中我新增的脚本与文档同许可。
本仓库不代表原作者对上述实验的认可。
