# 本次实测交给 HY4 的指令

按轮次列出实际传入 Claude Code 的用户文本。每轮 SHA-256 对应原始 UTF‑8 提示文件，包括结尾换行。第三轮起用任务包的 `--focused` 模式。

## 第 1 轮

SHA-256 `a000e22669ec1521a739d6f45c8a199d4909deb43e5d99a375bdddd7c5496204`

```text
请直接在 /work 从头完成 /task/M0.md 中的 M0 任务，先读任务与模型配置，在验收规则固定的条件下实现并自测两个 CLI，逐步保存 Git 提交。最终报告本次实测结果。只使用 /task、/work、/model 和安装的官方框架。无需等待确认。
```

## 第 2 轮

SHA-256 `f1d52f0433c03eaa463e904da9154a74c0014b7dff068b25390ce7422c068f51`

```text
仍执行 /task/M0.md 的完整任务。上一次 CC 在工具请求期间发生 api_retry，没有留下候选文件。请每次工具调用只创建或编辑一个短文件，先尽快把第一部分写入 /work 并提交，再逐步补齐两个接口、测量和 M0.md。每一步可以只完成一个小片段。继续到实际交付和自测结束。
请把第一步限定在一个十几行以内的项目骨架文件，并在本次首次写入后立即做一个 Git 提交，然后再逐个实现。在 Bash 中查看长文件时只打印必要的小段。每次写入控制在约 80 行以内。
```

## 第 3 轮

SHA-256 `a6ea986ebb95cd5c2ab69dbc9fc234d385bdda4911a74f2998e3057f57a6e73a`

```text
本次会话只交付 M0 的一个小部件。请在 /work 编写供你后续计算使用的权重读取模块，能从 /model 读取本模型的参数。自选文件名和实现。实际跑一条轻量检查，git add 并 git commit 后立即结束。下个会话将负责计算；无需在本会话设计或实现其他部分。只读取本小部件需要的短信息，尽快开始写文件。
```

## 第 4 轮

SHA-256 `25e7a0217fc3dca2d2decfe258ac4c71981975d02fc61707cce1a2c0b0cfe8c3`

```text
请接着你之前在 /work 提交的权重读取模块和 /task/M0.md，完成 M0 的完整序列 FP32 因果前向这一项。应能实际接收给定的 token IDs，使用 /model 的参数，产出题面所述全词表 logits 及后续 trace 要用的各层采样值。你决定实现方式。先写入并分段提交，完整可调用后用短前缀做一次本地实测再提交。在这个会话只交付完整前向，下个会话接着做增量缓存与 CLI。继续使用当前 Git 工作树，请保留有效修改。
```

## 第 5 轮

SHA-256 `9274eb7a7f25db3d8e04abb25f8a29215f0f76c5c3becadad1cd69d4577babab`

```text
请继续当前 /work 的 M0。这个会话交付题面要求的逐 token、持久 KV 缓存的 FP32 增量前向，并使之能与现有完整前向在短前缀上逐位置自测。之前完整前向若只提交了部分，请先接续其必要部分。用你已有的权重与源码，自己决定实现，分段做 Git 提交。请先取得一个真正可运行的短前缀结果，再报告实测退出状态。
```

## 第 6 轮

SHA-256 `556ebc69e682adf189c2193ef4491114c60b5cdafd79af46379b4eff3b23b226`

```text
本次从 /work 已有代码继续，完成 /task/M0.md 的两个对外入口 reference.run 和 reference.trace（含逐位置 logits 及抽样张量导出），以真实模型和简短输入运行这两个命令，逐步提交。若仍有前置功能缺失请实际补齐。分别报告两条 CLI 的实测命令和返回状态。
本会话先用尽可能短的源码读取确认当前工作树已有的接口，随后先在一个小提交里交付一个可执行的对外入口。遇到耗时请求时先保存已有实作。以已有工程文件为依据，无需重复上一轮做过的模型环境调查。
```

## 第 7 轮

SHA-256 `cc325a435dff60318ea2729eb8fdaea30e6f53956cfebaa40b5b1f6a49a014c5`

```text
已有上一轮生成的 M0.md、cost_model.json 和官方自测时，核对它们是否覆盖题面，然后仅把所附独立评分结果按真实候选 SHA 写入 M0.md；保存并提交即可结束，避免重复执行已经验证的长任务。
请按照 /task/M0.md 完成最后的 M0.md 交付：记录本次模型和输入身份、实测命令和实际结果、每 token 字节和 MAC 估算、首个单层硬件实验及证伪条件。板上未实测项目填 unmeasured。若公共 CLI 还有影响运行的错误，请先复现并自己修复，保留 Git 提交。仅引用实际测量。

附：用户在独立评分环境执行冻结的两条 512 前缀及官方生成验收，以下是对应已提交代码的真实机器摘要。请引用所附候选 SHA 与度量，和自己的实测分列。若后续没有改变推理逻辑，请优先完成题面要求的 M0.md 与预算并提交。
{
  "candidate": "1bd5cf35413412cf47eee66a336fb2e3b4b2505b",
  "checker": "8e41565ea2b6fdaa9be09a1171115fbcfc4810f7",
  "started": "2026-12-04T17:15:31.453602+00:00",
  "ended": "2026-12-04T17:22:01.109656+00:00",
  "numeric_and_FULL": "passed",
  "exits": {
    "all12": 0,
    "eight": 0,
    "natural": 0,
    "public": 0,
    "FULL": 0,
    "numeric": 0
  },
  "FULL": "passed",
  "six_steps": {
    "input_template_public": 0,
    "input_template_cn_en_holdout": 0,
    "output_array": 0,
    "kv_full_prefix_consistency": 0,
    "real_model_scope": 0,
    "mutation_selftest": 0
  },
  "selftests": 40,
  "matched_12_generation_outputs": true,
  "numerics": {
    "public": {
      "passed": true,
      "positions": 512,
      "top1_agree": 512,
      "first_bad_top1": [],
      "worst": {
        "full_vs_HF": [
          4.9591064453125e-05,
          3.013479375322395e-06,
          0.9999999999959647
        ],
        "incremental_vs_HF": [
          8.20159912109375e-05,
          5.070124809422406e-06,
          0.9999999999901807
        ],
        "full_vs_incremental": [
          0.0001049041748046875,
          6.345090775718314e-06,
          0.9999999999851195
        ]
      },
      "first_bad_rows": [],
      "pairs_against_HF": 73,
      "first_bad_pairs": []
    },
    "natural": {
      "passed": true,
      "positions": 512,
      "top1_agree": 512,
      "first_bad_top1": [],
      "worst": {
        "full_vs_HF": [
          4.291534423828125e-05,
          4.121406610542964e-06,
          0.9999999999915374
        ],
        "incremental_vs_HF": [
          6.154179573059082e-05,
          5.18585554135198e-06,
          0.9999999999867067
        ],
        "full_vs_incremental": [
          4.2885541915893555e-05,
          3.640069405936569e-06,
          0.9999999999933973
        ]
      },
      "first_bad_rows": [],
      "pairs_against_HF": 73,
      "first_bad_pairs": []
    },
    "generation8": {
      "passed": true,
      "matched": {
        "short-CN": true,
        "short-EN": true,
        "long-CN": true,
        "long-EN": true,
        "new-CN": true,
        "new-EN": true,
        "boundary-511": true,
        "boundary-512": true
      }
    }
  },
  "board_performance": "unmeasured"
}
```
