# DecoderTS 预测配置

从工程根目录执行以下示例。所有数据集脚本都直接调用上一级的 `run.py`，按脚本传入的超参数执行单次训练和测试。原有搜索命令仍可使用，传入 `--is_training 1 --model_id ...` 并省略 `--e_layers`、`--d_model`、`--drop_out` 时才会进入搜索模式。

```bash
# 数据不在本工程的 dataset 目录时，设置 CSV 所在目录
export DATA_ROOT=/path/to/your/dataset

# 查看参数，不加载数据
bash scripts/ETTm1.sh 96 --dry-run

# 检查三个分区的真实数据和前向计算，不训练
bash scripts/ETTm1.sh 96 --check

# 训练和测试一个预测长度
bash scripts/ETTm1.sh 96

# 按短到长依次运行该数据集的所有已选长度
bash scripts/ETTm1.sh
```

默认使用当前环境的 `python`。可以用 `PYTHON` 指定解释器，用 `NUM_WORKERS` 指定加载进程数。临时试跑可用 `TRAIN_EPOCHS=1 NUM_WORKERS=0 bash scripts/exchange_rate.sh 720`。正式运行请保留各数据集在日志中的轮数上限和早停设置。默认保存目录为 `checkpoints/kaileot/`，重复执行相同配置会更新同目录的权重。原测试程序向工程根目录的 `result.txt` 追加结果。

## 选取依据

共 11 个数据集、41 组配置。按数据文件、历史长度和预测长度分组，比较每次训练结束后的测试 MSE。MSE 相同时再比较同一次测试的 MAE。历史记录来自两个目录。

- `kaileot` 的 33 份日志提供了 3,151 次完成的测试，选出 29 组配置。另有 4 组按指定参数补充。
- `diushilv1_youlosspingheng` 的 8 份完整日志提供了 432 次测试。ETTh1 与 ETTh2 各有 96、192、336、720 四个预测长度，每组比较了 54 次试验。脚本使用对应的 ETTh 小时数据加载器，历史长度为 96。没有使用 `youfenjie_mask` 的记录。

日志选出的配置在脚本中注明了来源、试验编号及相应测试指标。按实际 CSV 文件名合并同一数据集的多份搜索。汇总表中 ETTh1、ETTh2 的日志名包含来源目录。

| 脚本 | 可执行预测长度 | 其中有未完成的搜索 |
| --- | --- | --- |
| AQWan.sh | 96、192、336、720 | 无 |
| Air.sh | 12、24、48 | 12、24 |
| CzeLan.sh | 96、192、336、720 | 720 |
| ETTh1.sh | 96、192、336、720 | 无 |
| ETTh2.sh | 96、192、336、720 | 无 |
| ETTm1.sh | 96、192、336、720 | 96 |
| ETTm2.sh | 96、192、336、720 | 无 |
| ZafNoo.sh | 96、192、336 | 无 |
| dianzhuang_hourly.sh | 12、24、48 | 48 |
| exchange_rate.sh | 96、192、336、720 | 192、720 |
| weather.sh | 96、192、336、720 | 无 |

- 未完成的搜索只比较已获得最终测试结果的试验。Exchange 192 步没有已完成的测试，按指定方案沿用 96 步的超参数。Air 48 步和 dianzhuang_hourly 的 12、24 步使用指定配置。以上四组未填入历史测试指标。
- Exchange 720 步的 70 次历史测试有最终 MSE 和 MAE，但历史验证损失均为 NaN。原加载器会丢弃唯一的 41 样本验证批次。新入口只在验证集小于一个批次时保留该批次，不改训练批量。该配置仅作历史候选，修正后早停轮次和结果可能变化。
- 每个长度显式传入 learning_rate、batch_size、e_layers、d_model、drop_out 和 lradj。日志未记录 OT 熵系数、迭代数或分解窗口的搜索值，因此沿用当前 DecoderTS 模型默认值。随机种子取自工程入口的 2021。
- 日志选出的 37 组配置依据原程序的测试集 MSE 排序。用于新论文对比时，应独立用验证集选参，再在未参与选参的测试集上评估。当前配置不保证重现旧模型的数值。

