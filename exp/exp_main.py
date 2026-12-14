from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from models import DecoderTS
from utils.tools import EarlyStopping, adjust_learning_rate, visual
from utils.metrics import metric

import numpy as np
import torch
import torch.nn as nn
from torch import optim
import os
import time
import warnings
import math
import csv
import traceback

# warnings.filterwarnings('ignore')

# [加速配置] 开启 TF32 精度，在 Ampere (3090/4090/A100等) 显卡上显著加速
# torch.set_float32_matmul_precision('high')


class Exp_Main(Exp_Basic):
    def __init__(self, args):
        super(Exp_Main, self).__init__(args)

    def _build_model(self):
        model_dict = {
            'DecoderTS': DecoderTS,
        }
        model = model_dict[self.args.model].Model(self.args).float()

        # [新增] Torch 2.0 编译加速
        # 注意：compile 必须在 DataParallel 包装之前执行
        # if hasattr(torch, "compile"):
        #     print("Using torch.compile to accelerate training...")
        #     model = torch.compile(model, mode="default")

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)

        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def frequency_loss(self, pred, target):
        # pred, target: [Batch, T, N]
        # 对预测维度 T 做 FFT
        pred_fft = torch.fft.rfft(pred, dim=1)
        target_fft = torch.fft.rfft(target, dim=1)
        mse_criterion, mae_criterion = self._select_criterion()

        # 计算幅值的差异 (Magnitude Loss)
        loss_amp = mse_criterion(torch.abs(pred_fft), torch.abs(target_fft))

        # 计算相位的差异 (Phase Loss) - 可选，有时只用幅值就够了
        # loss_phase = F.mse_loss(torch.angle(pred_fft), torch.angle(target_fft))

        return loss_amp

    def _select_optimizer(self):
        # model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        model_optim = optim.AdamW(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    # MSE and MAE criterion
    def _select_criterion(self):
        mse_criterion = nn.MSELoss()
        mae_criterion = nn.L1Loss()
        return mse_criterion, mae_criterion

    # ============================================================
    # [新增] 指标统计相关函数
    # ============================================================
    def _get_raw_model(self):
        """
        兼容 DataParallel。
        统计参数量 / MACs / FLOPs 时尽量使用原始模型。
        """
        if isinstance(self.model, nn.DataParallel):
            return self.model.module
        return self.model

    def _count_parameters(self):
        """
        返回:
            total_params: 总参数量
            trainable_params: 可训练参数量
        """
        model = self._get_raw_model()
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return total_params, trainable_params

    def _format_number(self, x):
        """
        用于打印大数字。
        """
        if x is None:
            return "N/A"
        if x >= 1e12:
            return "{:.4f}T".format(x / 1e12)
        if x >= 1e9:
            return "{:.4f}G".format(x / 1e9)
        if x >= 1e6:
            return "{:.4f}M".format(x / 1e6)
        if x >= 1e3:
            return "{:.4f}K".format(x / 1e3)
        return str(x)

    def _get_cpu_memory_mb(self):
        """
        获取当前进程 CPU 内存使用，单位 MB。
        Linux 下 ru_maxrss 单位通常是 KB。
        """
        try:
            import resource
            mem_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            mem_mb = mem_kb / 1024.0
            return mem_mb
        except Exception:
            return None

    def _get_gpu_memory_mb(self):
        """
        获取 GPU 最大显存使用，单位 MB。
        """
        if not torch.cuda.is_available():
            return None, None

        allocated_mb = torch.cuda.max_memory_allocated(self.device) / 1024.0 / 1024.0
        reserved_mb = torch.cuda.max_memory_reserved(self.device) / 1024.0 / 1024.0
        return allocated_mb, reserved_mb

    def _reset_gpu_memory_stats(self):
        """
        每个 epoch 前重置显存峰值统计。
        """
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)

    def _move_profile_batch_to_device(self, batch):
        """
        使用真实 dataloader 的一个 batch 做 MACs/FLOPs 统计，
        避免手写 dummy input 时 shape 不匹配。
        """
        batch_x, batch_y, batch_x_mark, batch_y_mark, hour_index, day_index = batch

        profile_batch_size = 1

        batch_x = batch_x[:profile_batch_size].float().to(self.device)
        hour_index = hour_index[:profile_batch_size].int().to(self.device)

        day_index = day_index[:profile_batch_size]
        if torch.all(day_index != -1):
            day_index = day_index.int().to(self.device)

        return batch_x, hour_index, day_index

    def _calculate_macs_flops(self, train_loader):
        """
        统计 MACs 和 FLOPs。

        说明:
        - 依赖 thop: pip install thop
        - 一般 FLOPs 约等于 2 * MACs，这里按该常见约定记录。
        - 如果模型里有 thop 不支持的自定义算子，可能统计失败；失败不会影响训练。
        """
        try:
            from thop import profile
        except Exception:
            print("[Metrics] thop is not installed. MACs/FLOPs will be recorded as N/A.")
            print("[Metrics] Install with: pip install thop")
            return None, None, "thop_not_installed"

        try:
            raw_model = self._get_raw_model()
            raw_model.eval()

            first_batch = next(iter(train_loader))
            batch_x, hour_index, day_index = self._move_profile_batch_to_device(first_batch)

            with torch.no_grad():
                macs, params_from_thop = profile(
                    raw_model,
                    inputs=(batch_x, hour_index, day_index),
                    verbose=False
                )

            flops = 2 * macs

            raw_model.train()

            return macs, flops, None

        except Exception as e:
            print("[Metrics] Failed to calculate MACs/FLOPs.")
            print("[Metrics] Reason:", str(e))
            traceback.print_exc()
            self.model.train()
            return None, None, str(e)

    def _init_metrics_csv(self, metrics_file):
        """
        初始化 CSV 文件。
        """
        header = [
            "epoch",
            "train_steps",
            "total_params",
            "trainable_params",
            "macs",
            "flops",
            "train_loss",
            "vali_loss",
            "test_loss",
            "epoch_time_sec",
            "test_time_sec",
            "gpu_max_allocated_mb",
            "gpu_max_reserved_mb",
            "cpu_memory_mb",
            "learning_rate"
        ]

        with open(metrics_file, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)

    def _append_metrics_csv(
        self,
        metrics_file,
        epoch,
        train_steps,
        total_params,
        trainable_params,
        macs,
        flops,
        train_loss,
        vali_loss,
        test_loss,
        epoch_time_sec,
        test_time_sec,
        gpu_max_allocated_mb,
        gpu_max_reserved_mb,
        cpu_memory_mb,
        learning_rate
    ):
        """
        每个 epoch 追加一行指标。
        """
        row = [
            epoch,
            train_steps,
            total_params,
            trainable_params,
            macs if macs is not None else "N/A",
            flops if flops is not None else "N/A",
            train_loss,
            vali_loss,
            test_loss,
            epoch_time_sec,
            test_time_sec,
            gpu_max_allocated_mb if gpu_max_allocated_mb is not None else "N/A",
            gpu_max_reserved_mb if gpu_max_reserved_mb is not None else "N/A",
            cpu_memory_mb if cpu_memory_mb is not None else "N/A",
            learning_rate
        ]

        with open(metrics_file, mode="a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(row)

    def vali(self, vali_data, vali_loader, criterion, is_test=True):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, hour_index, day_index) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                hour_index = hour_index.int().to(self.device)

                # without week-level bank
                if torch.all(day_index != -1):
                    day_index = day_index.int().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # encoder - decoder
                outputs = self.model(batch_x, hour_index, day_index)
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                # if train, use ratio to scale the prediction
                if not is_test:
                    # Arctangent loss with weight decay
                    self.ratio = np.array(
                        [-1 * math.atan(i + 1) + math.pi / 4 + 1 for i in range(self.args.pred_len)]
                    )
                    self.ratio = torch.tensor(self.ratio).unsqueeze(-1).to(self.device)

                    pred = outputs * self.ratio
                    true = batch_y * self.ratio
                else:
                    pred = outputs
                    true = batch_y

                loss = criterion(pred, true)
                total_loss.append(loss.item())

        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        # ============================================================
        # [新增] 初始化指标记录
        # ============================================================
        metrics_file = os.path.join(path, "metrics_log.csv")
        self._init_metrics_csv(metrics_file)

        total_params, trainable_params = self._count_parameters()
        macs, flops, profile_error = self._calculate_macs_flops(train_loader)

        print("\n================ Model Complexity ================")
        print("# Parameters       : {} ({})".format(total_params, self._format_number(total_params)))
        print("# Trainable Params : {} ({})".format(trainable_params, self._format_number(trainable_params)))
        print("# MACs             : {}".format(self._format_number(macs)))
        print("# FLOPs            : {}".format(self._format_number(flops)))
        if profile_error is not None:
            print("# MACs/FLOPs Note  : {}".format(profile_error))
        print("Metrics CSV        : {}".format(metrics_file))
        print("==================================================\n")

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        mse_criterion, mae_criterion = self._select_criterion()

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()

            # [新增] 每个 epoch 前重置 GPU 峰值显存统计
            self._reset_gpu_memory_stats()

            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, hour_index, day_index) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()

                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                hour_index = hour_index.int().to(self.device)

                if torch.all(day_index != -1):
                    day_index = day_index.int().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # encoder - decoder
                outputs = self.model(batch_x, hour_index, day_index)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                loss_bal = self.model.get_balance_loss()

                # Arctangent loss with weight decay
                self.ratio = np.array(
                    [-1 * math.atan(i + 1) + math.pi / 4 + 1 for i in range(self.args.pred_len)]
                )
                self.ratio = torch.tensor(self.ratio).unsqueeze(-1).to(self.device)

                outputs = outputs * self.ratio
                batch_y = batch_y * self.ratio

                loss = mae_criterion(outputs, batch_y) + 0.001 * loss_bal

                train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(
                        i + 1, epoch + 1, loss.item()
                    ))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                loss.backward()
                model_optim.step()

            epoch_time_sec = time.time() - epoch_time
            print("Epoch: {} cost time: {}".format(epoch + 1, epoch_time_sec))

            train_loss = np.average(train_loss)

            vali_loss = self.vali(vali_data, vali_loader, mae_criterion, is_test=False)

            test_time_start = time.time()
            test_loss = self.vali(test_data, test_loader, mse_criterion)
            test_time_sec = time.time() - test_time_start

            # ============================================================
            # [新增] 统计内存和学习率
            # ============================================================
            gpu_max_allocated_mb, gpu_max_reserved_mb = self._get_gpu_memory_mb()
            cpu_memory_mb = self._get_cpu_memory_mb()
            current_lr = model_optim.param_groups[0]["lr"]

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss
            ))

            print(
                "[Metrics] Epoch: {0} | Params: {1} | MACs: {2} | FLOPs: {3} | "
                "GPU Allocated: {4} MB | GPU Reserved: {5} MB | CPU Memory: {6} MB | "
                "Epoch Time: {7:.4f}s | Test Time: {8:.4f}s".format(
                    epoch + 1,
                    self._format_number(total_params),
                    self._format_number(macs),
                    self._format_number(flops),
                    "{:.2f}".format(gpu_max_allocated_mb) if gpu_max_allocated_mb is not None else "N/A",
                    "{:.2f}".format(gpu_max_reserved_mb) if gpu_max_reserved_mb is not None else "N/A",
                    "{:.2f}".format(cpu_memory_mb) if cpu_memory_mb is not None else "N/A",
                    epoch_time_sec,
                    test_time_sec
                )
            )

            # [新增] 写入 CSV
            self._append_metrics_csv(
                metrics_file=metrics_file,
                epoch=epoch + 1,
                train_steps=train_steps,
                total_params=total_params,
                trainable_params=trainable_params,
                macs=macs,
                flops=flops,
                train_loss=train_loss,
                vali_loss=vali_loss,
                test_loss=test_loss,
                epoch_time_sec=epoch_time_sec,
                test_time_sec=test_time_sec,
                gpu_max_allocated_mb=gpu_max_allocated_mb,
                gpu_max_reserved_mb=gpu_max_reserved_mb,
                cpu_memory_mb=cpu_memory_mb,
                learning_rate=current_lr
            )

            early_stopping(vali_loss, self.model, path)

            if early_stopping.early_stop:
                print("Early stopping")
                break

            adjust_learning_rate(model_optim, epoch + 1, self.args)

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))
        # os.remove(best_model_path)

        print("\n[Metrics] Training metrics saved to: {}".format(metrics_file))

        return self.model

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')

        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join(self.args.checkpoints, setting, 'checkpoint.pth')))

        preds = []
        trues = []
        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        test_time_start = time.time()

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, hour_index, day_index) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                hour_index = hour_index.int().to(self.device)
                if torch.all(day_index != -1):
                    day_index = day_index.int().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # encoder - decoder
                outputs = self.model(batch_x, hour_index, day_index)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()

                pred = outputs
                true = batch_y

                preds.append(pred)
                trues.append(true)

                # if i % 20 == 0:
                #     input = batch_x.detach().cpu().numpy()
                #     gt = np.concatenate((input[0, :, -1], true[0, :, -1]), axis=0)
                #     pd = np.concatenate((input[0, :, -1], pred[0, :, -1]), axis=0)
                #     visual(gt, pd, os.path.join(folder_path, str(i) + '.pdf'))

        test_time_sec = time.time() - test_time_start
        print("[Metrics] Final Test Time: {:.4f}s".format(test_time_sec))

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)

        mae, mse = metric(preds, trues)
        print('mse:{}, mae:{}'.format(mse, mae))

        f = open("result.txt", 'a')
        f.write(setting + "  \n")
        f.write('mse:{}, mae:{}'.format(mse, mae))
        f.write('\n')
        f.write('test_time:{:.6f}s'.format(test_time_sec))
        f.write('\n')
        f.write('\n')
        f.close()

        return mse, mae