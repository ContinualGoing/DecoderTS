import argparse
import os
import torch
from exp.exp_main import Exp_Main
import random
import numpy as np

fix_seed = 2021
# fix_seed = 2022
# fix_seed = 2023
# fix_seed = 2024
# fix_seed = 2025
random.seed(fix_seed)
torch.manual_seed(fix_seed)
np.random.seed(fix_seed)
import itertools
import copy  # [新增] 用于深拷贝 args

parser = argparse.ArgumentParser(description='DecoderTS')

# basic config
parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
parser.add_argument('--train_only', type=bool, required=False, default=False, help='perform training on full input dataset without validation and testing')
parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
parser.add_argument('--model', type=str, default='DecoderTS', choices=['DecoderTS'],
                    help='model name (default: DecoderTS)')

# data loader
parser.add_argument('--data', type=str, required=True, default='ETTh1', help='dataset type')
parser.add_argument('--root_path', type=str, default='./dataset', help='root path of the data file')
parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
parser.add_argument('--features', type=str, default='M',
                    help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
parser.add_argument('--freq', type=str, default='h',
                    help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')
parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')

# forecasting task
parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
parser.add_argument('--label_len', type=int, default=48, help='start token length')
parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
parser.add_argument('--d_model', type=int, default=128, help='dimension of model')
parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
parser.add_argument('--drop_out', type=float, default=0.1, help='dropout')

# Patching
parser.add_argument('--patch_len', type=int, default=16, help='patch length')
parser.add_argument('--stride', type=int, default=8, help='stride')
parser.add_argument('--padding_patch', default='end', help='None: None; end: padding on the end')

# Moving Average
parser.add_argument('--ma_type', type=str, default='ema', help='reg, ema, dema')
parser.add_argument('--alpha', type=float, default=0.3, help='alpha')
parser.add_argument('--beta', type=float, default=0.3, help='beta')

# optimization
parser.add_argument('--num_workers', type=int, default=10, help='data loader num workers')
parser.add_argument('--itr', type=int, default=1, help='experiments times')
parser.add_argument('--train_epochs', type=int, default=50, help='train epochs')
parser.add_argument('--batch_size', type=int, default=128, help='batch size of train input data')
parser.add_argument('--patience', type=int, default=5, help='early stopping patience')
parser.add_argument('--learning_rate', type=float, default=0.01, help='optimizer learning rate')
parser.add_argument('--des', type=str, default='test', help='exp description')
parser.add_argument('--loss', type=str, default='mse', help='loss function')
parser.add_argument('--lradj', type=str, default='type3', help='adjust learning rate')
parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)
parser.add_argument('--revin', type=int, default=1, help='RevIN; True 1 False 0')
parser.add_argument('--weight_decay', type=float, default=1e-5)
# parser.add_argument('--warmup_epochs',type=int,default = 0)

# GPU
parser.add_argument('--use_gpu', type=int, default=1, help='use gpu (1) or cpu (0)')
parser.add_argument('--gpu', type=int, default=0, help='gpu')
parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')
parser.add_argument('--test_flop', action='store_true', default=False, help='See utils/tools for usage')
parser.add_argument('--hour_length', type=int, default=24, help='embedding length of hour index')
parser.add_argument('--day_length', type=int, default=7, help='embedding length of day index')
parser.add_argument('--layers', type=float, default=2)
parser.add_argument('--use_hour_index', type=int, default=1, help='1: use hour_index or 0: no use')
parser.add_argument('--use_day_index', type=int, default=0, help='1: use day_index or 0: no use')

parser.add_argument('--channel_independence', type=int, default=0, help='1: use day_index or 0: no use')

args = parser.parse_args()

args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

if args.use_gpu and args.use_multi_gpu:
    args.devices = args.devices.replace(' ', '')
    device_ids = args.devices.split(',')
    args.device_ids = [int(id_) for id_ in device_ids]
    args.gpu = args.device_ids[0]

print('Args in experiment:')
print(args)

Exp = Exp_Main

# [新增] 超参数搜索函数
def hyperparameter_search(base_args):
    # 1. 定义搜索空间 (你可以根据需要修改这里的列表) 
    #0.0005, 'batch_size': 256, 'e_layers': 3, 'd_model': 256, 'drop_out': 0.3}
    search_space = {
        # 'learning_rate': [0.005,0.001,0.0001,0.0005],
        # 'batch_size': [64,128,256,512],
        # 'e_layers': [2,3,4],    # 想要搜层数？直接加这一行
        # # 'd_model': [256, 512], # 想要搜维度？取消注释即可
        # # 'patch_len': [8, 16],  # 想要搜patch？取消注释即可 {'learning_rate': 0.0001, 'batch_size': 256, 'e_layers': 4}
        'learning_rate': [0.01],
        'batch_size': [128],
        'e_layers': [2],  # 想要搜层数？直接加这一行
        # 'learning_rate': [0.0001],
        # 'batch_size': [256],
        # 'e_layers': [2], 
        'd_model': [128], # 想要搜维度？取消注释即可
        'drop_out': [0.1],  # 想要搜patch？取消注释即可
        'lradj': ['type3'],  # 想要搜patch？取消注释即可
        # 'learning_rate': [0.0005],
        # 'batch_size': [256],
        # 'e_layers': [3],  # 想要搜层数？直接加这一行
        # # 'learning_rate': [0.0001],
        # # 'batch_size': [256],# 0.003, 'batch_size': 64, 'e_layers': 1, 'd_model': 128, 'drop_out': 0.5,
        # # 'e_layers': [2], 
        # 'd_model': [256], # 想要搜维度？取消注释即可
        # 'drop_out': [0.3],  # 想要搜patch？取消注释即可{'learning_rate': 0.003, 'batch_size': 128, 'e_layers': 2, 'd_model': 256, 'drop_out': 0.5, 'lradj': 'type3'}
    }
    
    #{'learning_rate': 0.0001, 'batch_size': 32, 'e_layers': 2}
    # 自动生成参数组合 (避免你手写嵌套循环)
    # keys: ['learning_rate', 'batch_size', 'e_layers']
    # values: [[0.001, 0.0001], [32, 64], [1, 2]]
    keys = list(search_space.keys())
    values = list(search_space.values())
    combinations = list(itertools.product(*values))
    
    print(f"\n[Info] Total combinations to run: {len(combinations)}")

    # 最佳记录
    best_mse = float('inf')
    best_mae = float('inf')
    best_params = {}

    # 开始循环
    for i, params in enumerate(combinations):
        current_args = copy.deepcopy(args)
        param_str = "" # 用于文件名标记
        
        # 1. 动态将当前组合赋值给 args
        print(f"\n>>> Run {i+1}/{len(combinations)}: ", end="")
        for key, value in zip(keys, params):
            # 核心：根据key名字修改args属性，不用手写 args.lr = ...
            setattr(current_args, key, value) 
            
            # 记录用于打印和文件名
            print(f"{key}={value}, ", end="")
            param_str += f"_{key}{value}"
        print("<<<")

        # 2. 设置 setting 字符串 (确保唯一性，加上了参数后缀)
        setting = '{}_{}_{}_ft{}_sl{}_ll{}_pl{}_{}{}'.format(
            current_args.model_id,
            current_args.model,
            current_args.data,
            current_args.features,
            current_args.seq_len,
            current_args.label_len,
            current_args.pred_len,
            current_args.des,
            param_str # 将变化的参数加入文件名，防止覆盖
        )

        try:
            # 3. 训练
            exp = Exp(current_args)
            print(f'>>>>>>> Start Training : {setting} >>>>>>>>>>>>>>>>>>>>>>>>>>')
            exp.train(setting)

            # 4. 测试 (确保 exp_main.py 的 test 返回 mse, mae)
            print(f'>>>>>>> Start Testing : {setting} >>>>>>>>>>>>>>>>>>>>>>>>>>')
            mse, mae = exp.test(setting)
            
            print(f"Result -> MSE: {mse:.6f}, MAE: {mae:.6f}")

            # 5. 记录最佳
            if mse < best_mse:
                best_mse = mse
                best_mae = mae
                # 记录当前的参数组合
                best_params = {k: v for k, v in zip(keys, params)}
                print(f"*** New Best Found! ***")

        except Exception as e:
            print(f"Error occurred: {e}")
        
        torch.cuda.empty_cache()

    print("\n" + "="*50)
    print("Search Completed!")
    print(f"Best Params: {best_params}")
    print(f"Best MSE: {best_mse}")
    print(f"Best MAE: {best_mae}")
    print("="*50)
    return best_params

if __name__ == '__main__':
    if args.is_training:
        # [修改] 使用超参数搜索替代原来的固定参数循环
        # 如果你只想跑一次原来的逻辑，可以把这里改回去，或者将 search_space 里的列表只留一个值
        print("Starting Hyperparameter Search Mode...")
        best_params = hyperparameter_search(args)
        
    else:
        # 测试模式保持不变
        param_str = "_learning_rate{}_batch_size{}_e_layers{}_d_model{}_drop_out{}_lradj{}".format(
            args.learning_rate, args.batch_size, args.e_layers,
            args.d_model, args.drop_out, args.lradj)
        setting = '{}_{}_{}_ft{}_sl{}_ll{}_pl{}_{}{}'.format(args.model_id,
                                                              args.model,
                                                              args.data,
                                                              args.features,
                                                              args.seq_len,
                                                              args.label_len,
                                                              args.pred_len,
                                                              args.des, param_str)

        exp = Exp(args)  # set experiments
        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test(setting, test=1)
        torch.cuda.empty_cache()