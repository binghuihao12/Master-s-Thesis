# -*- coding: utf-8 -*-
"""
验证数据生成脚本

本脚本用于生成训练和验证用的调度问题实例数据。

说明:
=====
1. 机器故障模块可以**完全复用**原有的验证数据
2. 原因是：故障是在运行时动态注入的，基础调度数据格式相同
3. 只有当你需要测试不同规模(n_j, n_m)的问题时，才需要生成新数据

使用方法:
========
    方式1: 直接运行（使用默认参数）
    python generate_data.py
    
    方式2: 指定参数
    python generate_data.py --n_j 15 --n_m 5 --batch_size 100

生成的文件将保存在 ../DataGen/ 目录中，格式为:
    generatedData{n_j}_{n_m}_Seed{seed}.npy
"""

import os
import sys
import argparse
import numpy as np

# 添加父目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from uniform_instance_gen import uni_instance_gen


def generate_validation_data(n_j, n_m, low, high, batch_size, seed, output_dir):
    """
    生成验证数据
    
    参数:
        n_j: 工件数（炉次数）
        n_m: 机器数（阶段数）
        low: 加工时间下限
        high: 加工时间上限
        batch_size: 生成的实例数量
        seed: 随机种子
        output_dir: 输出目录
    """
    print("=" * 50)
    print("验证数据生成器")
    print("=" * 50)
    print(f"参数配置:")
    print(f"  - 工件数 (n_j): {n_j}")
    print(f"  - 阶段数 (n_m): {n_m}")
    print(f"  - 加工时间范围: [{low}, {high}]")
    print(f"  - 生成数量: {batch_size}")
    print(f"  - 随机种子: {seed}")
    print(f"  - 输出目录: {output_dir}")
    print("=" * 50)
    
    # 设置随机种子
    np.random.seed(seed)
    
    # 生成数据
    print(f"正在生成 {batch_size} 个调度问题实例...")
    data = np.array([uni_instance_gen(n_j=n_j, n_m=n_m, low=low, high=high) 
                     for _ in range(batch_size)])
    
    print(f"数据维度: {data.shape}")
    print(f"  - {data.shape[0]} 个实例")
    print(f"  - 每个实例包含 2 个矩阵 (加工时间 和 机器分配)")
    print(f"  - 矩阵大小: {n_j} x {n_m}")
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存数据
    filename = f'generatedData{n_j}_{n_m}_Seed{seed}.npy'
    filepath = os.path.join(output_dir, filename)
    np.save(filepath, data)
    
    print(f"\n✓ 数据已保存: {filepath}")
    print(f"  文件大小: {os.path.getsize(filepath) / 1024:.2f} KB")
    
    return filepath


def check_existing_data(output_dir, n_j, n_m, seed):
    """检查是否已存在相同配置的数据"""
    filename = f'generatedData{n_j}_{n_m}_Seed{seed}.npy'
    filepath = os.path.join(output_dir, filename)
    
    if os.path.exists(filepath):
        print(f"\n提示: 数据文件已存在: {filepath}")
        print(f"  如果要重新生成，请删除该文件后重试")
        return True
    return False


def list_available_data(output_dir):
    """列出已有的数据文件"""
    if not os.path.exists(output_dir):
        print(f"DataGen目录不存在: {output_dir}")
        return
    
    files = [f for f in os.listdir(output_dir) if f.endswith('.npy')]
    
    if files:
        print("\n当前已有的验证数据:")
        print("-" * 40)
        for f in sorted(files):
            # 解析文件名
            try:
                parts = f.replace('generatedData', '').replace('.npy', '').split('_')
                n_j = parts[0]
                n_m = parts[1]
                seed = parts[2].replace('Seed', '')
                filepath = os.path.join(output_dir, f)
                size_kb = os.path.getsize(filepath) / 1024
                print(f"  {f}")
                print(f"    └─ n_j={n_j}, n_m={n_m}, seed={seed}, size={size_kb:.1f}KB")
            except:
                print(f"  {f}")
        print("-" * 40)
        print(f"共 {len(files)} 个数据文件")
    else:
        print("DataGen目录中没有数据文件")


def main():
    parser = argparse.ArgumentParser(description='生成调度问题验证数据')
    
    parser.add_argument('--n_j', type=int, default=10, 
                        help='工件数/炉次数 (默认: 10)')
    parser.add_argument('--n_m', type=int, default=5, 
                        help='阶段数 (默认: 5)')
    parser.add_argument('--low', type=int, default=40, 
                        help='加工时间下限 (默认: 40)')
    parser.add_argument('--high', type=int, default=45, 
                        help='加工时间上限 (默认: 45)')
    parser.add_argument('--batch_size', type=int, default=100, 
                        help='生成实例数量 (默认: 100)')
    parser.add_argument('--seed', type=int, default=200, 
                        help='随机种子 (默认: 200)')
    parser.add_argument('--list', action='store_true', 
                        help='列出已有的数据文件')
    parser.add_argument('--force', action='store_true', 
                        help='强制重新生成（覆盖已有文件）')
    
    args = parser.parse_args()
    
    # 输出目录（项目根目录下的 DataGen）
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(project_root, 'DataGen')
    
    # 如果只是列出文件
    if args.list:
        list_available_data(output_dir)
        return
    
    # 检查是否已存在
    if not args.force and check_existing_data(output_dir, args.n_j, args.n_m, args.seed):
        response = input("是否覆盖? (y/n): ").strip().lower()
        if response != 'y':
            print("已取消")
            return
    
    # 生成数据
    generate_validation_data(
        n_j=args.n_j,
        n_m=args.n_m,
        low=args.low,
        high=args.high,
        batch_size=args.batch_size,
        seed=args.seed,
        output_dir=output_dir
    )
    
    print("\n完成! 现在可以使用该数据进行训练:")
    print(f"  python train_failure.py --n_j {args.n_j} --n_m {args.n_m}")


if __name__ == '__main__':
    main()
