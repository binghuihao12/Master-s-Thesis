# -*- coding: utf-8 -*-
# @Time : 2024/02
# @Author : Based on L2D Framework
# @File : utils.py
# @Objective : 机器故障动态调度辅助工具函数

"""
工具函数模块

包含各种辅助功能：
- 数据生成
- 结果评估
- 可视化工具
- 文件IO
"""

import os
import sys
import copy
import json
import pickle
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from datetime import datetime

# 添加父目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ============================================================================
# 数据生成工具
# ============================================================================

def generate_instance(n_j, n_m, low=40, high=45, seed=None):
    """
    生成调度问题实例
    
    参数:
        n_j: 炉次数量
        n_m: 阶段数量
        low: 加工时间下限
        high: 加工时间上限
        seed: 随机种子
        
    返回:
        tuple: (加工时间矩阵, 机器分配矩阵)
    """
    if seed is not None:
        np.random.seed(seed)
    
    times = np.random.randint(low=low, high=high, size=(n_j, n_m))
    machines = np.tile(np.arange(1, n_m + 1), (n_j, 1))
    
    return times, machines


def generate_steel_instance(n_j, n_m, low=40, high=45, cct=None, seed=None):
    """
    生成炼钢连铸问题实例
    
    参数:
        n_j: 炉次数量
        n_m: 阶段数量
        low: 加工时间下限
        high: 加工时间上限
        cct: 连铸时间列表，如果为None则使用默认值
        seed: 随机种子
        
    返回:
        tuple: (加工时间矩阵, 机器分配矩阵)
    """
    if seed is not None:
        np.random.seed(seed)
    
    times = np.random.randint(low=low, high=high, size=(n_j, n_m))
    
    # 设置连铸时间（最后一道工序）
    if cct is None:
        cct = [30] * n_j
    times[:, -1] = cct
    
    machines = np.tile(np.arange(1, n_m + 1), (n_j, 1))
    
    return times, machines


def generate_batch_instances(n_j, n_m, num_instances, low=40, high=45, base_seed=0):
    """
    批量生成问题实例
    
    参数:
        n_j: 炉次数量
        n_m: 阶段数量
        num_instances: 实例数量
        low: 加工时间下限
        high: 加工时间上限
        base_seed: 基础随机种子
        
    返回:
        list: 实例列表
    """
    instances = []
    for i in range(num_instances):
        instance = generate_instance(n_j, n_m, low, high, seed=base_seed + i)
        instances.append(instance)
    return instances


# ============================================================================
# 评估工具
# ============================================================================

def calculate_metrics(original_cmax, failure_cmax, original_time, failure_time):
    """
    计算评估指标
    
    参数:
        original_cmax: 原始完工时间
        failure_cmax: 故障后完工时间
        original_time: 原始调度耗时
        failure_time: 重调度耗时
        
    返回:
        dict: 评估指标字典
    """
    return {
        'cmax_original': original_cmax,
        'cmax_failure': failure_cmax,
        'cmax_increase': failure_cmax - original_cmax,
        'cmax_ratio': failure_cmax / original_cmax if original_cmax > 0 else float('inf'),
        'time_original': original_time,
        'time_failure': failure_time,
        'time_total': original_time + failure_time,
        'degradation_pct': (failure_cmax - original_cmax) / original_cmax * 100 if original_cmax > 0 else 0
    }


def aggregate_metrics(metrics_list):
    """
    聚合多个实例的评估指标
    
    参数:
        metrics_list: 指标字典列表
        
    返回:
        dict: 聚合后的统计信息
    """
    if not metrics_list:
        return {}
    
    keys = metrics_list[0].keys()
    aggregated = {}
    
    for key in keys:
        values = [m[key] for m in metrics_list if key in m]
        if values:
            aggregated[f'{key}_mean'] = np.mean(values)
            aggregated[f'{key}_std'] = np.std(values)
            aggregated[f'{key}_min'] = np.min(values)
            aggregated[f'{key}_max'] = np.max(values)
    
    return aggregated


def compare_solutions(solution1, solution2):
    """
    比较两个调度方案
    
    参数:
        solution1: 调度方案1
        solution2: 调度方案2
        
    返回:
        dict: 比较结果
    """
    return {
        'cmax_diff': solution2.Cmax - solution1.Cmax,
        'cmax_ratio': solution2.Cmax / solution1.Cmax if solution1.Cmax > 0 else float('inf'),
        'schedule_diff': not np.array_equal(solution1.opIDsOnMchs, solution2.opIDsOnMchs)
    }


# ============================================================================
# 可视化工具
# ============================================================================

def plot_gantt_chart(schedule, n_j, n_m, n_p, title="调度甘特图", 
                     failure=None, save_path=None, show=True):
    """
    绘制甘特图
    
    参数:
        schedule: 调度方案字典或Solution对象
        n_j: 炉次数量
        n_m: 阶段数量
        n_p: 并行机数量列表
        title: 图表标题
        failure: 故障信息 (MachineFailure对象)
        save_path: 保存路径
        show: 是否显示图表
    """
    # 处理不同类型的输入
    if hasattr(schedule, 'opIDsOnMchs'):
        opIDsOnMchs = schedule.opIDsOnMchs
        mchsStartTimes = schedule.mchsStartTimes
        mchsEndTimes = schedule.mchsEndTimes
        opIDsOn_para = schedule.opIDsOn_para
        Cmax = schedule.Cmax
    else:
        opIDsOnMchs = schedule['opIDsOnMchs']
        mchsStartTimes = schedule['mchsStartTimes']
        mchsEndTimes = schedule['mchsEndTimes']
        opIDsOn_para = schedule['opIDsOn_para']
        Cmax = schedule.get('Cmax', mchsEndTimes.max())
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # 颜色配置
    colors = plt.cm.tab20(np.linspace(0, 1, n_j))
    
    y_labels = []
    y_ticks = []
    y_pos = 0
    
    # 绘制每个机器的工序
    for stage in range(n_m):
        for para in range(n_p[stage]):
            y_labels.append(f"阶段{stage+1}-机器{para+1}")
            y_ticks.append(y_pos)
            
            for col in range(n_j):
                op_id = opIDsOnMchs[stage][col]
                if op_id >= 0 and opIDsOn_para[stage][col] == para:
                    start = mchsStartTimes[stage][col]
                    end = mchsEndTimes[stage][col]
                    duration = end - start
                    heat_id = op_id // n_m
                    
                    # 绘制工序矩形
                    rect = plt.Rectangle(
                        (start, y_pos - 0.4),
                        duration, 0.8,
                        facecolor=colors[heat_id % len(colors)],
                        edgecolor='black',
                        linewidth=0.5
                    )
                    ax.add_patch(rect)
                    
                    # 添加工序标签
                    if duration > 10:  # 只在足够大的矩形上显示标签
                        ax.text(
                            start + duration / 2, y_pos,
                            f"H{heat_id+1}",
                            ha='center', va='center',
                            fontsize=8, fontweight='bold'
                        )
            
            y_pos += 1
    
    # 绘制故障时间窗口
    if failure is not None:
        failure_y = 0
        for s in range(failure.failure_stage):
            failure_y += n_p[s]
        failure_y += failure.failure_machine_id
        
        # 绘制故障区域
        ax.axvspan(
            failure.failure_time, failure.recovery_time,
            ymin=(failure_y - 0.5 + 0.5) / y_pos,
            ymax=(failure_y + 0.5 + 0.5) / y_pos,
            facecolor='red', alpha=0.3
        )
        
        # 绘制故障开始线
        ax.axvline(failure.failure_time, color='red', linestyle='--', 
                  linewidth=2, label='故障开始')
        ax.axvline(failure.recovery_time, color='green', linestyle='--', 
                  linewidth=2, label='故障恢复')
    
    # 设置坐标轴
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels)
    ax.set_xlabel('时间', fontsize=12)
    ax.set_ylabel('机器', fontsize=12)
    ax.set_title(f"{title} (Cmax={Cmax})", fontsize=14, fontweight='bold')
    ax.set_xlim(0, Cmax * 1.1)
    ax.set_ylim(-0.5, y_pos - 0.5)
    ax.grid(True, axis='x', alpha=0.3)
    
    # 添加图例
    legend_patches = [mpatches.Patch(color=colors[i % len(colors)], 
                                     label=f'炉次{i+1}') 
                     for i in range(min(n_j, 10))]
    if failure is not None:
        legend_patches.append(mpatches.Patch(color='red', alpha=0.3, 
                                             label='故障时间窗口'))
    ax.legend(handles=legend_patches, loc='upper right', fontsize=8)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"甘特图已保存: {save_path}")
    
    if show:
        plt.show()
    
    plt.close()


def plot_comparison(results, save_path=None, show=True):
    """
    绘制比较图
    
    参数:
        results: 比较结果列表，每个元素包含 'label', 'cmax_original', 'cmax_failure'
        save_path: 保存路径
        show: 是否显示
    """
    labels = [r['label'] for r in results]
    cmax_original = [r['cmax_original'] for r in results]
    cmax_failure = [r['cmax_failure'] for r in results]
    
    x = np.arange(len(labels))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, cmax_original, width, label='原始方案', color='steelblue')
    bars2 = ax.bar(x + width/2, cmax_failure, width, label='故障后方案', color='coral')
    
    ax.set_xlabel('测试场景')
    ax.set_ylabel('完工时间 (Cmax)')
    ax.set_title('故障处理效果比较')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(True, axis='y', alpha=0.3)
    
    # 添加数值标签
    def autolabel(bars):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.0f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=8)
    
    autolabel(bars1)
    autolabel(bars2)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    if show:
        plt.show()
    
    plt.close()


def plot_training_curves(training_log, save_path=None, show=True):
    """
    绘制训练曲线
    
    参数:
        training_log: 训练日志列表
        save_path: 保存路径
        show: 是否显示
    """
    if len(training_log) < 2:
        print("训练日志数据不足，无法绘图")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    updates = [log['update'] for log in training_log]
    rewards = [log['reward'] for log in training_log]
    losses = [log['loss'] for log in training_log]
    v_losses = [log['v_loss'] for log in training_log]
    
    # 移动平均
    window = min(50, len(rewards) // 10)
    if window > 1:
        rewards_smooth = np.convolve(rewards, np.ones(window)/window, mode='valid')
        losses_smooth = np.convolve(losses, np.ones(window)/window, mode='valid')
        v_losses_smooth = np.convolve(v_losses, np.ones(window)/window, mode='valid')
        updates_smooth = updates[window-1:]
    else:
        rewards_smooth = rewards
        losses_smooth = losses
        v_losses_smooth = v_losses
        updates_smooth = updates
    
    # 奖励曲线
    axes[0, 0].plot(updates, rewards, 'b-', alpha=0.3, label='原始')
    axes[0, 0].plot(updates_smooth, rewards_smooth, 'b-', linewidth=2, label='平滑')
    axes[0, 0].set_xlabel('更新次数')
    axes[0, 0].set_ylabel('奖励')
    axes[0, 0].set_title('训练奖励')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 策略损失曲线
    axes[0, 1].plot(updates, losses, 'r-', alpha=0.3, label='原始')
    axes[0, 1].plot(updates_smooth, losses_smooth, 'r-', linewidth=2, label='平滑')
    axes[0, 1].set_xlabel('更新次数')
    axes[0, 1].set_ylabel('损失')
    axes[0, 1].set_title('策略损失')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 价值损失曲线
    axes[1, 0].plot(updates, v_losses, 'g-', alpha=0.3, label='原始')
    axes[1, 0].plot(updates_smooth, v_losses_smooth, 'g-', linewidth=2, label='平滑')
    axes[1, 0].set_xlabel('更新次数')
    axes[1, 0].set_ylabel('损失')
    axes[1, 0].set_title('价值损失')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 故障数量（如果有）
    if 'num_failures' in training_log[0]:
        num_failures = [log['num_failures'] for log in training_log]
        axes[1, 1].plot(updates, num_failures, 'm-', alpha=0.7)
        axes[1, 1].set_xlabel('更新次数')
        axes[1, 1].set_ylabel('故障数量')
        axes[1, 1].set_title('每批次故障数量')
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"训练曲线已保存: {save_path}")
    
    if show:
        plt.show()
    
    plt.close()


# ============================================================================
# 文件IO工具
# ============================================================================

def save_solution(solution, filepath):
    """
    保存调度方案到文件
    
    参数:
        solution: Solution对象或字典
        filepath: 保存路径
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    if hasattr(solution, '__dict__'):
        data = solution.__dict__
    else:
        data = solution
    
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)
    
    print(f"方案已保存: {filepath}")


def load_solution(filepath):
    """
    从文件加载调度方案
    
    参数:
        filepath: 文件路径
        
    返回:
        dict: 调度方案数据
    """
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    return data


def save_results_json(results, filepath):
    """
    保存结果到JSON文件
    
    参数:
        results: 结果字典
        filepath: 保存路径
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    # 转换numpy数组为列表
    def convert_numpy(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: convert_numpy(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy(item) for item in obj]
        return obj
    
    results_converted = convert_numpy(results)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(results_converted, f, indent=2, ensure_ascii=False)
    
    print(f"结果已保存: {filepath}")


def load_results_json(filepath):
    """
    从JSON文件加载结果
    
    参数:
        filepath: 文件路径
        
    返回:
        dict: 结果数据
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


# ============================================================================
# 其他工具
# ============================================================================

def print_schedule_summary(solution, title="调度方案摘要"):
    """
    打印调度方案摘要
    
    参数:
        solution: Solution对象或字典
        title: 标题
    """
    if hasattr(solution, 'Cmax'):
        cmax = solution.Cmax
        n_j = solution.n_j
        n_m = solution.n_m
    else:
        cmax = solution.get('Cmax', solution['mchsEndTimes'].max())
        n_j = solution['opIDsOnMchs'].shape[1]
        n_m = solution['opIDsOnMchs'].shape[0]
    
    print(f"\n{title}")
    print("-" * 40)
    print(f"  炉次数: {n_j}")
    print(f"  阶段数: {n_m}")
    print(f"  完工时间 (Cmax): {cmax}")
    print("-" * 40)


def format_time(seconds):
    """
    格式化时间
    
    参数:
        seconds: 秒数
        
    返回:
        str: 格式化的时间字符串
    """
    if seconds < 0.001:
        return f"{seconds*1000000:.2f}μs"
    elif seconds < 1:
        return f"{seconds*1000:.2f}ms"
    elif seconds < 60:
        return f"{seconds:.2f}s"
    else:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m {secs:.2f}s"


def get_timestamp():
    """获取时间戳字符串"""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


if __name__ == '__main__':
    # 测试工具函数
    print("=" * 60)
    print("工具函数测试")
    print("=" * 60)
    
    # 测试数据生成
    print("\n1. 测试数据生成")
    times, machines = generate_instance(10, 5, seed=42)
    print(f"  生成实例: {times.shape}")
    
    # 测试指标计算
    print("\n2. 测试指标计算")
    metrics = calculate_metrics(200, 230, 0.1, 0.05)
    print(f"  指标: {metrics}")
    
    # 测试时间格式化
    print("\n3. 测试时间格式化")
    print(f"  0.0001s -> {format_time(0.0001)}")
    print(f"  0.5s -> {format_time(0.5)}")
    print(f"  65s -> {format_time(65)}")
    
    print("\n测试完成!")
