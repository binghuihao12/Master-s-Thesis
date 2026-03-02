# -*- coding: utf-8 -*-
"""
机器故障动态调度模块 (Machine Failure Dynamic Scheduling Module)

本模块基于L2D框架扩展，专门处理炼钢连铸生产过程中的机器故障动态调度问题。

主要组件:
    - FailureSituation: 机器故障工况管理类
    - FailureEnv: 支持故障处理的调度环境
    - train_failure: 训练机器故障处理策略
    - test_failure: 测试和评估模型
    - failure_main: 完整的故障调度流程演示
    - utils: 工具函数集合

快速开始:
    ```python
    from machine_failure import FailureScheduler, MachineFailure
    
    # 创建调度器
    scheduler = FailureScheduler(n_j=10, n_m=5, n_p=[2]*5)
    
    # 运行故障调度流程
    result = scheduler.run_complete_workflow(
        failure_time=100,
        failure_stage=1,
        failure_machine=0,
        repair_duration=50
    )
    ```

详细文档请参考 README.md
"""

__version__ = '1.0.0'
__author__ = 'Based on L2D Framework'

# 导入主要类和函数
from .FailureSituation import (
    MachineFailure,
    FailureSituation,
    FailureGenerator
)

from .FailureEnv import (
    FailureEnv,
    FailureEnvFactory
)

from .failure_main import (
    FailureScheduler,
    Solution
)

from .utils import (
    generate_instance,
    generate_steel_instance,
    generate_batch_instances,
    calculate_metrics,
    aggregate_metrics,
    plot_gantt_chart,
    plot_comparison,
    save_solution,
    load_solution,
    save_results_json,
    load_results_json,
    print_schedule_summary,
    format_time,
    get_timestamp
)

__all__ = [
    # 故障类
    'MachineFailure',
    'FailureSituation', 
    'FailureGenerator',
    
    # 环境类
    'FailureEnv',
    'FailureEnvFactory',
    
    # 调度器
    'FailureScheduler',
    'Solution',
    
    # 工具函数
    'generate_instance',
    'generate_steel_instance',
    'generate_batch_instances',
    'calculate_metrics',
    'aggregate_metrics',
    'plot_gantt_chart',
    'plot_comparison',
    'save_solution',
    'load_solution',
    'save_results_json',
    'load_results_json',
    'print_schedule_summary',
    'format_time',
    'get_timestamp',
]
