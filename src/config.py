import logging
import sys
import warnings
import os
import shutil
from multiprocessing import cpu_count

# =============================================================================
# 1. Configuration & Constants
# =============================================================================
warnings.filterwarnings("ignore")

# Suppress FEniCS/FFC/UFL Internal Logging
logging.getLogger("FFC").setLevel(logging.WARNING)
logging.getLogger("UFL").setLevel(logging.WARNING)
logging.getLogger("UFL_LEGACY").setLevel(logging.WARNING)
logging.getLogger("dijitso").setLevel(logging.WARNING)
logging.getLogger("dolfin").setLevel(logging.WARNING)

try:
    import dolfin as df

    df.set_log_level(df.LogLevel.ERROR)
    df.parameters["form_compiler"]["optimize"] = True
    df.parameters["form_compiler"]["cpp_optimize"] = True
    df.parameters["form_compiler"]["log_level"] = 40
except ImportError:
    pass

"""Project-wide logging / FEniCS settings.

All *numerical* parameters (mesh, blocks, sampling, ROM sizes, etc.)
should be set in YAML via :mod:`src.config_loader`.
"""

# (kept only as a fallback; prefer YAML)
DEFAULT_N_WORKERS = max(1, int(cpu_count() * 0.8))


# =============================================================================
# 2. Project Setup Helpers (New!)
# =============================================================================
def setup_experiment_env(exp_id):
    """
    1. 创建 results/exp_id 文件夹
    2. 配置 Logger 同时输出到 控制台 和 experiment.log
    """
    # 1. Create Directory
    base_dir = "results"
    exp_dir = os.path.join(base_dir, exp_id)
    if os.path.exists(exp_dir):
        # 备份旧的（可选），这里选择直接覆盖或继续写入
        pass
    else:
        os.makedirs(exp_dir, exist_ok=True)

    # 2. Setup Logger
    logger = logging.getLogger("Experiment")
    logger.setLevel(logging.INFO)
    logger.handlers = []  # Clear existing handlers

    # Handler 1: File (results/exp_id/experiment.log)
    fh = logging.FileHandler(os.path.join(exp_dir, "experiment.log"), mode='w', encoding='utf-8')
    fh.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))

    # Handler 2: Console (Stdout)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter('%(message)s'))  # 控制台只显示消息，保持清爽

    logger.addHandler(fh)
    logger.addHandler(ch)

    return logger, exp_dir