import argparse
from src.utils.config import load_config
from src.utils.logger import setup_logger
from src.utils.registry import SOLVERS, DATASETS, DATALOADERS, MODELS
# 导入包以触发注册（注册逻辑放在各自 __init__.py）
import src.solvers
import src.datasets
import src.models

def main():
    # 从命令行获取配置
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/pretrain_rpa.yaml')
    parser.add_argument('--mode', type=str, default='train_test', choices=['train', 'test', 'train_test'])
    args = parser.parse_args()

    # 1. 加载配置文件，设置日志
    cfg = load_config(args.config)
    logger = setup_logger(cfg.work_dir) # 初始化一次
    logger.info(f"Config loaded from {args.config}")

    # 2. 配置数据集
    # 这里假设 build_dataloader 封装了 Dataset 实例化和 DataLoader 包装
    # 实际项目中可能写在 Builder 里
    logger.info("Building dataloaders")
    dataloaders = DATALOADERS.build(
        cfg.data,
    )
    # dataloaders = {
    #     'train': ..., 
    #     'val': ...,
    #     'test': ...
    # }

    # 3. 配置模型
    # model_cfg 中包含 backbone 和 head 的定义
    logger.info(f"Building model: {cfg.model.backbone.type}")
    # model = MODELS.build(cfg.model) # 这里需要在 model 内部处理 backbone+head 的组装
    model = src.models.build_model(cfg)

    # 4. 配置求解器
    # 关键点：直接把 logger 传进去
    logger.info(f"Building solver: {cfg.solver.type}")
    solver = SOLVERS.build(
        cfg.solver, 
        cfg=cfg, 
        model=model, 
        dataloaders=dataloaders, 
        logger=logger
    )

    # 5. 执行
    if 'train' in args.mode:
        solver.train()
    
    if 'test' in args.mode:
        # 如果刚跑完 train，solver 内部已经记录了 best_model_path
        # 如果是纯 test 模式，solver 会去读 cfg 中的 test_weights
        solver.test()

if __name__ == '__main__':
    main()