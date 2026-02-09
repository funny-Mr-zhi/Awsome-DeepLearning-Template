# src/solvers/__init__.py
from src.utils.registry import SOLVERS

from . import pretrain_solver
from . import finetune_solver

def build_solvers(cfg):
    solver_cfg = cfg['solver']

    return SOLVERS.get(solver_cfg['type'])