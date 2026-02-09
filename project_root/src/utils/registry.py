# src/utils/registry.py

class Registry:
    def __init__(self, name):
        self._name = name
        self._module_dict = dict()

    def register_module(self):
        def _register(cls):
            name = cls.__name__
            if name in self._module_dict:
                raise KeyError(f"{name} is already registered in {self._name}")
            self._module_dict[name] = cls
            return cls
        return _register

    def get(self, key):
        return self._module_dict.get(key)

# 预定义各个组件的注册表
MODELS = Registry("models")
SOLVERS = Registry("solvers")
DATASETS = Registry("datasets")