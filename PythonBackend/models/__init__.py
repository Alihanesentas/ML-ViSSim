from models.base_model import BaseModel
from models.linear_regression import LinearRegression
from registry import Registry

MODELS: Registry[BaseModel] = Registry("model")
MODELS.register(LinearRegression())

__all__ = ["MODELS", "BaseModel", "LinearRegression"]
