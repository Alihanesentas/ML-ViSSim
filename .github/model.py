# Your model from the Playground, trained on all 300 rows.
import pandas as pd
import torch

WEIGHTS = {"a": 2.0573, "b": 0.3076, "c": 1.99593, "d": 0.51427}

class Model(torch.nn.Module):
    def __init__(self, a, b, c, d):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor([a, b, c, d], dtype=torch.float64))

    def forward(self, x):
        a, b, c, d = self.w
        return a * torch.exp(-b * x) * torch.sin(c * x + d)

def cost(model, x, y):
    return ((model(x) - y) ** 2).mean()

def train(x, y):
    model = Model(a=1, b=0.1, c=1.7, d=0)
    lbfgs = torch.optim.LBFGS(model.parameters(), max_iter=100, line_search_fn="strong_wolfe")
    def closure():
        lbfgs.zero_grad()
        now = cost(model, x, y)
        now.backward()
        return now
    lbfgs.step(closure)
    return model

# The same 20 splits as on the page. This prints 0.1195, as the page says.
rows = pd.read_csv("rows.csv")
x, y = torch.tensor(rows.x), torch.tensor(rows.y)
errors = []
for k in range(20):
    held = torch.tensor(rows[f"round_{k // 5}"] == k % 5)
    errors.append(cost(train(x[~held], y[~held]), x[held], y[held]) ** 0.5)
print(round(float(sum(errors) / 20), 4))