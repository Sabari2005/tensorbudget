import numpy as np


class MatrixRegression:
    name = "matrix-regression"
    version = "1.0"

    def estimate(self, config, candidate):
        rows, columns = config["rows"], config["columns"]
        batch = candidate["batch"]
        return 80*1024**2 + 8*(rows*columns+rows+batch*columns+batch+columns*4)

    def execute(self, config, candidate, *, probe):
        rng = np.random.default_rng(config["seed"])
        x = rng.normal(size=(config["rows"], config["columns"]))
        y = x @ rng.normal(size=config["columns"])
        weights = np.zeros(config["columns"])
        batches = min(config["steps"], 2) if probe else config["steps"]
        for _ in range(batches):
            index = rng.choice(len(x), candidate["batch"], replace=False)
            features = x[index]
            error = features @ weights - y[index]
            weights -= config["learning_rate"] * (features.T @ error)/len(index)
        residual = x @ weights-y
        return {"updates": batches, "mean_squared_error": float(np.mean(residual**2))}


def factory():
    return MatrixRegression()
