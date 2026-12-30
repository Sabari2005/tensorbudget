from .common import BudgetError, choice, expect_keys, mapping, number

PARAMETERS = ("w1", "b1", "w2", "b2")
DEFAULT = {"kind": "sgd", "momentum": 0.0}


def normalize(raw):
    raw = mapping(raw, "task.optimizer")
    kind = choice(raw.get("kind"), ("sgd", "adamw"), "optimizer.kind")
    if kind == "sgd":
        expect_keys(raw, {"kind"}, {"kind", "momentum"}, "optimizer")
        return {"kind": kind, "momentum": number(raw.get("momentum", 0.0), "momentum", 0, 0.999999999)}
    expect_keys(raw, {"kind"}, {"kind", "beta1", "beta2", "epsilon", "weight_decay"}, "optimizer")
    return {"kind": kind,
            "beta1": number(raw.get("beta1", 0.9), "beta1", 0, 0.999999999),
            "beta2": number(raw.get("beta2", 0.999), "beta2", 0, 0.999999999),
            "epsilon": number(raw.get("epsilon", 1e-8), "epsilon", 1e-15, 1),
            "weight_decay": number(raw.get("weight_decay", 0.01), "weight_decay", 0, 100)}


def config(task):
    return task.get("optimizer", DEFAULT)


def slots(settings):
    if settings["kind"] == "adamw":
        return ("exp_avg", "exp_avg_sq")
    return ("momentum_buffer",) if settings["momentum"] else ()


def state_layout(settings):
    return {f"{slot}_{name}": (slot, i) for slot in slots(settings) for i, name in enumerate(PARAMETERS)}


def validate_state(np, settings, params, state):
    layout = state_layout(settings)
    if set(state) != set(layout):
        raise BudgetError("checkpoint optimizer state names do not match")
    for key, (slot, i) in layout.items():
        value = state[key]
        if value.shape != params[i].shape or value.dtype != params[i].dtype or not np.isfinite(value).all():
            raise BudgetError("invalid optimizer state shape, dtype or values")
        if slot == "exp_avg_sq" and (value < 0).any():
            raise BudgetError("negative optimizer second moment")


def numpy_step(np, params, grads, state, settings, lr, step):
    for name, param, grad in zip(PARAMETERS, params, grads):
        if settings["kind"] == "sgd":
            momentum = settings["momentum"]
            if momentum:
                key = f"momentum_buffer_{name}"
                if key not in state:
                    state[key] = grad.copy()
                else:
                    state[key] *= momentum
                    state[key] += grad
                grad = state[key]
            param -= lr * grad
        else:
            first = state.setdefault(f"exp_avg_{name}", np.zeros_like(param)) if step == 1 else state[f"exp_avg_{name}"]
            second = state.setdefault(f"exp_avg_sq_{name}", np.zeros_like(param)) if step == 1 else state[f"exp_avg_sq_{name}"]
            b1, b2 = settings["beta1"], settings["beta2"]
            first *= b1
            first += (1-b1)*grad
            second *= b2
            second += (1-b2)*grad*grad
            param *= 1-lr*settings["weight_decay"]
            param -= (lr/(1-b1**step))*first/(np.sqrt(second)/((1-b2**step)**0.5)+settings["epsilon"])
    if not all(np.isfinite(value).all() for value in state.values()):
        raise BudgetError("non-finite optimizer state")


def torch_optimizer(torch, parameters, settings, lr, state, updates):
    if settings["kind"] == "sgd":
        opt = torch.optim.SGD(parameters, lr=lr, momentum=settings["momentum"], foreach=False)
    else:
        opt = torch.optim.AdamW(parameters, lr=lr, betas=(settings["beta1"], settings["beta2"]),
                                eps=settings["epsilon"], weight_decay=settings["weight_decay"], foreach=False, fused=False)
    if updates:
        for key, (slot, i) in state_layout(settings).items():
            opt.state[parameters[i]][slot] = torch.from_numpy(state[key]).to(parameters[i].device)
        if settings["kind"] == "adamw":
            for param in parameters:
                opt.state[param]["step"] = torch.tensor(float(updates), dtype=torch.float32)
    return opt


def torch_state(optimizer, parameters, settings):
    return {key: optimizer.state[parameters[i]][slot].detach().cpu().numpy()
            for key, (slot, i) in state_layout(settings).items()}
