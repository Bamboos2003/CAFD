from contextlib import contextmanager

import torch


class EMATeacher:
    def __init__(self, model, decay: float = 0.999):
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        if not self.shadow:
            raise ValueError("EMA requires trainable parameters")

    def update(self, model):
        parameters = dict(model.named_parameters())
        with torch.no_grad():
            for name, value in self.shadow.items():
                value.mul_(self.decay).add_(
                    parameters[name].detach(), alpha=1.0 - self.decay
                )
        self.num_updates += 1

    @contextmanager
    def apply(self, model):
        parameters = dict(model.named_parameters())
        current = {
            name: parameters[name].detach().clone() for name in self.shadow
        }
        with torch.no_grad():
            for name, value in self.shadow.items():
                parameters[name].copy_(value)
        try:
            yield
        finally:
            with torch.no_grad():
                for name, value in current.items():
                    parameters[name].copy_(value)

    def state_dict(self):
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow": {
                name: value.detach().cpu().clone()
                for name, value in self.shadow.items()
            },
        }

    def load_state_dict(self, state_dict, model):
        parameters = dict(model.named_parameters())
        if set(state_dict["shadow"]) != set(self.shadow):
            raise RuntimeError("EMA parameter names do not match the current model")
        self.decay = float(state_dict["decay"])
        self.num_updates = int(state_dict["num_updates"])
        self.shadow = {
            name: value.to(
                device=parameters[name].device,
                dtype=parameters[name].dtype,
            ).clone()
            for name, value in state_dict["shadow"].items()
        }

