"""The three CIFAR-10 objectives on the common affine classifier."""
import resnet_cifar


def create_model(method, depth):
    if method not in {"ce", "ln", "sln"}:
        raise ValueError(method)
    return getattr(resnet_cifar, f"resnet{depth}")(use_sln=False)


def normalize(raw, config):
    scores = raw.float()
    if config["method"] == "ce":
        return scores
    norm = scores.norm(dim=1, keepdim=True)
    return scores / (config["tau"] * (norm + 1e-8).pow(config["gamma"]))


def inference_logits(model, inputs, config):
    return normalize(model(inputs), config)


def train_logits(model, inputs, labels, config, step):
    raw = model(inputs)
    return normalize(raw, config), raw


def angular_lambda(method, step):
    # This field in the reused trainer applies only to angular-margin losses.
    return 0.0
