"""resnet18 from jax-resnet"""

from typing import cast

import torchvision
from jax_resnet import Sequential, pretrained_resnet, slice_variables


def load():
    net = torchvision.models.resnet18(weights="IMAGENET1K_V1")
    # pass the state dict ourselves
    model_cls, variables = pretrained_resnet(18, net.state_dict())
    model = cast(Sequential, model_cls())
    body = Sequential(model.layers[:10]) # keep stem through layer4
    return body, slice_variables(variables, 0, 10)
