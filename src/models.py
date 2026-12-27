import torch.nn as nn
from torchvision import models


def _head(in_features, num_classes):
    return nn.Sequential(nn.Dropout(0.3), nn.Linear(in_features, num_classes))


def build_resnet50(num_classes, pretrained=True):
    weights = models.ResNet50_Weights.DEFAULT if pretrained else None
    model = models.resnet50(weights=weights)
    model.fc = _head(model.fc.in_features, num_classes)
    return model


def build_efficientnet_b0(num_classes, pretrained=True):
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    model.classifier = _head(model.classifier[1].in_features, num_classes)
    return model


def build_densenet121(num_classes, pretrained=True):
    weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
    model = models.densenet121(weights=weights)
    model.classifier = _head(model.classifier.in_features, num_classes)
    return model


def build_simple_cnn(num_classes, pretrained=False):
    """Baseline trained from scratch (pretrained is ignored)."""
    layers, c_in = [], 3
    for c_out in (32, 64, 128, 256):
        layers += [nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out),
                   nn.ReLU(), nn.MaxPool2d(2)]
        c_in = c_out
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         _head(c_in, num_classes))


BUILDERS = {
    "resnet50": build_resnet50,
    "efficientnet_b0": build_efficientnet_b0,
    "densenet121": build_densenet121,
    "simple_cnn": build_simple_cnn,
}


def build_model(name, num_classes, pretrained=True):
    return BUILDERS[name](num_classes, pretrained=pretrained)