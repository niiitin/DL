"""Frozen pretrained image encoder and trainable question/fusion model."""

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from PIL import Image

from .data import encode


def load_image_encoder(device):
    weights = ResNet18_Weights.DEFAULT
    preprocess = weights.transforms()
    cnn = resnet18(weights=weights)
    cnn.fc = nn.Identity()
    return cnn.to(device).eval(), preprocess

@torch.no_grad()
def extract_features(archive, members, image_ids, device, batch_size=32):
    cnn, preprocess = load_image_encoder(device)

    ids = sorted(image_ids)
    features = {}
    for offset in range(0, len(ids), batch_size):
        batch_ids = ids[offset:offset + batch_size]
        images = []
        for image_id in batch_ids:
            with archive.open(members[image_id]) as stream, Image.open(stream) as image:
                images.append(preprocess(image.convert("RGB")))
        vectors = cnn(torch.stack(images).to(device)).cpu()
        features.update(zip(batch_ids, vectors, strict=True))
    return features


class VQAModel(nn.Module):
    def __init__(self, vocab_size, classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 128, padding_idx=0)
        self.lstm = nn.LSTM(128, 128, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(512 + 128, 256), nn.ReLU(), nn.Dropout(0.25),
            nn.Linear(256, classes),
        )

    def forward(self, images, questions, lengths):
        states, _ = self.lstm(self.embedding(questions))
        # Read the state at the final real word, before any padding.
        rows = torch.arange(states.size(0), device=states.device)
        text = states[rows, lengths - 1]
        return self.classifier(torch.cat((images, text), dim=1))


def make_loader(examples, features, vocab, answers, shuffle=False, batch_size=256):
    answer_ids = {label: i for i, label in enumerate(answers)}
    questions, lengths = zip(*(encode(e.question, vocab) for e in examples))
    dataset = torch.utils.data.TensorDataset(
        torch.stack([features[e.image_id] for e in examples]),
        torch.tensor(questions),
        torch.tensor(lengths),
        torch.tensor([answer_ids.get(e.answer, -1) for e in examples]),
    )
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    indices = []
    for images, questions, lengths, _ in loader:
        logits = model(images.to(device), questions.to(device), lengths.to(device))
        indices.extend(logits.argmax(dim=1).tolist())
    return indices

