"""Load the trained baseline and predict answers for a single image."""

import torch

from .data import encode
from .model import VQAModel, load_image_encoder


class Predictor:
    def __init__(self, checkpoint_path, cache_dir):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.vocab = checkpoint["vocab"]
        self.answers = checkpoint["answers"]
        self.model = VQAModel(len(self.vocab) + 2, len(self.answers))
        self.model.load_state_dict(checkpoint["weights"])
        self.model.to(self.device).eval()
        torch.hub.set_dir(str(cache_dir))
        self.cnn, self.preprocess = load_image_encoder(self.device)

    @torch.inference_mode()
    def predict(self, image, question):
        if not question.strip():
            raise ValueError("Enter a question about the image.")
        ids, length = encode(question, self.vocab)
        pixels = self.preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
        words = torch.tensor([ids], device=self.device)
        lengths = torch.tensor([length], device=self.device)
        scores = self.model(self.cnn(pixels), words, lengths)
        return self.answers[scores.argmax(dim=1).item()]
