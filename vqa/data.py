"""Read the official RSVQA-LR split files and encode questions."""

import json
import re
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

BASE_URL = "https://zenodo.org/api/records/6344334/files"
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Example:
    image_id: int
    question: str
    kind: str
    answer: str


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    names = [f"LR_split_{s}_{k}.json" for s in SPLITS
             for k in ("questions", "answers", "images")]
    for name in [*names, "Images_LR.zip"]:
        path = root / name
        if not path.exists():
            partial = path.with_suffix(".part")
            with urlopen(f"{BASE_URL}/{name}/content", timeout=90) as response:
                with partial.open("wb") as target:
                    shutil.copyfileobj(response, target)
            partial.replace(path)
    return root / "Images_LR.zip"


def read_split(root, split):
    def load(kind):
        path = root / f"LR_split_{split}_{kind}.json"
        return json.loads(path.read_text(encoding="utf-8"))[kind]

    answers = {a["id"]: a["answer"] for a in load("answers") if a.get("active", True)}
    image_ids = {i["id"] for i in load("images")}
    examples = []
    for question in load("questions"):
        if not question.get("active", True):
            continue
        image_id = question["img_id"]
        if image_id not in image_ids:
            raise ValueError(f"Unknown image {image_id} in {split}")
        labels = {str(answers[i]).strip().lower() for i in question["answers_ids"]}
        if len(labels) != 1:
            raise ValueError(f"Expected one answer for question {question['id']}")
        examples.append(Example(image_id, question["question"],
                                question["type"], normalize_answer(labels.pop(), question["type"])))
    return examples


def normalize_answer(answer, kind):
    if kind != "count":
        return answer
    count = int(answer)
    for upper, label in ((0, "0"), (10, "1–10"), (100, "11–100"), (1000, "101–1000")):
        if count <= upper:
            return label
    return ">1000"


def image_members(archive):
    members = {}
    for name in archive.namelist():
        path = Path(name)
        if path.suffix.lower() in {".tif", ".tiff", ".png", ".jpg", ".jpeg"} and path.stem.isdecimal():
            image_id = int(path.stem)
            if image_id in members:
                raise ValueError(f"Duplicate image {image_id} in archive")
            members[image_id] = name
    return members


def tokens(question):
    return re.findall(r"[a-z0-9]+", question.lower())


def make_vocab(examples):
    words = sorted({word for e in examples for word in tokens(e.question)})
    return {word: i for i, word in enumerate(words, start=2)}


def encode(question, vocab, width=32):
    ids = [vocab.get(word, 1) for word in tokens(question)[:width]] or [1]
    return ids + [0] * (width - len(ids)), len(ids)


def frequent_answers(examples, top_k=9):
    return [answer for answer, _ in Counter(e.answer for e in examples).most_common(top_k)]



