# RSVQA-LR baseline

Group 20 · Q20 · Individual project

## Run on Colab

1. Zip `RSVQA_LR.ipynb` and the `vqa/` folder at the archive root. Name the archive `rsvqa-lr.zip`.
2. Open the notebook in Colab and select **Runtime → Change runtime type → GPU**.
3. Upload the ZIP through Colab's Files sidebar, then add and run a setup cell above the existing cells.

   ```python
   !unzip -o /content/rsvqa-lr.zip -d /content/rsvqa-lr
   %cd /content/rsvqa-lr
   ```

4. Run the remaining cells in order. Expect the device, a split-size table, 12 lines of training progress, a test accuracy table and a gallery. Download the executed notebook and the `outputs/` folder before closing Colab.

## Run locally on Windows

From PowerShell in the project folder, run these commands. The CUDA wheel index is for compatible NVIDIA GPUs.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m notebook RSVQA_LR.ipynb
```

## Files

- `RSVQA_LR.ipynb` contains the walkthrough, training and evaluation.
- `vqa/data.py` reads the official splits and prepares questions and answers.
- `vqa/model.py` contains the encoders and classifier.
- `outputs/` contains the report, gallery, results, predictions and checkpoint after execution. Keep the report and gallery together.

[Official dataset](https://doi.org/10.5281/zenodo.6344334) · [RSVQA paper](https://arxiv.org/abs/2003.07333)

The official archive stores its RGB tiles as TIFF files. Pillow reads the RGB pixels directly. The project does not use geospatial metadata or geospatial libraries.

## Presentation demo

Run **7. Interactive presentation demo** in the notebook. Click **Predict answer** to try the built-in test tile, or upload a satellite image and type a question. In a fresh Colab runtime, run the training section or upload the previously saved checkpoint to `outputs/baseline.pt` inside the project folder. If Colab cannot import `ipywidgets`, run `%pip install "ipywidgets>=8,<9"` in a setup cell.
