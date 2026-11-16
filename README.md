# CA04 Pedestrian Segmentation

A compact PyTorch U-Net for binary pedestrian segmentation on Penn-FudanPed.
The saved epoch-39 checkpoint gives a mean Dice of 0.683884 on 17 held-out images.

See [the PDF report](CA04_Report.pdf) for the method, curves and segmentation examples.

Download [the complete project archive](CA04_GitHub.zip) and extract it to reproduce the experiment. The archive includes the directory structure, checkpoint, exact split, curves and prediction images.

## Reproduce

Install PyTorch, NumPy, Pillow and Matplotlib. Download [Penn-FudanPed](https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip) and extract it under `data/`, so that `data/PennFudanPed/PNGImages` and `data/PennFudanPed/PedMasks` exist. The exact split is in `data/splits.json`.

- `python 06_predict.py` evaluates the saved model on the test split.
- `python 07_finish_evaluation.py` evaluates the training split and the bundled [external image](https://github.com/ultralytics/yolov5/blob/master/data/images/zidane.jpg).
- `python 05_train.py --epochs 40` retrains the model and updates the checkpoint and training curves.
