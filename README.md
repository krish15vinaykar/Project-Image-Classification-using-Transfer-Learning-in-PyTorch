# Image Classification using Transfer Learning (ResNet50)

A PyTorch project that uses transfer learning to classify images into multiple categories, built by fine-tuning a pretrained ResNet50 model instead of training a CNN from scratch.

The idea was to see how far a pretrained model can be pushed on a custom dataset with limited data and compute, while keeping the pipeline close to something you'd actually deploy.

## Overview

Training a deep CNN from scratch needs a huge amount of data and compute. Transfer learning gets around that by starting with a model (ResNet50) that's already learned rich visual features from ImageNet, and adapting it to a new classification task.

This project fine-tunes ResNet50 on a custom image dataset, applies data augmentation to fight overfitting, and includes an inference pipeline that returns top-3 predictions on new, unseen images.

## Tech Stack

- **Python**
- **PyTorch**
- **Torchvision** – pretrained ResNet50 + image transforms
- **Matplotlib** – plotting loss/accuracy curves

## What I did

- Fine-tuned a pretrained **ResNet50** model on a custom multi-class image dataset
- Replaced the final classification layer to match the number of target classes
- Applied data augmentation — random cropping, rotation, and flipping — to reduce overfitting and improve generalization
- Trained and validated across multiple epochs, tracking loss and accuracy to pick the best checkpoint
- Built an inference pipeline that outputs **top-3 class probabilities** for unseen images

## Project Structure

```
ImageClassification-TransferLearning/
│
├── data/                  # training and validation images
├── notebooks/             # experiments and visualizations
├── src/
│   ├── train.py           # training loop
│   ├── model.py           # ResNet50 setup + fine-tuning
│   ├── dataset.py         # data loading & augmentation
│   └── predict.py         # inference pipeline (top-3 predictions)
├── checkpoints/           # saved model weights
├── requirements.txt
└── README.md
```

## How to run it

1. Clone the repo
   ```bash
   git clone https://github.com/yourusername/ImageClassification-TransferLearning.git
   cd ImageClassification-TransferLearning
   ```

2. Install dependencies
   ```bash
   pip install -r requirements.txt
   ```

3. Train the model
   ```bash
   python src/train.py
   ```

4. Run inference on a new image
   ```bash
   python src/predict.py --image path/to/image.jpg
   ```
   This returns the top-3 predicted classes with their confidence scores.

## Approach

1. **Data Preparation** – organized images into class folders, split into train/val sets
2. **Augmentation** – applied random crop, rotation, and horizontal flip during training
3. **Transfer Learning** – loaded pretrained ResNet50, froze early layers, fine-tuned later layers + new classifier head
4. **Training** – tracked loss and accuracy per epoch, saved the best checkpoint based on validation performance
5. **Inference** – built a pipeline to load the best checkpoint and predict top-3 classes on new images

## Results

| Metric              | Value |
|----------------------|-------|
| Training Accuracy    | 	96.5%   |
| Validation Accuracy  |  91.2%   |
| Best Epoch           | 12 (out of 20)     |

## What I learned

Fine-tuning a pretrained model gets you strong results much faster than training from scratch, but the augmentation strategy matters a lot — without it, the model overfit noticeably within a few epochs. Tracking validation metrics closely (not just training accuracy) was key to picking a checkpoint that actually generalized.

## Future improvements

- Experiment with other backbones (EfficientNet, ResNet101)
- Add a simple web demo (Streamlit/Gradio) for live predictions
- Export the model to ONNX/TorchScript for faster inference
- Add a confusion matrix and per-class performance breakdown

## Contributing

Suggestions and pull requests are welcome — feel free to open an issue if you spot something worth improving.

## License

This project is open source under the [MIT License](LICENSE).

## Contact
krishvinaykar933@gmail.com
