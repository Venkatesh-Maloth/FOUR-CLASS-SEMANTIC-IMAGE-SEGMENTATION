# Semantic Image Segmentation Using Deep Learning

A deep learning project that performs **pixel-level semantic image segmentation** to identify four object categories: **Person, Car, Chair and Clock**, alongside the background class.

The project compares U-Net and DeepLabV3-ResNet50 architectures using PyTorch and evaluates their performance on a combined subset of the ADE20K and COCO datasets.

## Project Overview

The objective is to develop and evaluate deep learning models capable of assigning a semantic class to every pixel in an image.

The project explores three experimental configurations:

1. **U-Net with Cross-Entropy Loss** – baseline segmentation model.
2. **U-Net with Weighted Cross-Entropy and Dice Loss** – designed to address class imbalance.
3. **DeepLabV3-ResNet50 with Weighted Cross-Entropy and Dice Loss** – an advanced segmentation architecture using a pretrained ResNet-50 backbone.

## Dataset

- **Total images:** 700
- **Original annotation categories:** 24
- **Target classes:** Person, Car, Chair and Clock
- **Output classes:** 5, including background
- **Data sources:** ADE20K and COCO subset

### Target Classes

| Class | Description |
|---|---|
| 0 | Background |
| 1 | Person |
| 2 | Car |
| 3 | Chair |
| 4 | Clock |

The dataset is divided into training, validation and testing subsets using a stratified approach.

## Models and Experiments

| Experiment | Architecture | Loss Function |
|---|---|---|
| 1 | U-Net | Cross-Entropy |
| 2 | U-Net | Weighted Cross-Entropy + Dice |
| 3 | DeepLabV3-ResNet50 | Weighted Cross-Entropy + Dice |

## Results

The following results were obtained on the held-out test set from the original notebook experiment.

| Model | Foreground mIoU | Foreground Dice | Pixel Accuracy |
|---|---:|---:|---:|
| U-Net – Cross-Entropy | 0.0273 | 0.0493 | 88.73% |
| U-Net – Weighted CE + Dice | 0.1044 | 0.1683 | 80.21% |
| DeepLabV3-ResNet50 – Weighted CE + Dice | **0.4109** | **0.5482** | **95.77%** |

DeepLabV3-ResNet50 achieved the strongest overall segmentation performance among the three experiments.

### DeepLabV3-ResNet50: Per-Class IoU

| Class | IoU |
|---|---:|
| Person | 74.39% |
| Car | 47.88% |
| Chair | 24.78% |
| Clock | 17.31% |

The results show stronger performance on frequently represented classes, while the relatively limited number of clock annotations presents a greater segmentation challenge.

## Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Google Colab
- Deep Learning and Computer Vision

## Repository Structure

```text
semantic-image-segmentation/
│
├── Four_Class_Semantic_Segmentation_Colab.ipynb
├── README.md
│
├── dataset/
│   └── Combined ADE20K and COCO subset
│
├── gemini_images/
│   └── Generated images for additional evaluation
│
└── results/
    ├── Model checkpoints
    ├── Training history
    ├── Confusion matrices
    └── Segmentation predictions
```

*The directory structure above is a suggested organisation for the repository.*

## How to Run

1. Clone or download this repository.
2. Open the Jupyter Notebook in Google Colab.
3. Upload or mount the dataset and generated images.
4. Check the dataset paths and configuration settings.
5. Run the notebook cells in sequence to preprocess the data, train the models and evaluate their performance.
6. Review the training curves, confusion matrices and segmentation predictions.

**Note:** The dataset and model checkpoints may need to be downloaded or uploaded separately if they are not included in the repository.

## Additional Evaluation

The project also investigates model performance on AI-generated images created using Google Gemini.

The generated images include different perspectives, unusual object placements and artistic styles. This provides an additional qualitative assessment of how the trained models respond to images that differ from the original dataset.

## Key Findings

- Weighted loss functions improved the U-Net baseline's foreground segmentation performance.
- DeepLabV3-ResNet50 achieved the best overall results.
- Person segmentation performed better than the other target classes.
- Class imbalance and limited clock annotations affected performance.
- AI-generated images provided an additional way to examine model generalisation.

## Limitations

- The dataset contains a relatively small number of images.
- The target classes are imbalanced.
- Small objects, particularly clocks, are more difficult to segment.
- Performance on AI-generated images may differ from performance on the original dataset.
- Pretrained model weights may introduce prior exposure to overlapping visual categories.

---

*This project was completed as part of an academic investigation into deep learning-based semantic image segmentation.*
