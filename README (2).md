# Acute lymphoblastic leukemia classification

Four subtypes of acute lymphoblastic leukemia sorted from blood smear images with transfer learning on EfficientNetB0, plus a small Streamlit demo that classifies an uploaded image.

## The data

Kaggle's [Multi Cancer dataset](https://www.kaggle.com/datasets/obulisainaren/multi-cancer). The leukemia part has 20,000 images in four folders: `all_benign`, `all_early`, `all_pre` and `all_pro`. The notebook walks the folders into a dataframe, then splits it 70/15/15, stratified on the label with `random_state=42`: 14,000 training, 3,000 validation, 3,000 test images. Images are read at 224x224 in RGB through `flow_from_dataframe`.

## The model

EfficientNetB0 with ImageNet weights and `include_top=False`, then Flatten, Dense 256 with relu, Dropout 0.25, Dense 64 with relu, and a Dense 4 softmax. Adamax at a learning rate of 0.001, categorical cross-entropy, batch size 64, up to 100 epochs with EarlyStopping on `val_loss` (patience 5, best weights restored).

## Results

The notebook reports train, validation and test accuracy of 1.0000, and a classification report with precision, recall and f1 of 1.00 for all four classes on the 3,000 test images. The confusion matrix and the report are both in the notebook.

## Read that 100% with suspicion

The Multi Cancer dataset is assembled from public image collections, and the same source images show up in more than one of its folders. A model that scores perfectly on 3,000 images it never trained on has very likely met near copies of them. I left the number as the notebook produced it instead of tuning anything to make it look better.

What this repo is worth looking at for is the pipeline end to end: folder walk, stratified split, generators, transfer learning, early stopping, confusion matrix, classification report, saved model. A number I would trust for this problem needs a split that keeps every patient, and every source image, on one side only.

## Running it

```bash
pip install -r requirements.txt
```

1. Download the Multi Cancer dataset from Kaggle and set `data_dir` in the second cell to its `Multi Cancer/Multi Cancer` folder.
2. Run the notebook. The last cell saves the trained model as `Acute Lymphoblastic Leukemia classification.pkl` next to the notebook.
3. For the demo, with that file in place:

```bash
streamlit run main.py
```

The demo expects the `.pkl` beside it and will not start without it, since the trained weights are not committed here.

## Files

- `acute-lymphoblastic-leukemia-classification (1).ipynb`: data preparation, training, evaluation
- `main.py`: Streamlit app, upload an image and get one of the four subtypes
- `requirements.txt`
