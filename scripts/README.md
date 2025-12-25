# LSTM Rainfall–Runoff Modeling Tutorial (Minimal Implementation in 200 Lines with CAMELS)

This tutorial demonstrates how to build a rainfall–runoff model using an **LSTM neural network** with only **200 lines of code and minimal dependencies**, utilizing the **CAMELS dataset** and achieving an NSE score of **0.74** on the Daymet forcing dataset.

The tutorial covers data loading, normalization, model construction, training, testing, and result denormalization.

---

## ⚙️ Environment Setup

### Python Version

**Python ≥ 3.9** recommended (3.12 preferred).

### Dependencies

Create and activate a conda environment, then install the required packages:

```bash
conda create -n rainflow-env python=3.12 -y
conda activate rainflow-env

pip install numpy pandas xarray tqdm netCDF4

# Install PyTorch: https://pytorch.org/get-started/locally/
pip install torch
```

---

## 📂 Data Preparation

1. Run the following scripts under `examples/data_preparation`:  
   - `01.download_camels.py`  
   - `02.prepare_camels.py`

   (https://zenodo.org/records/17087240)

2. Save the processed dataset as: `./data/CAMELS_processed/CAMELS.nc`.

The script reads this file by default and uses a built-in list of **531 basins**.

---

## ⚡ Quick Start

Activate your environment and run:

```bash
python tutorial_rainfall_runoff_LSTM.py
```

The script automatically detects and utilizes a GPU (if available). After training, the median NSE score (`median_NSE`) for the test set will be displayed in the console.

---

## 📈 Results

- An NSE score of **0.743** was achieved using an NVIDIA A100 GPU in approximately 1.6 hours.
- An NSE score of **0.749** was achieved using an NVIDIA RTX 3090 GPU in approximately 2.9 hours.

---

## 🛠️ Core Workflow

### 1. Data Loading and Processing

* Use `Preprocessor` to load CAMELS data, then split and normalize it according to predefined training and testing periods.
* Dynamic variables include precipitation, radiation, temperature, and humidity. The target variable is runoff.
* Static basin attributes are also included as model inputs.

### 2. Sliding Window Sample Generation

* Input sequence length: `seq_len=365` days; prediction length: `pred_len=1` day.
* Consistent normalization and denormalization strategies are maintained between training and testing phases.

### 3. Model Architecture

* A single-layer `LSTM(hidden_size=256)` with dropout (`0.4`) and a linear regression head.
* Static attributes are repeated temporally and concatenated with dynamic variables to enhance feature representation.
* The LSTM forget gate bias is initialized to `3` to strengthen long-term memory.

### 4. Optimization and Training

* Loss function: Weighted MSE, considering variability in basin-specific target variables.
* Optimizer: `AdamW`, combined with a `OneCycleLR` scheduler (cosine annealing).
* Gradient clipping is applied to ensure training stability.

### 5. Testing and Evaluation

* Predictions are restored to their original temporal scales during testing.
* NSE scores are calculated individually for each basin, and the median is reported as the overall performance metric.

---

## 📌 Hyperparameters and Configuration

Hyperparameters are defined at the top of the script for easy adjustments:

| Parameter       | Description                     | Default |
| --------------- | ------------------------------- | ------- |
| seq_len         | Input sequence length (days)    | 365     |
| pred_len        | Prediction length (days)        | 1       |
| epochs          | Number of training epochs       | 30      |
| batch_size      | Batch size                      | 256     |
| hidden_size     | LSTM hidden layer size          | 256     |
| dropout         | Dropout rate                    | 0.4     |
| learning_rate   | Initial learning rate           | 1e-3    |
| seed            | Random seed for reproducibility | 0       |

Data split:

* Training set: `1980-10-01` to `1995-09-30`
* Test set: `1995-10-01` to `2010-09-30`

---

## ❓ FAQs

* **Data file `CAMELS.nc` not found:**

  * Ensure data download and preprocessing steps are correctly executed as instructed.

* **CUDA out-of-memory error:**

  * Decrease `batch_size` or `hidden_size`, or switch to CPU execution.

* **Dependency import failure (`torch`):**

  * Verify environment activation and ensure that the installed PyTorch version matches your CUDA setup.

---

## 🔄 Expansion Suggestions

* Add a **validation set** or **early-stopping** mechanism.
* **Hyperparameter tuning:** Adjust the number of layers, dropout rates, and hidden layer sizes to optimize performance. Please perform tuning on a validation dataset.
* **Multi-step prediction:** Adjust `pred_len` and data slicing accordingly.
* **Feature engineering:** Modify dynamic/static variables; consider seasonal or climatic classifications.
* **Switch data sources:** Replace the Daymet dataset with NLDAS or Maurer datasets (replace `daymet_` prefix with `nldas_` or `maurer_`), or consider ensemble data sources.
* **Model comparison:** Explore alternative models like GRU, TCN, or Transformer.
* **Multi-metric evaluation:** Include additional metrics such as KGE or RMSE for comprehensive assessment.
* **Use your own data:** Adapt the data-loading section for your dataset.

---

## 📜 Citation

If you use this tutorial's data or code, please cite:

> Liu, J., Bian, Y., Lawson, K., & Shen, C. (2024). Probing the limit of hydrologic predictability with the Transformer network. *Journal of Hydrology*, 637, 131389. [https://doi.org/10.1016/j.jhydrol.2024.131389](https://doi.org/10.1016/j.jhydrol.2024.131389)

> Liu, J., Shen, C., O'Donncha, F., Song, Y., et al. (2025). From RNNs to Transformers: benchmarking deep learning architectures for hydrologic prediction. *EGUsphere*, 2025, 1-21. [https://doi.org/10.5194/egusphere-2025-1706](https://doi.org/10.5194/egusphere-2025-1706)

---

## 🙌 Acknowledgments

Special thanks to:

* [CAMELS Dataset](https://ral.ucar.edu/solutions/products/camels)
* [CAMELS Extended Forcing Data](https://www.hydroshare.org/resource/17c896843cf940339c3c3496d0c1c077/)
* [hydroDL](https://github.com/mhpi/hydroDL)
* [neuralhydrology](https://github.com/neuralhydrology/neuralhydrology)
* [ChatGPT](https://chat.openai.com/) for documentation refinement
* [Zenodo dataset](https://zenodo.org/records/4670268)

---

## 📄 License

This tutorial is licensed under CC BY-NC 4.0, explicitly permitting academic and research use.

---
