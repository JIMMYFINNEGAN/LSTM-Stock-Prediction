# A Specialist vs. a Generalist: Stock Market Prediction Using LSTM and Chronos-2

## 1. Problem Statement

In this experiment, I aim to predict whether a stock's price will increase based on its historical market data. To do this, I use a window of the previous 60 trading days to predict whether the stock's adjusted closing price will increase, decrease, or remain unchanged on the following trading day. Stock market prediction is a challenging deep learning problem due to the volatility, noise, and unpredictability of financial markets. I compare the performance of a specialist LSTM model trained from scratch against a pretrained generalist Chronos-2 Small model adapted through fine-tuning. The objective is to determine whether a smaller, task-specific model can outperform a significantly larger, general-purpose time-series foundation model in both predictive performance and computational efficiency.

## 2. Dataset and Preprocessing

### 2.1 Dataset

The dataset used for this project is the [Stock Market Dataset](https://www.kaggle.com/datasets/jacksoncrow/stock-market-dataset) available on Kaggle under the CC0 license, allowing it to be freely used for research. The stock portion of the original dataset contains 5,884 stocks and 24,197,442 daily observations, with historical data extending through April 1, 2020. Each observation contains the date, opening price, highest price, lowest price, closing price, adjusted closing price, and trading volume. This dataset was selected because of its size and diversity. Rather than training a model on an individual stock, I wanted to train a single model across thousands of stocks to identify general patterns in stock price movements.

### 2.2 Data Cleaning

Before training, I explored the dataset to identify missing values, invalid prices, inconsistent price measurements, and other potential issues. Approximately 4.93% of the original observations contained invalid prices, with the majority of these occurring before 2000. I decided to remove all observations before January 1, 2000, which eliminated approximately 99.5% of the invalid price observations. I then flagged remaining observations containing missing numerical values, zero or negative prices, inconsistent OHLC (Open, High, Low, Close) values, or negative trading volume. Invalid observations were marked rather than simply deleted to prevent the creation of sequences containing gaps in historical data. Stocks without sufficient consecutive valid observations were also excluded. Zero-volume observations and extreme returns were kept at this stage because they were not necessarily errors. After cleaning, the dataset contained 5,813 stocks and 18,360,450 valid daily observations, retaining approximately 75.88% of the original data.

### 2.3 Feature Engineering

Because stock prices vary significantly between companies, I decided to use relative measurements rather than raw prices. This allows the model to learn patterns across different stocks without being heavily influenced by their individual price levels. Adjusted closing prices were used when calculating returns across trading days to account for corporate events such as stock splits and dividends. Five input features were calculated from the original dataset:

- Daily Return: Percentage change in adjusted closing price from the previous trading day.
- Opening Gap: Percentage change between the previous adjusted closing price and the current adjusted opening price.
- Intraday Return: Percentage change between the opening and closing prices of the current trading day.
- Daily Range: Difference between the highest and lowest daily prices relative to the opening price.
- Relative Volume: Current trading volume relative to the average trading volume of the previous 20 trading days, minus one.

Each input sequence consists of 60 consecutive trading days containing these five features, resulting in an input shape of 60 × 5.

The target variable is binary:

- 1: The adjusted closing price increases on the following trading day.
- 0: The adjusted closing price decreases or remains unchanged on the following trading day.

### 2.4 Normalization

After calculating the input features, I performed another audit of the data and discovered several extreme outliers that could negatively affect model training and normalization. To reduce their influence, I clipped each feature at its 0.1st and 99.9th percentiles. I then standardized each feature by subtracting its mean and dividing by its standard deviation. Both the clipping thresholds and normalization statistics were calculated exclusively from the training data and then applied to the training, validation, and testing datasets. This was done to prevent information from the validation and testing periods from influencing the training process.

### 2.5 Dataset Splitting

Because stock market data is time-dependent, I split the dataset chronologically rather than randomly. This ensures that the models are trained on historical data and evaluated on future observations. The trading calendar was divided into 70% training, 15% validation, and 15% testing periods. However, because the number of available stocks increased over time, the actual percentages of sequences differed from these initial proportions. I also used the NYSE trading calendar to verify that sequences contained consecutive trading sessions, accounting for weekends and market holidays.

After feature engineering, sequence validation, and preprocessing, the final dataset contained 5,776 stocks and 17,403,041 valid sequences.

| **Dataset** | **Number of Sequences** | **Percentage** | **End Date**   |
| ----------- | ----------------------- | -------------- | -------------- |
| Training    | 10,133,686              | 58.23%         | March 6, 2014  |
| Validation  | 3,323,923               | 19.10%         | March 17, 2017 |
| Testing     | 3,945,432               | 22.67%         | April 1, 2020  |
| **Total**   | **17,403,041**          | **100%**       |            |

The same chronological dataset boundaries were used for both models to ensure a consistent comparison. Although the models used different amounts of data during training, both were evaluated on the entire testing dataset of 3,945,432 sequences.

## 3. Evaluation Metrics

The primary evaluation metric for this experiment is classification accuracy, which measures the percentage of predictions that correctly identify the direction of a stock's price movement. However, because the dataset contains slightly more downward or unchanged price movements than upward movements, accuracy alone may not provide a complete representation of model performance.

To better evaluate both models, I used the following metrics:

- Accuracy: The percentage of total predictions that are correct.
- Balanced Accuracy: The average recall across both classes, giving equal importance to each class.
- Precision: The percentage of predicted upward movements that actually resulted in an increase.
- Recall: The percentage of actual upward movements that were correctly predicted.
- F1 Score: The harmonic mean of precision and recall.
- ROC-AUC: Measures the model's ability to distinguish between the two classes across different classification thresholds.
- Confusion Matrix: Displays the number of true positives, true negatives, false positives, and false negatives.

### Baseline

To establish a baseline for comparison, I used a majority-class classifier that always predicts that a stock's price will decrease or remain unchanged. This approach achieves an accuracy of 52.60% on the testing dataset without learning any patterns from the historical data. Both the specialist and generalist models are compared against this baseline to determine whether they can provide predictive value beyond simply selecting the most common class.

## 4. Literature Review

### 4.1 Deep Learning with Long Short-Term Memory Networks for Financial Market Predictions

Fischer and Krauss (2018) investigated the effectiveness of Long Short-Term Memory (LSTM) networks for predicting stock market movements. Their research demonstrated that LSTMs could identify patterns in historical financial data and outperform several traditional machine learning approaches. Their architecture consisted of a single LSTM layer with 25 hidden units and incorporated dropout and early stopping to reduce overfitting. This paper heavily influenced my initial model architecture, particularly the decision to use a relatively small LSTM rather than a more complex network.

While their research used 240 trading days of historical returns to predict whether a stock would outperform the market median on the following trading day, I chose to use a 60-day input window with five input features to predict whether the stock's price would increase or not. I also experimented with different hidden sizes, dropout rates, L2 regularization, and Gaussian noise augmentation to determine whether these modifications could improve model performance.

Paper: [Deep Learning with Long Short-Term Memory Networks for Financial Market Predictions](https://www.econstor.eu/bitstream/10419/157808/1/886576210.pdf)

### 4.2 Chronos and Chronos-2

Chronos is a family of pretrained time-series foundation models developed by Amazon. Unlike traditional forecasting models that are trained from scratch for a specific task, Chronos is pretrained on large collections of time-series data, allowing it to apply previously learned patterns to new forecasting problems. Chronos-2 extends the capabilities of the original model by supporting multivariate forecasting and additional input variables known as covariates.

I selected Chronos-2 Small because its ability to incorporate multiple input variables allowed me to use the same five features provided to the LSTM. Its pretrained architecture also provides an interesting comparison between a model trained specifically for stock market prediction and a general-purpose forecasting model adapted to the same task. Rather than retraining all of its parameters, I used Low-Rank Adaptation (LoRA) to fine-tune the model while keeping its original pretrained weights frozen.

Papers:

- [Chronos: Learning the Language of Time Series](https://arxiv.org/abs/2403.07815)
- [Chronos-2: From Univariate to Universal Forecasting](https://arxiv.org/abs/2510.15821)

## 5. Specialist Model – LSTM

### 5.1 Model Architecture

I chose a Long Short-Term Memory (LSTM) network as my specialist model because LSTMs are designed to process sequential data and can learn relationships between observations over time. Based on the research by Fischer and Krauss, I initially implemented a relatively small architecture consisting of a single LSTM layer with 25 hidden units. Given the amount of noise in financial data, I wanted to avoid using an unnecessarily complex model that could be more susceptible to overfitting. An important property of this problem is that the model should not depend on the absolute price of a stock. By using relative price changes and relative trading volume instead of raw values, the model can identify similar patterns across stocks with different prices and trading volumes. The chronological order of observations must be preserved because the relationships between consecutive trading days are important to the prediction.

The final model architecture consists of:

- Input size: 5 features
- Sequence length: 60 trading days
- Hidden size: 25
- LSTM layers: 1
- Dropout rate: 0.1
- Output classes: 2
- Total trainable parameters: 3,252

The final hidden state of the LSTM is passed through a dropout layer followed by a fully connected layer that produces two output logits representing the two possible classifications.

### 5.2 Training Methodology

The LSTM was trained from scratch using PyTorch on an NVIDIA A100 GPU with 40 GB of memory. Due to the size of the dataset, I stored the individual daily observations in memory and constructed the overlapping 60-day sequences as needed rather than storing every sequence independently. This significantly reduced memory requirements during training.

The final training configuration was:

- Loss function: Cross-Entropy Loss
- Optimizer: RMSprop
- Initial learning rate: 0.001
- Batch size: 1,024
- Maximum epochs: 20
- Early stopping patience: 3 epochs
- Gradient clipping: 1.0
- Random seed: 42

I used a ReduceLROnPlateau learning rate scheduler that reduced the learning rate by a factor of 0.5 when the validation loss stopped improving. Early stopping was implemented to terminate training after three consecutive epochs without improvement in validation loss. The model weights associated with the lowest validation loss were saved for final evaluation. I selected ReduceLROnPlateau because I wanted the learning rate to decrease based on validation performance rather than decreasing it at predetermined epochs when the model might still be improving.

### 5.3 Data Augmentation and Regularization

To improve generalization, I applied Gaussian noise to the normalized input features during training. The purpose of this augmentation was to encourage the model to learn more general patterns rather than becoming overly dependent on exact historical feature values. Since financial data is naturally noisy, I hypothesized that making small changes to the input features would not change the expected classification. The original target labels were preserved, and no noise was applied during validation or testing. I also used dropout to reduce overfitting by randomly disabling a percentage of the elements in the final hidden state during training. Gradient clipping was implemented to improve training stability by preventing excessively large gradients.

### 5.4 Hyperparameter Tuning

I conducted five training experiments to investigate how different architectural and regularization choices affected model performance. Each experiment modified a specific aspect of the original configuration while keeping the remaining settings consistent.

| **Experiment** | **Hidden Size** | **Dropout** | **Weight Decay** | **Gaussian Noise Standard Deviation** | **Best Validation Loss**
| -------------- | --------------- | ----------- | ---------------- | ------------------------------------- | ------------------------
| 1              | 25              | 0.1         | 0                | 0.01                                  | 0.681506
| 2              | 25              | 0.1         | 0.0001           | 0.01                                  | 0.682722
| 3              | 25              | 0.2         | 0                | 0.01                                  | 0.681489
| 4              | 50              | 0.1         | 0                | 0.01                                  | 0.681913
| 5              | 25              | 0.1         | 0                | 0.05                                  | **0.681486**

Adding L2 regularization through weight decay did not improve validation performance. Increasing dropout from 0.1 to 0.2 produced similar results to the original configuration. Increasing the hidden size from 25 to 50 improved training accuracy but did not produce a corresponding improvement in validation performance, suggesting that the larger model was more susceptible to overfitting. Increasing the standard deviation of the Gaussian noise from 0.01 to 0.05 produced the lowest observed validation loss among the experiments. Although the improvement over some of the other configurations was minimal, I selected this configuration as my final specialist model because it achieved the lowest observed validation loss while maintaining a small architecture.

### 5.5 Training Results

The final LSTM completed nine epochs before early stopping was triggered, with a total training time of approximately 27.6 minutes. The best model weights were obtained at epoch six, with a training accuracy of 55.31%, a validation accuracy of 53.93%, and a validation loss of 0.681486. The training curves show that training loss continued to decrease while validation loss eventually plateaued. This suggests that the model began to overfit the training data despite the regularization techniques implemented. However, the validation accuracy remained above the majority-class validation baseline of 52.46%, suggesting that the model learned some predictive patterns from the historical data.

![Lstm Loss](figures/lstm_loss.png)

![Lstm Accuracy](figures/lstm_accuracy.png)

## 6. Generalist Model – Chronos-2 Small

### 6.1 Model Architecture

For my generalist model, I selected Chronos-2 Small, a pretrained time-series foundation model containing approximately 28 million parameters. Unlike the LSTM, which was trained from scratch specifically for stock market prediction, Chronos-2 has already learned patterns from a large collection of time-series data. The purpose of using this model was to investigate whether this pretrained knowledge could be effectively transferred to financial market prediction. Chronos-2 is designed for forecasting numerical values rather than performing binary classification. To adapt it to my problem, I used Daily Return as the forecasting target and the remaining four features as historical covariates. The model receives the same 60-day input window as the LSTM and predicts the following day's return. I used the median forecast to determine the predicted classification, assigning a value of 1 if the predicted return was positive and 0 otherwise, after accounting for normalization.

### 6.2 Low-Rank Adaptation (LoRA)

Rather than fine-tuning all of the pretrained parameters, I used Low-Rank Adaptation (LoRA). This technique freezes the original model weights and introduces smaller trainable matrices that allow the model to adapt to a specific task. This significantly reduces the number of parameters that need to be updated during training while keeping the original pretrained weights unchanged.

The model's parameter counts were:

- Original pretrained parameters: 27,934,624
- Trainable LoRA parameters: 411,264
- Total parameters after adaptation: 28,345,888
- Percentage of parameters trainable: approximately 1.45%

### 6.3 Training Methodology

Chronos-2 was fine-tuned on a subset of the same training dataset used by the LSTM. Due to the significantly larger architecture and computational requirements, I used sampled training and validation sequences rather than the entire dataset. The chronological boundaries remained consistent between both models to prevent future observations from being used during task-specific training.

The training configuration was:

- Fine-tuning method: LoRA
- Training sample pool: 1,000,000 sequences
- Validation samples: 10,000 sequences
- Initial learning rate: 0.00001
- Batch size: 256
- Maximum optimization steps: 10,000
- Evaluation frequency: Every 100 steps
- Early stopping patience: 3 evaluations
- Random seed: 42

Unlike the LSTM, which uses Cross-Entropy Loss for classification, Chronos-2 uses quantile loss to estimate multiple quantiles of possible future values. Although the two models use different loss functions, their final predictions can be compared using the same classification metrics.

### 6.4 Training Results

Chronos-2 completed 2,000 optimization steps before early stopping on an NVIDIA A100 GPU. The best model checkpoint was obtained at step 1,700 and was selected based on validation loss. The validation loss gradually decreased during fine-tuning, indicating that the model was adapting to the financial time-series data. The training loss fluctuated considerably between optimization steps, which may be attributed to the differences between batches of financial observations. The saved training history extends through the best checkpoint at step 1,700. However, an improvement in forecasting loss does not necessarily translate into improved directional classification accuracy, which is evaluated in the following section.

![Chronos Loss](figures/chronos_loss.png)

## 7. Results and Model Comparison

### 7.1 Classification Performance

Both models were evaluated on the same testing dataset containing 3,945,432 sequences. Neither model was trained or tuned using the testing dataset during this experiment. The following table compares the classification performance of the specialist LSTM, the generalist Chronos-2 Small, and the majority-class baseline.

| **Metric**        | **Baseline** | **LSTM** | **Chronos-2** |
| ----------------- | ------------ | -------- | ------------- |
| Accuracy          | 52.60%       | 53.83%   | 51.46%        |
| Balanced Accuracy | 50.00%       | 53.85%   | 51.55%        |
| F1 Score          | 0.000        | 0.527    | 0.510         |
| ROC-AUC           | 0.500        | 0.559    | 0.520         |

The LSTM outperformed both Chronos-2 and the majority-class baseline across all four metrics. Although the LSTM only exceeded the baseline accuracy by approximately 1.23 percentage points, this represents 48,620 additional correct predictions across the entire testing dataset. Chronos-2 performed below the majority-class baseline in overall accuracy but demonstrated some predictive ability through its balanced accuracy and ROC-AUC scores.

![Test Metrics](figures/test_metrics.png)

### 7.2 Confusion Matrices

The confusion matrices show how each model performed when predicting upward and downward or unchanged price movements. Both models were able to correctly classify a substantial number of observations from each class. However, the LSTM produced fewer incorrect predictions than Chronos-2 for both classes.

![Confusion Matrices](figures/confusion_matrices.png)

### 7.3 ROC Curves

The LSTM achieved a ROC-AUC score of 0.559 compared to 0.520 for Chronos-2. Both models performed above the random-classification ROC-AUC baseline of 0.500, but the LSTM demonstrated a greater ability to distinguish between upward and downward price movements across different classification thresholds.

![Roc Curves](figures/roc_curves.png)

### 7.4 Model Complexity

| **Parameter Count**  | **LSTM** | **Chronos-2** |
| -------------------- | -------- | ------------- |
| Total Parameters     | 3,252    | 28,345,888    |
| Trainable Parameters | 3,252    | 411,264       |

Despite Chronos-2 having approximately 8,716 times as many total parameters and 126 times as many trainable parameters, the specialist LSTM achieved better classification performance. Although LoRA significantly reduced the number of parameters that needed to be updated during fine-tuning, Chronos-2 still required a considerably larger architecture than the LSTM.

![Parameter Comparison](figures/parameter_comparison.png)

### 7.5 Computational Efficiency

Both models were trained and evaluated using an NVIDIA A100 GPU with 40 GB of memory through Tennessee Technological University's high-performance computing environment.

| **Measurement**     | **LSTM**     | **Chronos-2**    |
| ------------------- | ------------ | ---------------- |
| Training Time       | 27.6 minutes | 4.96 minutes     |
| Test Inference Time | 8.36 seconds | 1,768.64 seconds |
| Test Sequences      | 3,945,432    | 3,945,432        |

The LSTM completed inference on the entire testing dataset in approximately eight seconds, while Chronos-2 required approximately 29.5 minutes. Under the evaluation configurations used in this experiment, the LSTM completed inference approximately 212 times faster than Chronos-2 while also achieving higher classification accuracy. Overall, the specialist LSTM demonstrated better predictive performance, lower model complexity, and greater inference efficiency than the adapted generalist model for this particular task.

![Inference Time](figures/inference_time.png)

## 8. Interpretation and Conclusion

### 8.1 Interpretation

The results of this experiment demonstrate that a significantly smaller specialist model can outperform a much larger pretrained generalist model on a specific task. Despite having only 3,252 trainable parameters, the LSTM achieved higher accuracy, balanced accuracy, F1 score, and ROC-AUC than Chronos-2.

One possible explanation for this difference is that the LSTM was trained specifically for directional classification, whereas Chronos-2 was fine-tuned to forecast numerical returns. Predicting the magnitude of a stock's return and predicting its direction are related but different objectives. A model may improve its forecasting loss without necessarily improving its ability to correctly classify whether a stock will increase or decrease. Additionally, the LSTM was trained on substantially more task-specific data, which may have contributed to its superior performance.

The hyperparameter experiments also demonstrated that increasing model complexity does not necessarily improve generalization. Increasing the LSTM's hidden size from 25 to 50 resulted in higher training accuracy but did not improve validation performance. This suggests that the larger model was learning patterns specific to the training data rather than patterns that generalized to future observations.

Although the LSTM outperformed the majority-class baseline, its improvement was relatively small. This shows the difficulty of predicting financial markets using historical price and volume data alone. The results suggest that the model learned some predictive patterns, but they do not demonstrate that stock market movements can be predicted with a high degree of reliability.

### 8.2 Limitations

There are several limitations to this experiment:

- Financial markets are influenced by external factors such as economic conditions, company announcements, and geopolitical events that are not represented in the five input features.
- The dataset may contain survivorship bias because stocks that were no longer listed when the dataset was collected may be underrepresented.
- The LSTM and Chronos-2 were trained using different amounts of task-specific data and different training objectives, limiting the ability to attribute performance differences solely to their architectures.
- Hyperparameter tuning was limited to a relatively small number of experiments using a single random seed.
- Clipping extreme feature values reduces the influence of outliers but does not guarantee that all remaining observations or target labels are free from data errors.
- Classification accuracy does not necessarily translate into trading profitability because transaction costs, the magnitude of price movements, and investment risk are not considered.
- It is unknown whether Chronos-2 encountered any of the financial data used in this experiment during its original pretraining.

### 8.3 Future Improvements

Future experiments could investigate different prediction horizons, additional financial indicators, and alternative model architectures. Fine-tuning Chronos-2 on a larger portion of the training dataset or adapting it directly for classification could also provide a more informative comparison. Repeating the experiments using multiple random seeds and evaluating the models across different market periods would help determine whether the observed results are consistent.

### 8.4 Conclusion

The objective of this project was to compare a specialist deep learning model trained from scratch against a significantly larger pretrained generalist model adapted to the same task. The specialist LSTM achieved better classification performance while requiring substantially fewer parameters and less inference time than Chronos-2.

The results demonstrate that larger pretrained models are not necessarily the best solution for every problem. For this particular stock market classification task and the training configurations used, a small LSTM designed specifically for the problem was more effective than adapting a general-purpose time-series foundation model. However, the relatively small improvement over the majority-class baseline also highlights the difficulty of financial market prediction and the limitations of using historical market data alone.

## 9. Installation and Reproducibility

### 9.1 Requirements

The project was implemented using Python and PyTorch. The required Python libraries are listed in `requirements.txt`.

The training environment consisted of:

- NVIDIA A100 GPU with 40 GB of GPU memory
- 4 CPU cores
- 32 GB of system memory
- PyTorch 2.9.1
- Tennessee Technological University HPC environment
- Random seed: 42

### 9.2 Clone the Repository

```bash
git clone https://github.com/JIMMYFINNEGAN/LSTM-Stock-Prediction.git
cd LSTM-Stock-Prediction
```

### 9.3 Install Dependencies

```bash
pip install -r requirements.txt
```

For GPU training, ensure that the installed version of PyTorch supports the CUDA environment being used.

### 9.4 Download and Prepare the Dataset

Download the dataset from:

[https://www.kaggle.com/datasets/jacksoncrow/stock-market-dataset](https://www.kaggle.com/datasets/jacksoncrow/stock-market-dataset)

Extract the `stocks` directory into the root directory of the repository. The ETF portion of the dataset is not used in this experiment.

Run the following commands to clean the dataset and calculate the input features:

```bash
python clean_data.py
python prepare_data.py
```

The cleaned and prepared datasets will be generated in the `cleaned_data` and `prepared_data` directories.

To verify the dataset splits, normalization statistics, and input dimensions, run:

```bash
python dataset.py
```

The dataset is not included in the GitHub repository due to its size.

### 9.5 Train the Specialist Model

```bash
python train.py --batch-size 1024 --epochs 20 --lr 0.001
```

The training script constructs the chronological dataset splits, trains the LSTM, applies data augmentation and regularization, adjusts the learning rate, and saves the model weights associated with the lowest validation loss.

The final model weights and training history are stored in:

- `results/best_model.pt`
- `results/training_history.csv`

### 9.6 Fine-Tune the Generalist Model

```bash
python train_chronos.py --train-samples 1000000 --val-samples 10000 --steps 10000 --batch-size 256
```

The pretrained Chronos-2 Small model is downloaded from Hugging Face and fine-tuned using LoRA.

Pretrained model:

[https://huggingface.co/autogluon/chronos-2-small](https://huggingface.co/autogluon/chronos-2-small)

The final LoRA adapter weights and configuration are stored in:

- `results_chronos/finetuned-ckpt/adapter_model.safetensors`
- `results_chronos/finetuned-ckpt/adapter_config.json`

The saved adapter weights are intended to be loaded alongside the original pretrained Chronos-2 Small model.

### 9.7 Evaluate the Models

Run the evaluation script to load the saved specialist model and fine-tuned generalist model and evaluate them on the same testing dataset.

```bash
python evaluate.py
```

The evaluation generates classification metrics, prediction scores, confusion matrices, and inference time measurements. The final predictions are saved in `results/test_predictions.npz`.

### 9.8 Generate Results and Visualizations

After evaluating both models, run:

```bash
python plot_results.py
```

This script generates the training curves, classification performance comparisons, ROC curves, confusion matrices, parameter comparisons, and inference time comparisons. The figures are saved in the `figures` directory.

### 9.9 HPC Job Scripts

I conducted the training and evaluation experiments using
JupyterLab on Tennessee Tech's HPC with an NVIDIA A100
40GB GPU, 4 CPU cores, and 32GB of system memory.

I included three Slurm job scripts to reproduce the experiments
without requiring an interactive JupyterLab session. The scripts
assume the Python virtual environment is located at
`../ai4200-p1` relative to the project directory. The account
and environment path may need to be adjusted for other users.

To train the LSTM:

```bash
sbatch train_lstm.sh
```

To fine-tune Chronos-2:

```bash
sbatch train_chronos.sh
```

After both training jobs have completed, evaluate both models:

```bash
sbatch evaluate.sh
```

All three scripts passed Bash syntax checks and Slurm
submission validation. The Python environment and GPU
availability were also verified. The original experiments
were conducted through JupyterLab, and the batch scripts
were not used to repeat the full experiments.

### 9.10 Quick Reproducibility Check

After completing the data preparation steps, both saved models can be evaluated without retraining. To quickly verify that the models load correctly and produce predictions, run:

```bash
python evaluate.py --benchmark
```

This evaluates both models on the same 10,000 randomly selected validation examples using a fixed random seed of 42. This provides a quick way to verify that the evaluation pipeline works without running the full test set evaluation.

## 10. Repository Structure

- `clean_data.py`: Cleans the original stock market dataset and identifies invalid observations.
- `prepare_data.py`: Calculates the five input features and binary target labels.
- `dataset.py`: Constructs the chronological dataset splits, validates sequences, clips outliers, normalizes features, and creates PyTorch DataLoaders.
- `model.py`: Defines the specialist LSTM architecture.
- `train.py`: Trains the specialist LSTM and saves the best model weights.
- `train_chronos.py`: Fine-tunes Chronos-2 Small using LoRA.
- `plot_results.py`: Generates figures and final performance comparisons.
- `requirements.txt`: Lists the required Python libraries.
- `normalization.npz`: Contains the feature clipping thresholds and normalization statistics.
- `results/`: Contains the specialist model weights, training history, and evaluation metrics.
- `results_chronos/`: Contains the fine-tuned Chronos-2 adapter weights and saved training history.
- `figures/`: Contains the training and evaluation visualizations.

## 11. References

1. Fischer, T., and Krauss, C. (2018). Deep Learning with Long Short-Term Memory Networks for Financial Market Predictions. European Journal of Operational Research, 270(2), 654–669. [https://doi.org/10.1016/j.ejor.2017.11.054](https://doi.org/10.1016/j.ejor.2017.11.054)
2. Ansari et al. (2024). Chronos: Learning the Language of Time Series. [https://arxiv.org/abs/2403.07815](https://arxiv.org/abs/2403.07815)
3. Chronos-2: From Univariate to Universal Forecasting. [https://arxiv.org/abs/2510.15821](https://arxiv.org/abs/2510.15821)
4. Hu et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models. [https://arxiv.org/abs/2106.09685](https://arxiv.org/abs/2106.09685)
5. Stock Market Dataset. Kaggle. [https://www.kaggle.com/datasets/jacksoncrow/stock-market-dataset](https://www.kaggle.com/datasets/jacksoncrow/stock-market-dataset)
6. Chronos Forecasting Repository. [https://github.com/amazon-science/chronos-forecasting](https://github.com/amazon-science/chronos-forecasting)
7. Chronos-2 Small Pretrained Model. [https://huggingface.co/autogluon/chronos-2-small](https://huggingface.co/autogluon/chronos-2-small)
