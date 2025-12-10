## Description:
- find the original dataset [here](https://www.kaggle.com/datasets/zubairdhuddi/global-daset)

The goal of this analysis is to identify the coming disaster. This is approached through building a multi-task, sequence-aware, tabular forecasting model. 

Model: Multi-Task (Multi-Output) Neural Network for Tabular Time Series Forecasting (MTNN)

Inputs: 
- time-based (year, month, week, etc.)
- country (encoded)
- severity, casualties, economic loss
- location / geographic coordinates

Outputs:
1. Next disaster type
2. Next severity index
3. Next economic loss, casualties, etc.

Architecture:
- soft parameter sharing; LSTM is the common layer before handing the output to task-specific layers
