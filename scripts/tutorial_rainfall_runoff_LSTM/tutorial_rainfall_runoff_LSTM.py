import os
import random
import pandas as pd
import numpy as np
from types import SimpleNamespace
import torch
from torch import optim
import torch.nn as nn
from torch.utils.data import Dataset as DS
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import OneCycleLR
import rainflow
from rainflow.data.nc_reader import Preprocessor

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

camels_531_basin_file = os.path.join(os.path.split(rainflow.__file__)[0], "data/camels/531_basin_list.txt")
camels_station_ids = pd.read_csv(camels_531_basin_file, header=None, dtype=str).values[:, 0].tolist()

# configuration
seq_len = 365 # using 1 year data for training
pred_len = 1 # predicting 1 day runoff
epochs = 30
batch_size = 256
hidden_size = 256 # LSTM hidden size
dropout = 0.4
learning_rate = 0.001 # initial learning rate
seed = 0

# fix seed for reproducibility
np.random.seed(seed)
random.seed(seed)
os.environ["PYTHONHASHSEED"] = str(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

config_data_dict = {
    'input_nc_file':  './data/CAMELS_processed/CAMELS.nc',
    'train_date_list': ["1980-10-01", "1995-09-30"],
    'val_date_list': None,
    'test_date_list': ["1995-10-01", "2010-09-30"],
    'time_series_variables': ['daymet_prcp', 'daymet_srad', 'daymet_tmax', 'daymet_tmin', 'daymet_dayl', 'daymet_vp'],
    'target_variables': ['Runoff'],
    'static_variables': ['elev_mean', 'slope_mean', 'area_gages2', 'frac_forest', 'lai_max', 'lai_diff', 'gvf_max',
                         'gvf_diff', 'soil_depth_pelletier', 'soil_depth_statsgo', 'soil_porosity', 'soil_conductivity',
                         'max_water_content', 'sand_frac', 'silt_frac', 'clay_frac', 'carbonate_rocks_frac',
                         'geol_permeability', 'p_mean', 'pet_mean', 'aridity', 'frac_snow', 'high_prec_freq',
                         'high_prec_dur', 'low_prec_freq', 'low_prec_dur'],
    'station_ids': camels_station_ids,
}
config_dataset = SimpleNamespace(**config_data_dict) # dataset configuration


class Dataset(DS):
    def __init__(self, seq_len, pred_len, prep, flag='train', scaler=None):
        self.seq_len, self.pred_len, self.prep = seq_len, pred_len, prep
        warmup_days = self.seq_len - self.pred_len # to obtain the full prediction length
        self.data_dict_all = prep.load_and_process(split=flag, warmup_days=warmup_days, scaler=scaler)
        self.norm_x = self.data_dict_all["norm_x"]
        self.scaler = self.data_dict_all["scaler"] # record the mean and std for each variable
        self.num_windows = self.norm_x.shape[1] - self.seq_len + 1 # sliding windows
        self.num_basin = self.norm_x.shape[0] # number of basins
        self.index_matrix = np.arange(self.num_basin * self.num_windows)

    def __len__(self):
        return self.num_basin * self.num_windows

    def __getitem__(self, idx):
        idx_basin = idx // self.num_windows # which basin
        idx_time = idx % self.num_windows # which time window for the basin

        sub_x = self.data_dict_all["norm_x"][idx_basin, idx_time:idx_time + self.seq_len, :]  # (seq_len, features)
        sub_y = self.data_dict_all["norm_y"][idx_basin, idx_time:idx_time + self.seq_len, :]
        sub_c = self.data_dict_all["norm_c"][idx_basin]  # features
        target_std_list = self.scaler["y_std_samples"][idx_basin].astype(np.float32).copy()

        data_dict = {"batch_x": torch.from_numpy(sub_x.astype(np.float32)),
                     "batch_y": torch.from_numpy(sub_y.astype(np.float32)),
                     "batch_c": torch.from_numpy(sub_c.astype(np.float32)),
                     "batch_target_std": torch.from_numpy(target_std_list), }
        return data_dict


def nse(obs, sim):
    idx = (obs >= 0) & (~np.isnan(obs)) & (~np.isnan(sim))
    obs, sim = obs[idx], sim[idx]
    denominator = ((obs - obs.mean()) ** 2).sum()
    numerator = ((sim - obs) ** 2).sum()
    value = 1 - numerator / denominator
    return value


class MSELoss(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, y_hat, y, y_std=None):
        mask = ~torch.isnan(y) # mask the missing values
        squared_error = (y_hat[mask] - y[mask]) ** 2
        if y_std is not None and 0 not in y_std.size():
            target_stds = y_std.unsqueeze(1).expand_as(y_hat)
            weights = 1 / (target_stds[mask] + 0.1) ** 2
        else:
            weights = 1.0
        return torch.mean(weights * squared_error)


class LSTM(nn.Module):

    def __init__(self, c_in, c_out, hidden_size, dropout):
        super().__init__()

        self.lstm = nn.LSTM(input_size=c_in, hidden_size=hidden_size, batch_first=True)
        self.dropout = nn.Dropout(p=dropout)
        self.project = nn.Linear(hidden_size, c_out)
        self.lstm.bias_hh_l0.data[hidden_size:2 * hidden_size] = 3

    def forward(self, data_dict):
        x, c = data_dict['batch_x'], data_dict['batch_c']
        x = torch.cat([x, c.unsqueeze(1).repeat(1, x.shape[1], 1)], dim=-1)

        lstm_output, (h_n, c_n) = self.lstm(input=x)
        y_pred = self.project(self.dropout(lstm_output))

        return {"outputs_time_series": y_pred, }


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
prep = Preprocessor(config_dataset)
train_dataset = Dataset(seq_len=seq_len, pred_len=pred_len, prep=prep, flag='train', scaler=None)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
scaler = train_dataset.scaler
test_dataset = Dataset(seq_len=seq_len, pred_len=pred_len, prep=prep, flag='test', scaler=scaler)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

model = LSTM(c_in=len(config_dataset.time_series_variables) + len(config_dataset.static_variables),
             c_out=1, hidden_size=hidden_size, dropout=dropout)
optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
scheduler = OneCycleLR(
    optimizer,
    max_lr=3e-3,
    epochs=epochs,
    steps_per_epoch=len(train_loader),
    pct_start=0.3,  # 30% of the cycle is used for increasing the learning rate
    anneal_strategy='cos',
    div_factor=10,  # LR = max_lr / 10
    final_div_factor=1e4  # LR = max_lr / 1e4
)

loss_func = MSELoss()
model = model.to(device)

# training
for epoch in range(1, epochs + 1):
    print("epoch: ", epoch)
    model.train()
    for i, batch_data_dict in enumerate(train_loader):
        optimizer.zero_grad()
        batch_data_dict = {key: value.float().to(device) for key, value in batch_data_dict.items()}
        output_dict = model(batch_data_dict)

        batch_y = batch_data_dict["batch_y"][:, -pred_len:, :]
        outputs_time_series = output_dict["outputs_time_series"][:, -pred_len:, :]
        target_stds = batch_data_dict["batch_target_std"]
        loss = loss_func(outputs_time_series, batch_y, target_stds)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

# testing
preds, trues = [], []
model.eval()
with torch.no_grad():
    for i, batch_data_dict in enumerate(test_loader):
        batch_data_dict = {key: value.float().to(device) for key, value in batch_data_dict.items()}
        output_dict = model(batch_data_dict)

        true = batch_data_dict["batch_y"][:, -pred_len:, :]
        pred = output_dict["outputs_time_series"][:, -pred_len:, :]

        preds.append(pred.detach().cpu().numpy())
        trues.append(true.detach().cpu().numpy())

preds = np.concatenate(preds, axis=0)
trues = np.concatenate(trues, axis=0)

# restore the shape
preds_restored = test_dataset.prep.restore_data(data=preds, num_stations=test_dataset.num_basin)
trues_restored = test_dataset.prep.restore_data(data=trues, num_stations=test_dataset.num_basin)
# de-normalization
preds_rescale = test_dataset.prep.inverse_transform(preds_restored, mean=test_dataset.scaler["y_mean"],
                                                 std=test_dataset.scaler["y_std"])[:, :, 0]
trues_rescale = test_dataset.prep.inverse_transform(trues_restored, mean=test_dataset.scaler["y_mean"],
                                                 std=test_dataset.scaler["y_std"])[:, :, 0]

# calculate the metrics
NSE_values = []
for idx_basin in range(trues_rescale.shape[0]):
    NSE_values.append(nse(trues_rescale[idx_basin], preds_rescale[idx_basin]))
print("median_NSE: ", np.nanmedian(NSE_values))
