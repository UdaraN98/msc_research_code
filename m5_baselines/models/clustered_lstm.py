import logging
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from .base import BaseModel
from tqdm import tqdm

logger = logging.getLogger(__name__)

SEQ_LEN = 28  # Lookback window


class LSTMCell(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, output_size: int):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.1 if num_layers > 1 else 0.0)
        self.head = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


class ClusteredLSTMModel(BaseModel):
    """
    Trains one LSTM per department cluster.
    Fit on the long feature dataframe; predict using the last SEQ_LEN days of history.
    """

    def __init__(self, config: dict):
        super().__init__(config)
        lstm_cfg = config.get('models', {}).get('clustered_lstm', {})
        self.hidden_size = lstm_cfg.get('hidden_size', 64)
        self.num_layers = lstm_cfg.get('num_layers', 2)
        self.epochs = lstm_cfg.get('epochs', 10)
        self.batch_size = lstm_cfg.get('batch_size', 128)
        self.lr = lstm_cfg.get('learning_rate', 0.001)

        self.models: dict = {}
        self.max_sales: dict = {}   # {dept: {id: max_sales}} for inverse scaling
        self.history: pd.DataFrame = None   # stored to support predict()
        self.device = self.select_device(lstm_cfg.get('device', 'auto'))
        logger.info(f"ClusteredLSTM using device: {self.device}")

    @staticmethod
    def select_device(name: str = 'auto') -> torch.device:
        """models.clustered_lstm.device: 'auto' (default) = cuda if available,
        else cpu -- the historical behaviour (never MPS).  'cpu' / 'cuda' force
        a device; batch C (scripts/run_baselines_batch.sh) forces 'cpu'."""
        name = str(name or 'auto').lower()
        if name == 'auto':
            return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if name not in ('cpu', 'cuda'):
            raise ValueError(f"models.clustered_lstm.device must be auto|cpu|cuda, got {name!r}")
        return torch.device(name)

    # ------------------------------------------------------------------
    @staticmethod
    def _make_sequences(values: np.ndarray, seq_len: int, horizon: int):
        """Slide a window over 1-D values to produce (X, Y) pairs."""
        xs, ys = [], []
        for i in range(len(values) - seq_len - horizon + 1):
            xs.append(values[i: i + seq_len])
            ys.append(values[i + seq_len: i + seq_len + horizon])
        return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32)

    # ------------------------------------------------------------------
    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame = None):
        """
        train_df columns needed: 'id', 'dept_id', 'date', 'sales'
        """
        logger.info(f"Training Clustered LSTMs on {self.device}...")

        # Store a copy of the raw series for use in predict()
        self.history = train_df[['id', 'dept_id', 'date', 'sales']].copy()
        self.history['date'] = pd.to_datetime(self.history['date'])

        departments = sorted(train_df['dept_id'].unique())

        for dept in departments:
            dept_train = train_df[train_df['dept_id'] == dept].copy()
            dept_train['date'] = pd.to_datetime(dept_train['date'])

            # Per-series max-scaling
            dept_max = dept_train.groupby('id')['sales'].max().replace(0, 1)
            self.max_sales[dept] = dept_max.to_dict()

            all_x, all_y = [], []
            for uid, grp in dept_train.groupby('id'):
                grp = grp.sort_values('date')
                raw = grp['sales'].values.astype(np.float32)
                scale = self.max_sales[dept].get(uid, 1.0)
                scaled = raw / scale
                if len(scaled) > SEQ_LEN + self.horizon:
                    x, y = self._make_sequences(scaled, SEQ_LEN, self.horizon)
                    all_x.append(x)
                    all_y.append(y)

            if not all_x:
                logger.warning(f"Dept {dept}: no usable sequences, skipping.")
                continue

            X = torch.tensor(np.vstack(all_x)).unsqueeze(-1).to(self.device)   # (N, seq, 1)
            Y = torch.tensor(np.vstack(all_y)).to(self.device)                 # (N, horizon)

            loader = DataLoader(TensorDataset(X, Y), batch_size=self.batch_size, shuffle=True)

            net = LSTMCell(1, self.hidden_size, self.num_layers, self.horizon).to(self.device)
            opt = torch.optim.Adam(net.parameters(), lr=self.lr)
            crit = nn.MSELoss()

            net.train()
            for epoch in range(self.epochs):
                epoch_loss = 0.0
                for bx, by in loader:
                    opt.zero_grad()
                    loss = crit(net(bx), by)
                    loss.backward()
                    opt.step()
                    epoch_loss += loss.item()
                logger.info(f"  Dept {dept} | Epoch {epoch+1}/{self.epochs} | Loss {epoch_loss/len(loader):.4f}")

            self.models[dept] = net
            logger.info(f"  Dept {dept}: trained on {X.shape[0]} sequences.")

    # ------------------------------------------------------------------
    def predict(self, test_df: pd.DataFrame, context_df: pd.DataFrame = None) -> pd.DataFrame:
        """
        Generate one 28-day forecast per (id, dept) using the last SEQ_LEN days of history.
        test_df must have columns: 'id', 'dept_id', 'date'

        context_df (optional; columns 'id', 'date', 'sales'): the history whose
        last SEQ_LEN days feed the network.  Default: the training frame passed
        to fit() -- the historical behaviour, under which the context ends
        where train ends, so with a val window between train and test the
        28 forecast steps are really val days written under test dates.  Pass
        train + val (scripts/rerun_baseline.py does) for a context that ends
        the day before the first test date, like every other model.
        """
        logger.info("Generating Clustered LSTM predictions...")

        if self.history is None:
            raise RuntimeError("Call fit() before predict().")
        hist = self.history
        if context_df is not None:
            hist = context_df[['id', 'date', 'sales']].copy()
            hist['date'] = pd.to_datetime(hist['date'])
        # id -> sales sorted by date (one groupby instead of a scan per series)
        by_id = {uid: g.sort_values('date')['sales'].values.astype(np.float32)
                 for uid, g in hist.groupby('id', sort=False)}

        # Determine the unique (id, dept) pairs needed for the test period
        needed = test_df[['id', 'dept_id']].drop_duplicates()

        all_rows = []
        # We generate one forecast vector per series (all 28 horizon days)
        for _, row in needed.iterrows():
            uid, dept = row['id'], row['dept_id']

            if dept not in self.models:
                logger.warning(f"No model for dept {dept}, using zeros for {uid}.")
                scale = 1.0
                forecast_scaled = np.zeros(self.horizon, dtype=np.float32)
            else:
                net = self.models[dept]
                scale = self.max_sales.get(dept, {}).get(uid, 1.0)

                # Get the last SEQ_LEN sales values for this series
                series_hist = by_id.get(uid, np.zeros(0, dtype=np.float32))

                if len(series_hist) < SEQ_LEN:
                    # Pad with zeros on the left
                    series_hist = np.concatenate([np.zeros(SEQ_LEN - len(series_hist)), series_hist])

                context = (series_hist[-SEQ_LEN:] / scale).reshape(1, SEQ_LEN, 1).astype(np.float32)
                x_tensor = torch.tensor(context, dtype=torch.float32).to(self.device)

                net.eval()
                with torch.no_grad():
                    forecast_scaled = net(x_tensor).cpu().numpy().flatten()

            # Inverse scale and clip
            forecast = np.clip(forecast_scaled * scale, 0, None)

            # Build output rows for each of the 28 horizon dates
            test_dates = sorted(test_df[test_df['id'] == uid]['date'].unique())
            for i, d in enumerate(test_dates[:self.horizon]):
                f = forecast[i] if i < len(forecast) else 0.0
                all_rows.append({'series_id': uid, 'date': d, 'point_forecast': float(f),
                                 'lower': float(f), 'upper': float(f)})

        return pd.DataFrame(all_rows)
