"""Loading, cleaning, splitting and train-only preprocessing."""
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from config import C

NF = dict(src="IPV4_SRC_ADDR", dst="IPV4_DST_ADDR", binary="Label", multi="Attack",
          drop=["L4_SRC_PORT", "L4_DST_PORT"], cat=["PROTOCOL", "L7_PROTO", "TCP_FLAGS",
          "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS", "ICMP_TYPE", "ICMP_IPV4_TYPE",
          "DNS_QUERY_TYPE", "FTP_COMMAND_RET_CODE"])
CONFIGS = {
    "nf-unsw-v2": dict(NF, frac=C["data_fraction"]["nf-unsw-v2"]),
    "nf-cicids2018-v2": dict(NF, frac=C["data_fraction"]["nf-cicids2018-v2"]),
    "nf-toniot-v1": dict(NF, frac=C["data_fraction"]["nf-toniot-v1"]),
    "darknet2020": dict(src="Src IP", dst="Dst IP", binary="y_bin", multi="y_multi",
                        drop=["Flow ID", "Src Port", "Dst Port", "Timestamp", "Label", "Label.1"],
                        cat=["Protocol"], frac=C["data_fraction"]["darknet2020"]),
}

def load(path, name, frac=None, seed=42):
    cfg = CONFIGS[name]
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.strip()
    if name == "darknet2020":
        enc = df["Label"].str.strip().str.lower().isin(["tor", "vpn"])
        df["y_bin"] = enc.astype(int)
        # ASSUMPTION: "Normal" = Non-Tor/NonVPN; encrypted flows keep their traffic type.
        df["y_multi"] = df["Label.1"].str.strip().str.lower().where(enc, "normal")
    raw = len(df)
    df = df.drop_duplicates()
    dedup = len(df)
    df = df.assign(_row=df.index)                          # 0-based data row in the raw CSV
    df = df[df[cfg["src"]] != df[cfg["dst"]]]              # remove self-loops
    frac = cfg["frac"] if frac is None else frac
    if frac < 1:                                           # stratified subsample
        df, _ = train_test_split(df, train_size=frac, stratify=df[cfg["multi"]], random_state=seed)
    counts = dict(raw_rows=raw, duplicates_removed=raw - dedup, evaluated_flows=len(df))
    return df.reset_index(drop=True), dict(cfg, counts=counts)

def split(df, cfg, seed):
    """Stratified train/validation/test using split.ratios."""
    tr, rest = train_test_split(df, train_size=C["split"]["ratios"][0], stratify=df[cfg["multi"]], random_state=seed)
    va, te = train_test_split(rest, train_size=C["split"]["ratios"][1] / sum(C["split"]["ratios"][1:]), stratify=rest[cfg["multi"]], random_state=seed)
    return [d.reset_index(drop=True) for d in (tr, va, te)]

class Preprocessor:
    """Fitted on the training split only."""
    def __init__(self, cfg, max_categories=C["preprocessing"]["max_categories"]):
        self.cfg, self.k = cfg, max_categories

    def _numeric(self, df):
        x = df[self.num].apply(pd.to_numeric, errors="coerce").to_numpy(np.float64, copy=True)
        x[~np.isfinite(x)] = np.nan
        return np.sign(x) * np.log1p(np.abs(x))            # signed log(1+|x|)

    def fit(self, df):
        c = self.cfg
        excluded = set(c["drop"] + [c["src"], c["dst"], c["binary"], c["multi"], "_row"])
        self.cat = [col for col in c["cat"] if col in df and col not in excluded]
        self.num = [col for col in df.columns if col not in excluded and col not in self.cat]
        x = self._numeric(df)
        self.median = np.nan_to_num(np.nanmedian(x, axis=0))
        x = np.where(np.isnan(x), self.median, x)
        self.mean, self.std = x.mean(0), x.std(0)
        self.std[self.std == 0] = 1
        self.vocab = {col: df[col].astype(str).value_counts().index[:self.k].tolist() for col in self.cat}
        return self

    def transform(self, df):
        x = self._numeric(df)
        x = np.where(np.isnan(x), self.median, x)
        parts = [np.clip((x - self.mean) / self.std, -C["preprocessing"]["clip"], C["preprocessing"]["clip"]).astype(np.float32)]
        for col in self.cat:
            v = self.vocab[col]
            idx = pd.Categorical(df[col].astype(str), categories=v).codes.copy()
            idx[idx < 0] = len(v)                          # "other" bucket
            parts.append(np.eye(len(v) + 1, dtype=np.float32)[idx])
        return np.concatenate(parts, axis=1)
