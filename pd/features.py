"""Load the UCI 'Default of Credit Card Clients' data (30,000 Taiwanese card accounts, 2005)
and engineer behavioural credit features."""
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data" / "default of credit card clients.xls"
PAY = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]           # repayment status, most recent first
BILL = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYAMT = [f"PAY_AMT{i}" for i in range(1, 7)]
# Sex, marital status and age are excluded on purpose: using them in a credit decision would breach
# fair-lending rules (ECOA / Reg B in the US), so a production model can't rely on them.
EXCLUDED = ["SEX", "MARRIAGE", "AGE", "EDUCATION"]


def load_raw() -> pd.DataFrame:
    df = pd.read_excel(DATA, header=1)
    return df.rename(columns={"default payment next month": "default"}).drop(columns="ID")


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    lim = df["LIMIT_BAL"].clip(lower=1)
    X["credit_limit"] = df["LIMIT_BAL"]
    X["status_latest"] = df["PAY_0"]
    X["worst_status_6m"] = df[PAY].max(axis=1)
    X["months_delinquent_6m"] = (df[PAY] > 0).sum(axis=1)
    X["utilization_latest"] = df["BILL_AMT1"] / lim
    X["utilization_avg_6m"] = df[BILL].mean(axis=1) / lim
    X["utilization_trend"] = (df["BILL_AMT1"] - df["BILL_AMT6"]) / lim
    X["pay_ratio_latest"] = (df["PAY_AMT1"] / df["BILL_AMT2"].where(df["BILL_AMT2"] > 0)).clip(0, 2).fillna(1.0)
    X["pay_ratio_avg"] = (df[PAYAMT].sum(axis=1) / df[BILL].clip(lower=0).sum(axis=1).replace(0, np.nan)).clip(0, 2).fillna(1.0)
    X["months_no_payment"] = (df[PAYAMT] == 0).sum(axis=1)
    X["balance_latest"] = df["BILL_AMT1"]
    return X
