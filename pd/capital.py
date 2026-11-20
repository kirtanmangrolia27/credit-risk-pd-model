"""Expected loss and Basel III IRB capital for qualifying revolving retail exposures."""
import numpy as np
from scipy.stats import norm


def ead(balance, limit, ccf=0.75):
    """Exposure at default = drawn balance + CCF x undrawn limit."""
    drawn = np.clip(balance, 0, None)
    return drawn + ccf * np.clip(limit - drawn, 0, None)


def irb_capital_k(pd_, lgd=0.45, rho=0.04):
    """Basel IRB capital requirement K (as % of EAD) for qualifying revolving retail (fixed correlation 4%),
    99.9% confidence, no maturity adjustment:  K = LGD * [N((G(PD) + sqrt(rho) G(0.999)) / sqrt(1-rho)) - PD]."""
    pd_ = np.clip(pd_, 0.0003, 0.9999)            # Basel PD floor of 3bp
    cond = norm.cdf((norm.ppf(pd_) + np.sqrt(rho) * norm.ppf(0.999)) / np.sqrt(1 - rho))
    return lgd * (cond - pd_)
