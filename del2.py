import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats

# en klass
class Health_Analyzer:

    def __init__(self, data):
        self.data = data.copy()


    # konfidensintervaller
    """
    Denna metoden kan beräkna konfidensintervallen på 
    olika variablar i health_study_dataset.csv.
    Den returnerar intervallen med "lower" och "upper" som anropas tillsammans med .ci()
    """
    def ci (self, z=1.96):
        values = np.asarray(self.data, dtype=float)

        mean = np.mean(values)
        std = np.std(values, ddof=1)
        n = len(values)

        half_width = z * std / np.sqrt(n)

        lower = mean - half_width
        upper = mean + half_width

        return lower, upper


    # bootstrap
    """
    Bootstrappen kan användas både för numeriska och kategoriska värden.
    Den förutsätter numerisk (med statistic="mean") men det kan ändras till "statistic=proportion"
    för kategoriska värden. Den returnerar medelvärdet, variansen och konfidensintervallen
    för sin bootstrap-beräkning.
    """
    def bootstrap(self, statistic="mean", category=None,
                  B=1000, seed=587):
        
        x = self.data.to_numpy()
        n = len(x)
        rng = np.random.default_rng(seed)
        boot_stats = np.empty(B)

        for b in range(B):
            boot = rng.choice(x, size=n, replace=True)

            if statistic == "mean":
                boot_stats[b] = np.mean(boot.astype(float))

            elif statistic == "proportion":
                boot_stats[b] = np.mean(boot == category)

            else:
                raise ValueError("Okänd statistisk metod")

        mean_boot = np.mean(boot_stats)
        variance = boot_stats.var(ddof=1)
        lower = np.percentile(boot_stats, 2.5)
        upper = np.percentile(boot_stats, 97.5)

        return mean_boot, variance, lower, upper

    # linjär regression
    def linear_regression(self, x, predict_value=None):
        
        if not pd.api.types.is_numeric_dtype(x):
            raise TypeError("X måste vara numerisk.")

        if not pd.api.types.is_numeric_dtype(self.data):
            raise TypeError("Y måste vara numerisk.")
        
        x = np.asarray(x, dtype=float)
        y = np.asarray(self.data, dtype=float)
        result = stats.linregress(x, y)
        k = result.slope
        m = result.intercept
        prediction = None

        if predict_value is not None:
            prediction = k * predict_value + m

        return {
            "slope": k,
            "intercept": m,
            "prediction": prediction
        }