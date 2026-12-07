
import pandas as pd

import sys
from pathlib import Path

# remove_effect lives in the bivariate_numerical folder
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bivariate_numerical"))

from correlations import remove_effect
from mutual_info_perm import mi_permutation_test

df = pd.read_csv("data/UCMF_analysis.csv")
# FC "vs. pares da mesma idade" (o mesmo resíduo das correlações)
d = df[["fc", "idade"]].dropna()
df.loc[d.index, "fc_adj_idade"] = remove_effect(d, "fc", "idade")

# MI + teste de permutação: FC bruta, FC sem idade, e idade, lado a lado
fc_check = mi_permutation_test(df, "normal_x_anormal",
                               numeric_vars=["fc", "fc_adj_idade", "idade"],
                               categorical_vars=[], n_perm=100)
print(fc_check)
fc_check.to_csv("results/feature_ranking/mi_fc_age_check.csv", index=False)