'''Numerical data description for the UCMF dataset.'''
import numpy as np
import pandas as pd


NUMERIC_COLUMNS = [
    "Peso",
    "Altura",
    "IMC",
    "IDADE",
    "PA SISTOLICA",
    "PA DIASTOLICA",
    "FC",
]


def numeric_values(series: pd.Series) -> pd.Series:
    '''Keep values that are already numeric; leave strings untouched and excluded.'''
    is_numeric = series.map(
        lambda value: isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, (bool, np.bool_))
    )
    return series.where(is_numeric).astype(float)


def describe_numeric_column(
    data: pd.DataFrame,
    column: str,
) -> None:
    '''Print descriptive statistics, mode, and IQR outliers for one column.'''
    raw_values = data[column]
    numbers = numeric_values(raw_values)
    finite_values = numbers[np.isfinite(numbers)]
    non_numeric_values = raw_values[raw_values.notna() & numbers.isna()]
    non_numeric_counts = non_numeric_values.value_counts()

    print(f"\n=== {column} ===")
    print(f"Column defined type: {raw_values.dtype}")
    print(f"Total number of lines: {raw_values.size}")
    print(f"Number of non-null values: {raw_values.count()}")
    print(f"Number of null values: {raw_values.isna().sum()}")
    print(f"Percentage of null values: {raw_values.isna().mean() * 100:.2f}%")
    print(f"Non-numeric entries excluded from numeric statistics: {len(non_numeric_values)}")
    print(f"Non-numeric values (value: frequency): {non_numeric_counts.to_dict()}")
    print(f"Infinite values: {np.isinf(numbers).sum()}")

    if finite_values.empty:
        print("No finite numeric values available.")
        return

    q1 = finite_values.quantile(0.25)
    q3 = finite_values.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    outliers = finite_values[
        (finite_values < lower_bound) | (finite_values > upper_bound)
    ]

    print(f"Minimum: {finite_values.min()}")
    print(f"Maximum: {finite_values.max()}")
    print(f"Mean: {finite_values.mean():.2f}")
    print(f"Standard deviation: {finite_values.std():.2f}")
    print(f"Median: {finite_values.median():.2f}")
    print(f"25th percentile: {q1:.2f}")
    print(f"75th percentile: {q3:.2f}")
    print(f"Interquartile range (IQR): {iqr:.2f}")
    print(f"Skewness: {finite_values.skew():.2f}")
    print(f"Zeros: {(finite_values == 0).sum()}")
    print(f"Negative values: {(finite_values < 0).sum()}")
    print(f"Mode(s): {finite_values.mode().tolist()}")
    print(f"IQR outlier bounds: [{lower_bound:.2f}, {upper_bound:.2f}]")
    print(f"IQR outlier count: {len(outliers)}")
    print(f"IQR outlier values (value: frequency): "
          f"{outliers.value_counts().sort_index().to_dict()}")

    if column == "IMC":
        print("[Alert for potential data issues]")
        print(f"IMC < 10: {(finite_values < 10).sum()}")
        print(f"IMC > 70: {(finite_values > 70).sum()}")


def audit_bmi_calculation(data: pd.DataFrame) -> None:
    '''Compare recorded BMI with BMI calculated from weight and height.'''
    required_columns = {"Peso", "Altura", "IMC"}
    if not required_columns.issubset(data.columns):
        return

    weight = numeric_values(data["Peso"])
    height = numeric_values(data["Altura"])
    bmi = numeric_values(data["IMC"])
    valid = weight.gt(0) & height.gt(0) & bmi.gt(0) & np.isfinite(bmi)
    calculated_bmi = weight[valid] / ((height[valid] / 100) ** 2)
    differences = (bmi[valid] - calculated_bmi).abs().gt(0.5).sum()
    print(f"\nDifferences > 0.5 kg/m^2: {differences}")


def audit_unit_scale_candidates(data: pd.DataFrame) -> None:
    '''Audit candidates for unit and scale issues in the dataset.'''
    height = numeric_values(data["Altura"])
    height_candidates = data[height.between(0.30, 2.50, inclusive="both")]
    print(
        f"Candidatos a altura em metros [0.30, 2.50]: "
        f"{len(height_candidates)} registos"
    )
    if not height_candidates.empty:
        print(height_candidates[["IDADE", "Peso", "Altura", "IMC"]].head(15).to_string())

    systolic = numeric_values(data["PA SISTOLICA"])
    diastolic = numeric_values(data["PA DIASTOLICA"])
    blood_pressure_candidates = data[
        systolic.between(4.0, 25.0, inclusive="both")
        | diastolic.between(3.0, 16.0, inclusive="both")
    ]
    print(f"\nCandidatos a PA em cmHg: {len(blood_pressure_candidates)} registos")
    if not blood_pressure_candidates.empty:
        print(
            blood_pressure_candidates[
                ["IDADE", "PA SISTOLICA", "PA DIASTOLICA", "HDA 1"]
            ].head(15).to_string()
        )


df = pd.read_excel("data/raw/UCMF(5).xls")

for numeric_column in NUMERIC_COLUMNS:
    describe_numeric_column(df, numeric_column)

audit_bmi_calculation(df)
audit_unit_scale_candidates(df)
