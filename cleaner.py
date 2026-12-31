import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

JUNK_VALUES = ["", "?", "-", "NA", "N/A", "n/a", "na", "null", "NULL", "None", "none", "nan", "NaN"]


def number_columns(df):
    return [c for c in df.columns if is_numeric_dtype(df[c]) and not is_bool_dtype(df[c])]


class DataCleaner:
    def __init__(self, data):
        self.original = data.copy()
        self.data = data.copy()
        self.report = []

    def fix_text(self):
        for column in self.data.columns:
            if not is_numeric_dtype(self.data[column]):
                old = self.data[column]
                text = old.map(lambda v: v.strip() if isinstance(v, str) else v)
                trimmed = int(((old != text) & old.notna()).sum())
                new = text.replace(JUNK_VALUES, np.nan)
                junk = int(new.isna().sum() - old.isna().sum())
                self.data[column] = new
                if trimmed:
                    self.report.append(f"{column}: removed extra spaces from {trimmed} values so that equal values match.")
                if junk:
                    self.report.append(f"{column}: marked {junk} values such as '?' or blank as missing because they hold no information.")

    def fix_types(self):
        for column in self.data.columns:
            if is_numeric_dtype(self.data[column]):
                continue
            values = self.data[column].dropna()
            if values.empty or values.astype(str).str.match(r"0\d").any():
                continue
            converted = pd.to_numeric(self.data[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
            if converted.notna().sum() >= 0.8 * len(values):
                invalid = len(values) - converted.notna().sum()
                self.data[column] = converted
                self.report.append(f"{column}: changed from text to number because most values are numbers ({invalid} invalid values marked as missing).")

    def remove_duplicates(self):
        count = int(self.data.duplicated().sum())
        if count:
            self.data = self.data.drop_duplicates().reset_index(drop=True)
            self.report.append(f"Removed {count} duplicate rows because repeated records can bias the results.")

    def fill_missing(self):
        for column in list(self.data.columns):
            missing = int(self.data[column].isna().sum())
            if missing == 0:
                continue
            values = self.data[column].dropna()
            if values.empty:
                self.data = self.data.drop(columns=column)
                self.report.append(f"{column}: removed because the whole column was empty.")
                continue
            if column in number_columns(self.data):
                skew = values.skew()
                if abs(skew) > 1:
                    fill, reason = values.median(), "median was used because the data is skewed"
                else:
                    fill, reason = values.mean(), "mean was used because the data is fairly balanced"
                if (values % 1 == 0).all():
                    fill = round(fill)
                else:
                    fill = round(fill, 2)
            else:
                fill = values.mode()[0]
                reason = "the most common value was used because this is not a number column"
            self.data[column] = self.data[column].fillna(fill)
            self.report.append(f"{column}: filled {missing} missing values with {fill}; {reason}.")

    def find_outliers(self, data, column, limit):
        values = data[column]
        std = values.std()
        if pd.isna(std) or std == 0:
            return pd.Series(False, index=data.index)
        z_scores = (values - values.mean()) / std
        return z_scores.abs() > limit

    def handle_outliers(self, limit, action):
        for column in number_columns(self.data):
            outliers = self.find_outliers(self.data, column, limit)
            count = int(outliers.sum())
            if count == 0:
                continue
            if action == "Remove rows":
                self.data = self.data[~outliers].reset_index(drop=True)
                self.report.append(f"{column}: removed {count} rows with outliers because their Z-score was above {limit}, so they are far from the average.")
            else:
                mean, std = self.data[column].mean(), self.data[column].std()
                low, high = mean - limit * std, mean + limit * std
                self.data[column] = self.data[column].astype(float).clip(low, high)
                self.report.append(
                    f"{column}: capped {count} outliers to the range {low:.2f} to {high:.2f} because their Z-score was above {limit}; capping keeps the rows."
                )

    def quality_score(self, data, limit=3.0):
        if data.empty:
            return 0.0
        missing = data.isna().sum().sum() / data.size * 100
        duplicates = data.duplicated().sum() / len(data) * 100
        columns = number_columns(data)
        outliers = 0
        if columns:
            total = sum(self.find_outliers(data, c, limit).sum() for c in columns)
            outliers = total / (len(data) * len(columns)) * 100
        return round(float(max(0, 100 - missing - duplicates - outliers)), 1)

    def clean(self, duplicates=True, missing=True, outliers=True, limit=3.0, action="Cap values"):
        self.data = self.original.copy()
        self.report = []
        self.fix_text()
        self.fix_types()
        self.score_before = self.quality_score(self.data, limit)
        if duplicates:
            self.remove_duplicates()
        if missing:
            self.fill_missing()
        if outliers:
            self.handle_outliers(limit, action)
        self.score_after = self.quality_score(self.data, limit)
        return self.data
