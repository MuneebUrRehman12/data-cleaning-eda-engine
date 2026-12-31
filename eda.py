import matplotlib.pyplot as plt
import seaborn as sns

from cleaner import number_columns


class EDA:
    def __init__(self, data):
        self.data = data

    def summary(self):
        return self.data.describe(include="all").T.astype(str)

    def numbers(self):
        return number_columns(self.data)

    def histogram(self, column):
        figure, axis = plt.subplots(figsize=(7, 4))
        sns.histplot(self.data[column], kde=self.data[column].nunique() > 1, color="gray", ax=axis)
        axis.set_title(f"Distribution of {column}")
        return figure

    def box_plot(self, column):
        figure, axis = plt.subplots(figsize=(7, 2.5))
        sns.boxplot(x=self.data[column], color="lightgray", ax=axis)
        axis.set_title(f"Outliers in {column}")
        return figure

    def correlation(self):
        figure, axis = plt.subplots(figsize=(7, 5))
        matrix = self.data[self.numbers()].corr()
        sns.heatmap(matrix, annot=True, fmt=".2f", cmap="Greys", ax=axis)
        axis.set_title("Correlation matrix")
        return figure
