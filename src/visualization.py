import matplotlib.pyplot as plt
import seaborn as sns

def plot_histograms(df, numeric_columns):
    for column in numeric_columns:
        plt.figure(figsize=(8, 4))
        df[column].hist()
        plt.title(f'Histogram of {column}')
        plt.xlabel(column)
        plt.ylabel('Frequency')
        plt.show()

def plot_boxplots(df, numeric_columns):
    for column in numeric_columns:
        plt.figure(figsize=(8, 4))
        sns.boxplot(x=df[column])
        plt.title(f'Box plot of {column}')
        plt.show()

def plot_heatmap(df, numeric_columns):
    plt.figure(figsize=(10, 8))
    sns.heatmap(df[numeric_columns].corr(), annot=True, cmap='coolwarm')
    plt.title('Heatmap of Correlation Between Numeric Features')
    plt.show()

def plot_scatter(df, x_col, y_col, title):
    plt.scatter(df[x_col], df[y_col], color='orange')
    plt.title(title)
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.show()

def plot_bar(df, column, top_n=None, title=None, xlabel=None, ylabel=None):
    counts = df[column].value_counts()
    if top_n:
        counts = counts.head(top_n)
    counts.plot(kind='bar', figsize=(8, 4))
    plt.title(title if title else f'{column} Distribution')
    plt.xlabel(xlabel if xlabel else column)
    plt.ylabel(ylabel if ylabel else 'Count')
    plt.show()

def plot_pie(counts, title):
    plt.figure(figsize=(6, 6))
    plt.pie(counts, labels=counts.index, autopct='%1.1f%%', startangle=90)
    plt.title(title)
    plt.show()
