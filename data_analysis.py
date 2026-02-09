import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the CSV file

df = pd.read_csv("data.csv")
print("\n--- Dataset Preview ---")
print(df.head())
print("\n--- Dataset Information ---")
print(df.info())
print("\n--- Statistical Summary ---")
print(df.describe())

# Calculate Average of a Column

# Change column name if needed
average_sales = df["Sales"].mean()
print(f"\nAverage Sales: {average_sales:.2f}")

# Bar Chart: Average Sales by Category

grouped_sales = df.groupby("Region")["Sales"].mean()

plt.figure(figsize=(8, 5))
grouped_sales.plot(kind="bar", color="cornflowerblue")
plt.title("Average Sales by Region")
plt.xlabel("Region")
plt.ylabel("Average Sales")
plt.tight_layout()
plt.show()

print("\nInsight:")
print("The bar chart shows which region has the highest and lowest average sales.")

# Scatter Plot: Advertising vs Sales

plt.figure(figsize=(7, 5))
plt.scatter(df["Advertising"], df["Sales"], color="green", alpha=0.6)
plt.title("Advertising Spend vs Sales")
plt.xlabel("Advertising Spend")
plt.ylabel("Sales")
plt.tight_layout()
plt.show()

print("\nInsight:")
print("The scatter plot indicates a positive relationship between advertising spend and sales.")

# Heatmap: Correlation Matrix

numeric_data = df.select_dtypes(include="number")
correlation_matrix = numeric_data.corr()

plt.figure(figsize=(8, 6))
sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

print("\nInsight:")
print("The heatmap highlights strong correlations between numerical variables,")
print("helping identify factors that influence sales.")

print("\n--- Analysis Complete ---")
