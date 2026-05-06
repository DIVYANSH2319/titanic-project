# Titanic Survival Prediction - Auto Load Dataset from Internet
# Paste full code in Google Colab

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder

# Load dataset directly from internet
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

print("===== DATA INFO =====")
print(df.info())

print("\n===== DATA DESCRIPTION =====")
print(df.describe())

# Fill missing values
df["Age"].fillna(df["Age"].mean(), inplace=True)
df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)

# Encode categorical columns
le = LabelEncoder()
df["Sex"] = le.fit_transform(df["Sex"])
df["Embarked"] = le.fit_transform(df["Embarked"])

# Age Distribution Graph
plt.figure(figsize=(8,5))
plt.hist(df["Age"], bins=20, edgecolor="black")
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")
plt.show()

# Save cleaned file
df.to_csv("cleaned_titanic.csv", index=False)

print("✅ Project Completed Successfully")
print("File saved as cleaned_titanic.csv")
