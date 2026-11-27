import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("Dataset .csv")

# Rating distribution
plt.figure(figsize=(8, 5))

plt.hist(df["Aggregate rating"], bins=20)

plt.xlabel("Aggregate Rating")
plt.ylabel("Number of Restaurants")
plt.title("Distribution of Restaurant Ratings")

plt.show()
