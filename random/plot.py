import matplotlib.pyplot as plt
import rng

nums = rng.generate(length=100, center=100, radius=15)

plt.figure(figsize=(10, 5))
plt.hist(nums, bins=100, color="steelblue", edgecolor="white")
plt.title("Normal Distribution (center=20000, radius=5000, n=5000)")
plt.xlabel("Value")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("distribution.png", dpi=150)
print("Saved distribution.png")
